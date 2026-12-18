# SPDX-License-Identifier: Apache-2.0
"""Opt-in non-MX H16 IndexPool scoring for local PCP8 producer queries."""
import os

import torch
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.triton_utils import tl, triton

FLAG = "HCU_HY4_FLASH_PCP_MQA_G4"


def enabled(config, heads, ratio, budget):
    """Called once at construction, after the regular PCP/EP checks."""
    mode = os.environ.get(FLAG, "0")
    if mode == "0":
        return False
    if mode != "1":
        raise ValueError(f"{FLAG} expects 0 or 1")
    from ...environment import custom_ops_enabled

    p = config.parallel_config
    if (not custom_ops_enabled() or envs.VLLM_BATCH_INVARIANT
            or (heads, ratio, budget) != (16, 4, 511)
            or (p.tensor_parallel_size, p.prefill_context_parallel_size,
                p.data_parallel_size, p.pipeline_parallel_size,
                p.decode_context_parallel_size) != (1, 8, 1, 1, 1)
            or not p.enable_expert_parallel
            or getattr(config.kv_transfer_config, "kv_role", None) != "kv_producer"
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.attention_config.hisparse_config is not None
            or not torch.cuda.is_available()):
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return (props.gcnArchName.split(":")[0], props.multi_processor_count) == ("gfx936", 80)


def admit(mode, km, q, cache, width, budget):
    """Shape-only decisions. No device lengths or page IDs come back to Python."""
    n = km.num_actual_tokens
    table = km.block_table
    return (
        mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        and km.pcp is not None and km.write_metadata is not None
        and 128 <= n <= 1024 and n % 4 == 0
        and 12288 <= width <= 64000 and width % 64 == 0 and n * width <= budget
        and cache.device.type == "cuda" and cache.dtype == torch.uint8
        and cache.ndim == 3 and cache.shape[0] > 0 and cache.shape[1:] == (64, 132)
        and cache.stride() in ((1385472, 132, 1), (2015232, 132, 1))
        and cache.storage_offset() % 16 == 0
        and table.device == cache.device and table.dtype == torch.int32
        and table.ndim == 2 and table.shape[1] >= width // 64
        # prepare_query_metadata assigns ordered runs by query_start_loc.
        # Each request boundary can spoil one group of four. Limit that
        # fraction without a device-to-host read of the actual owner array.
        and 0 < table.shape[0] <= n // 32
        and q.device == cache.device and q.dtype == torch.float8_e4m3fn
        and q.shape == (n * 16, 128) and q.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    )


@triton.jit
def _score(Q, KV, SC, W, LENS, OWNERS, TABLE, OUT, VALID,
           PITCH, WIDTH, BT_STRIDE, PAGES):
    group = tl.program_id(1)
    tile = tl.program_id(0)
    rows = group * 4 + tl.arange(0, 4)
    lens = tl.load(LENS + rows)
    own = tl.load(OWNERS + rows)
    live = tile * 64 < lens
    # TABLE has already been indexed by each query's local owner. Ignore
    # uninitialized page numbers in the padded region of every request.
    pages = tl.load(TABLE + rows * BT_STRIDE + tile, mask=live, other=-1)
    bad = live & ((pages < 0) | (pages >= PAGES))
    if tl.max(bad.to(tl.int32), 0) != 0:
        tl.atomic_xchg(VALID, 0)
    pages = tl.where(bad, -1, pages)
    page = tl.max(pages, 0)
    same = (tl.min(pages, 0) == page) & (tl.min(own, 0) == tl.max(own, 0))
    col = tl.arange(0, 64)
    pos = tile * 64 + col
    d = tl.arange(0, 128)
    if page < 0:
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None], 0.)
    elif same:
        h = tl.arange(0, 64)
        q = tl.load(Q + (group * 64 + h[:, None]) * 128 + d[None, :])
        base = page.to(tl.int64) * PITCH
        mask = pos < tl.max(lens, 0)
        kv = tl.load(KV + base + col[:, None] * 128 + d[None, :],
                     mask=mask[:, None], other=0.)
        scale = tl.load(SC + base // 4 + 2048 + col, mask=mask, other=0.)
        w = tl.load(W + group * 64 + h)
        s = tl.maximum(tl.dot(kv, tl.trans(q)), 0.) * w[None, :]
        logits = tl.sum(tl.reshape(s, (64, 4, 16)), axis=2) * scale[:, None]
        tl.store(OUT + rows[None, :] * WIDTH + pos[:, None],
                 tl.where(pos[:, None] < lens[None, :], logits, 0.))
    else:
        # Request boundary, different physical pages or partly padded tile.
        # Score each row independently; never reuse another request's K.
        for offset in range(4):
            row = group * 4 + offset
            length = tl.load(LENS + row)
            idx = tl.load(TABLE + row * BT_STRIDE + tile,
                          mask=tile * 64 < length, other=-1)
            valid = (idx >= 0) & (idx < PAGES)
            base = tl.where(valid, idx, 0).to(tl.int64) * PITCH
            mask = valid & (pos < length)
            head = tl.arange(0, 16)
            q = tl.load(Q + (row * 16 + head[:, None]) * 128 + d[None, :])
            kv = tl.load(KV + base + col[:, None] * 128 + d[None, :],
                         mask=mask[:, None], other=0.)
            scale = tl.load(SC + base // 4 + 2048 + col, mask=mask, other=0.)
            w = tl.load(W + row * 16 + head)
            x = tl.maximum(tl.dot(kv, tl.trans(q)), 0.) * w[None, :]
            tl.store(OUT + row * WIDTH + pos, tl.where(mask, tl.sum(x, 1) * scale, 0.))


def grouped_logits(q, cache, weights, upper, owner, table, width):
    """Called only after admit(). upper is zero for PCP padding, not clamped to 1."""
    n = q.shape[0]
    assert q.shape == (n, 1, 16, 128) and n % 4 == 0 and q.is_contiguous()
    assert weights.shape == (n, 16) and weights.dtype == torch.float32
    assert upper.shape == owner.shape == (n,) and upper.dtype == torch.int32
    assert owner.dtype == torch.int64 and table.shape[0] == n and table.stride(1) == 1
    assert all(t.device == cache.device for t in (q, weights, upper, owner, table))
    flat = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    logits = torch.empty((n, width), device=q.device, dtype=torch.float32)
    valid = torch.ones(1, device=q.device, dtype=torch.int32)
    _score[(width // 64, n // 4)](
        q, flat.view(q.dtype), flat.view(torch.float32), weights.contiguous(),
        upper.contiguous(), owner.contiguous(), table, logits, valid,
        flat.stride(0), width, table.stride(0), cache.shape[0],
        num_warps=1, num_stages=2,
    )
    torch._assert_async(valid, "Invalid live IndexPool page ID")
    return logits
