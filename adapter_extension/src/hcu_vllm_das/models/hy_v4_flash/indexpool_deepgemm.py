# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 Flash P16 IndexPool scorer for the HCU DeepGEMM FP8 prefix ABI."""
import os

import torch


_reported_pid = None


def report_deepgemm(stride, rows, width):
    """Log once per live worker independently of the plugin logger's filters."""
    global _reported_pid
    pid = os.getpid()
    if _reported_pid == pid:
        return
    from vllm.distributed import get_ep_group, get_pcp_group

    pcp = get_pcp_group().rank_in_group
    ep = get_ep_group().rank_in_group
    print(f"HY4 P DeepGEMM MQA pid={pid} pcp={pcp} ep={ep} heads=16 "
          f"stride={stride} rows={rows} width={width}", flush=True)
    _reported_pid = pid


def resolve_deepgemm(config, indexer):
    mode = os.getenv("HY4_P_DG_MQA", "off")
    if mode == "off":
        return None
    if (mode != "prefix" or os.getenv("HY4_COMPACT_TRIAL") == "1"
            or os.getenv("HCU_HY4_FLASH_P_MQA", "off") in ("direct", "compact")):
        raise ValueError("HY4_P_DG_MQA requires a standalone prefix trial")
    from .runtime import is_hcu_platform

    p = config.parallel_config
    extra = getattr(config, "additional_config", None) or {}
    if not (is_hcu_platform() and torch.cuda.is_available()
            and extra.get("hy4_flash_supernode16") is True
            and extra.get("hyv4_flash_dynamic_indexpool") is True
            and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
            and p.enable_expert_parallel and p.prefill_context_parallel_size == 16
            and p.tensor_parallel_size == p.pipeline_parallel_size == 1
            and p.data_parallel_size == p.decode_context_parallel_size == 1
            and config.speculative_config is None
            and config.attention_config.hisparse_config is None
            and config.cache_config.cache_dtype == "fp8_ds_mla"
            and not indexer.use_mx_scales and not indexer.varlen
            and indexer.num_heads == 16 and indexer.ratio == 4
            and indexer.group_budget == 511):
        raise ValueError("DeepGEMM MQA trial requires the HY4-Flash PCP16/EP16 P configuration")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise ValueError("DeepGEMM FP8 prefix prefill requires gfx938")
    from deepgemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    return get_paged_mqa_logits_metadata, fp8_fp4_paged_mqa_logits


def _segments(table, owner, upper, pages, columns):
    # PCP may split one request into multiple rows of the block table. Keep the
    # row boundaries even when adjacent segments happen to share physical pages.
    count = table.shape[0]
    safe = owner.clamp(0, count - 1)
    maxima = upper.new_zeros(count)
    maxima.scatter_reduce_(0, safe, upper, reduce="amax", include_self=True)
    sizes = upper.new_zeros(count)
    sizes.scatter_add_(0, safe, torch.ones_like(upper))
    needed = columns[None, :] * 64 < maxima[:, None]
    ids = table[:, :columns.numel()]
    bad = (((ids <= 0) | (ids >= pages)) & needed).any()
    bad |= (owner != safe).any() | (owner[1:] < owner[:-1]).any()
    bad |= (upper < 0).any() | (upper > columns.numel() * 64).any()
    # One explicit sync for the whole layer. Include it in A/B timing.
    status, *values = torch.cat((bad.int().reshape(1), sizes, maxima)).tolist()
    if status:
        raise ValueError("DeepGEMM MQA invalid owner, causal prefix or live page")
    return zip(values[:count], values[count:])


def score_deepgemm(api, q, cache, weights, table, owner, upper, width, chunk, select):
    """Return (sorted Top511, native call count). Only valid prefixes are defined."""
    rows = upper.numel()
    if not (0 < width <= 81920 and width % 64 == 0 and chunk > 0
            and 0 < rows <= 65535 and upper.shape == owner.shape == (rows,)
            and upper.dtype == torch.int32 and owner.dtype == torch.int64
            and cache.ndim == 3 and cache.shape[1:] == (64, 132)
            and cache.dtype == torch.uint8 and cache.stride(0) >= 8448
            and cache.stride()[1:] == (132, 1)
            and table.ndim == 2 and table.shape[0] > 0
            and table.shape[1] >= width // 64 and table.dtype == torch.int32
            and q.shape == (rows, 1, 16, 128) and q.dtype == torch.float8_e4m3fn
            and weights.shape == (rows, 16) and weights.dtype == torch.float32
            and all(x.device == q.device for x in (weights, table, owner, upper, cache))
            and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (q, weights))):
        raise ValueError("DeepGEMM MQA incompatible input layout")
    metadata, score = api
    # Bound the live FP32 logits to 128 MiB even with a larger scheduler budget.
    chunk = min(chunk, (1 << 25) // width)
    columns = torch.arange(width // 64, dtype=torch.int32, device=q.device)
    segments = _segments(table, owner, upper, cache.shape[0], columns)
    # Packed page = 8192 payload bytes then 256 scale bytes. Preserve storage
    # offset and page stride. Gathering as [64,132] records would corrupt scales
    # if the records were individually repacked or transposed.
    raw = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    groups = upper.new_full((rows, 511), -1)
    start = calls = 0
    for request, (length, maximum) in enumerate(segments):
        end = start + length
        if maximum:
            pages = (maximum + 63) // 64
            ids = table[request, :pages].long()
            packed = raw.index_select(0, ids).view(pages, 64, 1, 132)
            # ef0832 prefix kernels read one shared page map per launch. Never
            # cross a request/segment boundary. Tail IDs stay in allocation.
            remap = columns.clamp_max(pages - 1)
            for first in range(start, end, chunk):
                sl = slice(first, min(first + chunk, end))
                bounds = upper[sl]
                lens = bounds.reshape(-1, 1).contiguous()
                plan = metadata(lens, 64)
                logits = score((q[sl], None), packed, weights[sl], lens,
                               remap.expand(lens.shape[0], -1), plan, width,
                               is_prefill=True)
                if logits.shape != (lens.shape[0], width) or logits.dtype != torch.float32:
                    raise ValueError("unexpected DeepGEMM MQA output")
                # The existing selector respects the exclusive upper bound
                # in both its native and its masked torch implementation.
                groups[sl].copy_(select(logits, bounds, 511))
                calls += 1
                del logits
            del packed
        start = end
    return groups, calls
