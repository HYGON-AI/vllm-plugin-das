# SPDX-License-Identifier: Apache-2.0
"""Interleaved 3-axis RoPE for Q[*,32|64,256] and the strided K rotary tail."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rne(v):
    # Round after FP32 arithmetic even on interpreters that truncate BF16 casts.
    raw = v.to(tl.uint32, bitcast=True)
    bits = (raw + 32767 + ((raw >> 16) & 1)) >> 16
    bits = tl.where(v != v, 0x7FC0, bits).to(tl.uint16)  # noqa: PLR0124
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _rot64(src, dst, row, out_row, c, s):
    # The same lane reads, rotates and writes both parts of a complex number.
    # No inter-wave split/join is needed for the strided Q tail.
    offsets = 2 * tl.arange(0, 32)[None, :]
    read = row[:, None] + offsets
    write = out_row[:, None] + offsets
    even = tl.load(src + read).to(tl.float32)
    odd = tl.load(src + read + 1).to(tl.float32)
    cs = c[None, :]
    sn = s[None, :]
    x = _rne(even * cs - odd * sn)
    y = _rne(odd * cs + even * sn)
    tl.store(dst + write, x)
    tl.store(dst + write + 1, y)


@triton.jit
def _ep8_rotary(
    P, Q, K, C, Out, SP0, SP1, SK, bound, HEADS: tl.constexpr, TILE: tl.constexpr
):
    token = tl.program_id(0)
    col = tl.arange(0, 32)
    # Reproduce the graph's section selection. Keep all three axes even for text.
    axis = tl.where(col < 30, col % 3, 0)
    index = tl.load(P + axis * SP0 + token * SP1).to(tl.int64)
    index = tl.where(index < 0, index + bound, index)
    valid = (index >= 0) & (index < bound)
    tl.device_assert(valid, "Position outside MRoPE cache")
    lookup = 64 * index + col
    c = tl.load(C + lookup, valid, other=float("nan")).to(tl.float32)
    s = tl.load(C + lookup + 32, valid, other=float("nan")).to(tl.float32)
    part = tl.program_id(1)
    heads = part * TILE + tl.arange(0, TILE)
    tail = (token * HEADS + heads) * 256 + 192
    _rot64(Q, Q, tail, tail, c, s)
    if part == 0:
        one = tl.arange(0, 1)
        _rot64(K, Out, token * SK + one, token * 64 + one, c, s)


def validate(pos, q, k, cache, out, tile, waves):
    rows, heads, width = q.shape
    if not (
        heads in (32, 64)
        and width == 256
        and rows <= 128
        and tile in (4, 8, 16, 32)
        and waves in (1, 2, 4)
        and heads % tile == 0
        and q.is_contiguous()
        and pos.shape == (3, rows)
        and pos.dtype in (torch.int32, torch.int64)
        and k.shape == (rows, 64)
        and k.stride(-1) == 1
        and k.stride(0) >= 64
        and out.shape == (rows, 1, 64)
        and out.is_contiguous()
        and cache.ndim == 2
        and cache.shape[1] == 64
        and cache.is_contiguous()
        and cache.shape[0] > 0
        and q.dtype == k.dtype == cache.dtype == out.dtype == torch.bfloat16
        and q.device == k.device == cache.device == pos.device == out.device
    ):
        raise ValueError("Unexpected interleaved position or Q/K layout")


def launch(pos, q, k, cache, out, tile, waves):
    validate(pos, q, k, cache, out, tile, waves)
    n, h, _ = q.shape
    if n:
        _ep8_rotary[(n, h // tile)](
            pos,
            q,
            k,
            cache,
            out,
            pos.stride(0),
            pos.stride(1),
            k.stride(0),
            cache.shape[0],
            h,
            tile,
            num_warps=waves,
            enable_fp_fusion=False,
        )


_seen = set()


@torch.library.custom_op(
    "hy4_ep8::main_rotary", mutates_args=("q", "out"), device_types="cuda"
)
def rotate(
    pos: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    cache: torch.Tensor,
    out: torch.Tensor,
    tile: int,
    waves: int,
) -> None:
    launch(pos, q, k, cache, out, tile, waves)
    if torch.cuda.is_current_stream_capturing():
        key = (q.shape[0], q.shape[1], tile, waves)
        if key not in _seen:
            import os

            _seen.add(key)
            print("EP8_ROTARY_CAPTURE", os.getpid(), *key, flush=True)


@rotate.register_fake
def _fake(pos, q, k, cache, out, tile, waves):
    return None


def configure(config, attn):
    import os

    p = config.parallel_config
    m = attn.rotary_emb
    if not (
        p.tensor_parallel_size == 1
        and p.data_parallel_size == 8
        and p.enable_expert_parallel
        and config.model_config.hf_text_config.model_type == "hy_v4_flash"
        and config.model_config.dtype == torch.bfloat16
        and config.scheduler_config.max_num_batched_tokens == 128
        and config.kv_transfer_config is None
        and config.speculative_config.method == "dfly"
        and config.speculative_config.num_speculative_tokens == 5
        and config.compilation_config.backend == "inductor"
        and config.compilation_config.cudagraph_mode.name == "FULL_AND_PIECEWISE"
        and config.lora_config is None
        and attn.num_local_heads in (32, 64)
        and attn.qk_nope_head_dim == 192
        and attn.qk_rope_head_dim == 64
        and m.head_size == 64
        and m.rotary_dim == 64
        and m.mrope_interleaved
        and tuple(m.mrope_section or ()) == (12, 10, 10)
        and not m.is_neox_style
        and m.cos_sin_cache.ndim == 2
        and m.cos_sin_cache.shape[-1] == 64
    ):
        raise RuntimeError("Expected the EP8 MRoPE-64 Inductor target")
    from .ep8_rotary_plan import parse

    return parse(os.environ["HY4_EP8_ROTARY"])[attn.num_local_heads]


def apply(pos, q, k, cache, plan):
    y = q.new_empty((q.shape[0], 1, 64))
    tile, waves = plan
    rotate(pos, q, k, cache, y, tile, waves)
    return y
