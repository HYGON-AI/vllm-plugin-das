# SPDX-License-Identifier: Apache-2.0
"""TP1 HY4.1 DFly greedy tail. Preserve the BF16 sum before the row argmax."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partials(A, B, Keys, SA, SB, V: tl.constexpr, BLOCK: tl.constexpr,
              NT: tl.constexpr):
    # One tile's winner fits in int32. 16 ordered BF16 bits plus 12 local
    # index bits leave the sign bit clear. Smaller indices win equal scores.
    k = tl.program_id(0)
    r = tl.program_id(1)
    i = tl.arange(0, BLOCK)
    j = k * BLOCK + i
    a = tl.load(A + r * SA + j, j < V, other=0.).to(tl.float32)
    b = tl.load(B + r * SB + j, j < V, other=0.).to(tl.float32)
    v = (a + b).to(tl.bfloat16)
    raw = v.to(tl.uint16, bitcast=True).to(tl.int32)
    raw = tl.where(raw == 0x8000, 0, raw)
    rank = tl.where(raw >= 0x8000, 65535 - raw, raw + 32768)
    rank = tl.where((raw & 0x7fff) > 0x7f80, 65535, rank)
    pair = tl.where(j < V, (rank << 12) | (4095 - i), 0)
    tl.store(Keys + r * NT + k, tl.max(pair, 0))


@triton.jit
def _final(Keys, Id, BLOCK: tl.constexpr, NT: tl.constexpr, RED: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, RED)
    best = tl.load(Keys + r * NT + j, j < NT, other=0)
    # Globally, ties go to the earliest tile regardless of its local offset.
    ranks = (best & 0xffff000) | (4095 - j)
    winner = tl.max(ranks, 0)
    offset = tl.max(tl.where(ranks == winner, 4095 - (best & 4095), 0), 0)
    tl.store(Id + r, (4095 - (winner & 4095)) * BLOCK + offset)


def reduce_ids(base, delta, block, warps):
    assert base.ndim == 2 and base.shape == delta.shape
    assert base.dtype == delta.dtype == torch.bfloat16
    assert base.device == delta.device and base.is_cuda
    assert base.stride(1) == delta.stride(1) == 1
    n, v = base.shape
    nt = triton.cdiv(v, block)
    assert 1 <= n <= 8 and 1 <= nt <= 4096 and block in (512,1024,2048,4096)
    keys = torch.empty((n, nt), device=base.device, dtype=torch.int32)
    out = torch.empty(n, device=base.device, dtype=torch.int64)
    _partials[(nt, n)](base, delta, keys, base.stride(0), delta.stride(0), v, block, nt,
                        num_warps=warps, enable_fp_fusion=False)
    _final[(n,)](keys, out, block, nt, max(64, triton.next_power_of_2(nt)), num_warps=1)
    return out


_seen = set()


@torch.library.custom_op("hy41_d60::greedy", mutates_args=(), device_types="cuda")
def greedy(base: torch.Tensor, delta: torch.Tensor, block: int, warps: int) -> torch.Tensor:
    n = base.shape[0]
    if torch.cuda.is_current_stream_capturing() and n not in _seen:
        print("D8_DFLY60_GREEDY", n, block, warps, flush=True)
        _seen.add(n)
    return reduce_ids(base, delta, block, warps)


@greedy.register_fake
def _fake(base, delta, block, warps):
    return base.new_empty((base.shape[0],), dtype=torch.int64)
