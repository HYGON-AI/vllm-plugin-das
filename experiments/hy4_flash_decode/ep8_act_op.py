# SPDX-License-Identifier: Apache-2.0
"""Candidate for the compiled HY4 Flash decoder on gfx938 only."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _ep8_act_quant(
    X,
    G,
    Q,
    S,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SHARED: tl.constexpr,
    PRECISE: tl.constexpr,
):
    r = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    live = col < K
    if SHARED:
        start = 2 * r * K + col
        a = tl.load(X + start, live, other=0.0).to(tl.float32)
        up = tl.load(X + start + K, live, other=0.0).to(tl.float32)
        # Follow the captured Inductor SiLU pointwise program.
        value = (a / (libdevice.exp(-a) + 1.0)) * up
    else:
        start = r * K + col
        a = tl.load(X + start, live, other=0.0).to(tl.float32)
        g = tl.load(G + start, live, other=0.0).to(tl.float32)
        value = a * tl.sigmoid(g)
    # The graph materializes one BF16 row immediately before the native
    # symmetric quantizer. Do not quantize unrounded FP32 values.
    rounded = value.to(tl.bfloat16).to(tl.float32)
    amax = tl.max(tl.abs(rounded), axis=0)
    safe = tl.where(amax == 0.0, 1.0, amax)
    if PRECISE:
        scale = tl.div_rn(amax, 127.0)
        inv = tl.div_rn(127.0, safe)
    else:
        scale = amax / 127.0
        inv = 127.0 / safe
    out = libdevice.nearbyint(rounded * inv)
    tl.store(Q + r * K + col, out.to(tl.int8), live)
    tl.store(S + r, scale)


def dispatch(x, gate, precise=True, waves=4):
    shared = gate is None
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or not x.is_contiguous()
        or (shared and x.shape[1] != 3072)
        or (
            not shared
            and (
                x.shape[1] not in (8192, 16384)
                or gate.shape != x.shape
                or not gate.is_contiguous()
                or gate.device != x.device
                or gate.dtype != x.dtype
            )
        )
        or waves not in (2, 4, 8)
    ):
        raise ValueError("Unexpected EP8 gated output")
    m, k = x.shape
    if shared:
        k = k // 2
    q = torch.empty((m, k), device=x.device, dtype=torch.int8)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    if m:
        _ep8_act_quant[(m,)](
            x,
            gate,
            q,
            s,
            k,
            triton.next_power_of_2(k),
            shared,
            precise,
            num_warps=waves,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return q, s
