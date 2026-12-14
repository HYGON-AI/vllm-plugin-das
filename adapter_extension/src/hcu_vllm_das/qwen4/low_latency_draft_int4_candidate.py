# SPDX-License-Identifier: Apache-2.0
"""Offline W4A8 MTP proposal projection; changes draft logits, no serving hook.

This is not the rejected certified target INT4 interval screen. There is no
target replacement or BF16 refinement. A useful component result still needs
actual draft hidden-state checks and a complete speculative serving trial.
"""
import torch
import triton
import triton.language as tl
from .low_latency_int8_packed_swizzle_candidate import _dot4


@triton.jit
def pack(W, P, S, N: tl.constexpr, GS: tl.constexpr):
    n = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = tl.arange(0, 1024)
    lo = tl.load(W + n[:, None] * 2048 + k[None, :], n[:, None] < N, 0).to(tl.float32)
    hi = tl.load(W + n[:, None] * 2048 + 1024 + k[None, :], n[:, None] < N, 0).to(tl.float32)
    if GS == 2048:
        amax = tl.maximum(tl.max(tl.abs(lo), 1), tl.max(tl.abs(hi), 1))
        inv = tl.where(amax == 0., 0., tl.div_rn(7., amax))
        scale = tl.div_rn(amax, 7.)
        lo = lo * inv[:, None]
        hi = hi * inv[:, None]
        tl.store(S + n, scale, n < N)
    else:
        lg = tl.reshape(lo, (4, 1024 // GS, GS))
        hg = tl.reshape(hi, (4, 1024 // GS, GS))
        al = tl.max(tl.abs(lg), 2)
        ah = tl.max(tl.abs(hg), 2)
        il = tl.where(al == 0., 0., tl.div_rn(7., al))
        ih = tl.where(ah == 0., 0., tl.div_rn(7., ah))
        lo = tl.reshape(lg * il[:, :, None], (4, 1024))
        hi = tl.reshape(hg * ih[:, :, None], (4, 1024))
        g = tl.arange(0, 1024 // GS)
        tl.store(S + n[:, None] * (2048 // GS) + g[None, :], tl.div_rn(al, 7.), n[:, None] < N)
        tl.store(S + n[:, None] * (2048 // GS) + 1024 // GS + g[None, :], tl.div_rn(ah, 7.), n[:, None] < N)
    lo = tl.inline_asm_elementwise('v_rndne_f32 $0, $1', '=v,v', [lo], dtype=tl.float32, is_pure=True, pack=1)
    hi = tl.inline_asm_elementwise('v_rndne_f32 $0, $1', '=v,v', [hi], dtype=tl.float32, is_pure=True, pack=1)
    lo = tl.minimum(tl.maximum(lo, -7.), 7.).to(tl.int32)
    hi = tl.minimum(tl.maximum(hi, -7.), 7.).to(tl.int32)
    tl.store(P + n[:, None] * 1024 + k[None, :], ((lo & 15) | ((hi & 15) << 4)).to(tl.uint8), n[:, None] < N)


@triton.jit
def signed_bytes(nibbles):
    # Extend each independent signed nibble to its INT8 byte without carries.
    return (nibbles | ((nibbles & 0x08080808) * 30)).to(tl.int32)


@triton.jit
def project_packed(Q, QS, W, WS, Y, N: tl.constexpr, GS: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    sx = tl.load(QS)
    if GS == 2048:
        k = tl.arange(0, 256)
        p = tl.load(W + n[:, None] * 256 + k[None, :], n[:, None] < N, 0).to(tl.uint32)
        wl = signed_bytes(p & 0x0f0f0f0f)
        wh = signed_bytes((p >> 4) & 0x0f0f0f0f)
        ql = tl.load(Q + k)
        qh = tl.load(Q + 256 + k)
        dot = tl.sum(_dot4(wl, ql[None, :]) + _dot4(wh, qh[None, :]), 1).to(tl.float32)
        y = (dot * sx) * tl.load(WS + n, n < N, 0)
    else:
        k = tl.arange(0, GS // 4)
        low = tl.full((BN,), 0., tl.float32)
        high = tl.full((BN,), 0., tl.float32)
        for g in tl.static_range(1024 // GS):
            p = tl.load(W + n[:, None] * 256 + g * (GS // 4) + k[None, :], n[:, None] < N, 0).to(tl.uint32)
            wl = signed_bytes(p & 0x0f0f0f0f)
            wh = signed_bytes((p >> 4) & 0x0f0f0f0f)
            ql = tl.load(Q + g * (GS // 4) + k)
            qh = tl.load(Q + 256 + g * (GS // 4) + k)
            dl = tl.sum(_dot4(wl, ql[None, :]), 1).to(tl.float32)
            dh = tl.sum(_dot4(wh, qh[None, :]), 1).to(tl.float32)
            sl = tl.load(WS + n * (2048 // GS) + g, n < N, 0)
            sh = tl.load(WS + n * (2048 // GS) + 1024 // GS + g, n < N, 0)
            low += (dl * sx) * sl
            high += (dh * sx) * sh
        y = low + high
    tl.store(Y + n, y, n < N)


def prepare(weight, group_size=2048):
    assert weight.shape == (248320, 2048) and weight.dtype == torch.bfloat16
    assert weight.is_cuda and weight.is_contiguous() and group_size in (128, 2048)
    n = weight.shape[0]
    packed = torch.empty((n, 1024), device=weight.device, dtype=torch.uint8)
    scale = torch.empty((n, 2048 // group_size), device=weight.device, dtype=torch.float32)
    pack[(triton.cdiv(n, 4),)](weight, packed, scale, n, group_size,
                               num_warps=4, enable_fp_fusion=False)
    return packed, scale


def project(x, bank, group_size=2048, bn=4, warps=2):
    from vllm import _custom_ops as ops
    assert x.shape == (1, 2048) and x.dtype == torch.bfloat16 and x.is_cuda
    packed, scale = bank
    assert packed.shape == (248320, 1024) and packed.dtype == torch.uint8
    assert scale.shape == (248320, 2048 // group_size)
    q, qs, zp = ops.scaled_int8_quant(x.contiguous(), None, None, symmetric=True)
    assert zp is None
    y = x.new_empty((1, 248320))
    project_packed[(triton.cdiv(248320, bn),)](q.view(torch.int32), qs, packed.view(torch.int32),
        scale, y, 248320, group_size, bn, num_warps=warps, enable_fp_fusion=False)
    return y
