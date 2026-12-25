# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import triton
import triton.language as tl


@triton.jit
def q27_signed(X, Y, S, H: tl.constexpr, T: tl.constexpr, MODE: tl.constexpr):
    r = tl.program_id(0)
    i = r * (H + T) + tl.arange(0, H)
    j = r * (H + T) + H + tl.arange(0, T)
    u = tl.load(X + i)
    v = tl.load(X + j)
    if MODE == 5:
        ma = tl.max(u.to(tl.uint16, bitcast=True) & 32767, 0)
        mb = tl.max(v.to(tl.uint16, bitcast=True) & 32767, 0)
        ab = (
            tl.maximum(ma, mb)
            .to(tl.uint16)
            .to(tl.bfloat16, bitcast=True)
            .to(tl.float32)
        )
    else:
        ab = tl.maximum(
            tl.max(tl.abs(u.to(tl.float32)), 0), tl.max(tl.abs(v.to(tl.float32)), 0)
        )
    s = tl.maximum(ab / 448.0, 1.0 / (448.0 * 512.0))
    tl.store(S + r, s)
    if MODE == 0 or MODE == 2:
        a = tl.div_rn(u.to(tl.float32), s)
        b = tl.div_rn(v.to(tl.float32), s)
    else:
        inv = 1.0 / s
        a = u.to(tl.float32) * inv
        b = v.to(tl.float32) * inv
        if MODE == 4 or MODE == 5:
            a = tl.fma(tl.fma(a, s, -u.to(tl.float32)), -inv, a)
            b = tl.fma(tl.fma(b, s, -v.to(tl.float32)), -inv, b)
    tl.store(Y + i, a.to(tl.float8e4nv))
    tl.store(Y + j, b.to(tl.float8e4nv))


@triton.jit
def prepare3(Q, K, A, B, L, DT, Norm, G):
    r = tl.program_id(0)
    t = r // 16
    h = r % 16
    c = tl.arange(0, 128)
    if h < 16:
        pos = t * 16384 + h * 128 + c
        q = tl.load(Q + pos).to(tl.float32)
        k = tl.load(K + pos).to(tl.float32)
        nq = q * tl.rsqrt(tl.sum(q * q, 0) + 1.0e-6) * 0.08838834764831845
        nk = k * tl.rsqrt(tl.sum(k * k, 0) + 1.0e-6)
        tl.store(Norm + (t * 16 + h) * 256 + c, nq)
        tl.store(Norm + (t * 16 + h) * 256 + 128 + c, nk)
    j = h * 3 + tl.arange(0, 4)
    valid = tl.arange(0, 4) < 3
    x = tl.load(A + t * 96 + j, valid, 0.0).to(tl.float32) + tl.load(
        DT + j, valid, 0.0
    ).to(tl.float32)
    d = tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)
    g = tl.exp(-tl.exp(tl.load(L + j, valid, 0.0)) * d)
    beta = tl.sigmoid(tl.load(B + t * 96 + j, valid, 0.0).to(tl.float32))
    tl.store(G + 2 * (t * 48 + j), g, valid)
    tl.store(G + 2 * (t * 48 + j) + 1, beta, valid)


@triton.jit
def q27_prep(Q, K, A, B, L, DT, Norm, G, NR: tl.constexpr, INTER: tl.constexpr):
    r = tl.program_id(0)
    if INTER:
        t = r % (tl.num_programs(0) // (16 // NR))
        start = (r // (tl.num_programs(0) // (16 // NR))) * NR
    else:
        t = r // (16 // NR)
        start = (r % (16 // NR)) * NR
    h = start + tl.arange(0, NR)
    c = tl.arange(0, 128)
    j = start * 3 + tl.arange(0, 4 * NR)
    valid = tl.arange(0, 4 * NR) < 3 * NR
    x = tl.load(A + t * 96 + j, valid, 0.0).to(tl.float32) + tl.load(
        DT + j, valid, 0.0
    ).to(tl.float32)
    al = tl.load(L + j, valid, 0.0)
    b = tl.load(B + t * 96 + j, valid, 0.0).to(tl.float32)
    pos = t * 16384 + h[:, None] * 128 + c[None, :]
    q = tl.load(Q + pos).to(tl.float32)
    k = tl.load(K + pos).to(tl.float32)
    nq = q * tl.rsqrt(tl.sum(q * q, 1)[:, None] + 1.0e-6) * 0.08838834764831845
    nk = k * tl.rsqrt(tl.sum(k * k, 1)[:, None] + 1.0e-6)
    tl.store(Norm + (t * 16 + h[:, None]) * 256 + c[None, :], nq)
    tl.store(Norm + (t * 16 + h[:, None]) * 256 + 128 + c[None, :], nk)
    d = tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)
    g = tl.exp(-tl.exp(al) * d)
    beta = tl.sigmoid(b)
    tl.store(G + 2 * (t * 48 + j), g, valid)
    tl.store(G + 2 * (t * 48 + j) + 1, beta, valid)
