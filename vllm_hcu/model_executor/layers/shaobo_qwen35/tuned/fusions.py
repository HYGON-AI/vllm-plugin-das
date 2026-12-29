# SPDX-License-Identifier: Apache-2.0
"""Opt-in 27B decoder fusions. A quantized pair lives for one consumer only."""

from contextvars import ContextVar
from functools import wraps

import torch
import triton
import triton.language as tl

ROWS = (4, 8, 16, 32, 64, 128, 256)
_pending = ContextVar("q27_projection_input", default=None)


def decoder_scope(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        token = _pending.set([])
        try:
            return fn(*args, **kwargs)
        finally:
            _pending.reset(token)

    return call


def consume(x, consumer):
    slot = _pending.get()
    if slot:
        owner, source, pair = slot.pop()
        if (
            consumer is owner
            and x.shape == source.shape
            and x.device == source.device
            and x.dtype == source.dtype
            and x.stride() == source.stride()
            and x.data_ptr() == source.data_ptr()
        ):
            return pair


def norm_pair(x, residual, w, consumer):
    slot = _pending.get()
    if slot is None:
        return False
    m = x.size(0)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    norm_quant8[(m,)](
        x, residual, w, x, residual, y, s, 1.0e-6, num_warps=4, enable_fp_fusion=True
    )
    slot[:] = [(consumer, x, (y, s))]
    return True


def project_gdn(layer, x, z):
    norm = layer.norm
    w = norm.weight
    m = x.size(0)
    if not (
        m in ROWS
        and x.shape == (m, 48, 128)
        and x.is_contiguous()
        and x.is_cuda
        and z.shape == (m, 6144)
        and z.stride() == (16384, 1)
        and w.shape == (128,)
        and w.is_contiguous()
        and w.device == x.device == z.device
        and x.dtype == z.dtype == w.dtype == torch.bfloat16
        and norm.bias is None
        and norm.eps == 1e-6
        and norm.norm_before_gate
        and norm.group_size in (None, 128)
        and norm.activation in ("silu", "swish")
    ):
        return None
    h = min(4, m // 4)
    y = torch.empty((m, 6144), device=x.device, dtype=x.dtype)
    applygate[(48 * m // h,)](x, z, w, y, h, num_warps=1)
    return layer.out_proj(y)[0]


def mlp_forward(layer, kernel, hit):
    orig = layer.forward
    down = layer.down_proj

    def forward(x):
        if not (
            x.ndim == 2
            and x.size(0) in ROWS
            and x.size(1) == 5120
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and down.tp_size == 1
            and down.bias is None
            and kernel is down.scheme.fp8_linear
            and kernel.config.out_dtype in (None, torch.bfloat16)
        ):
            return orig(x)
        w, swgt, s, ub = kernel._get_layer_params(down)
        if not (
            s is None
            and ub is None
            and w.shape == (17408, 5120)
            and swgt.shape == (5120, 1)
            and w.dtype == torch.float8_e4m3fn
            and swgt.dtype == torch.float32
            and w.device == swgt.device == x.device
        ):
            return orig(x)
        gate, _ = layer.gate_up_proj(x)
        m = x.size(0)
        if not (
            gate.is_contiguous() and gate.shape == (m, 34816) and gate.dtype == x.dtype
        ):
            return down(layer.act_fn(gate))[0]
        y = torch.empty((m, 17408), device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
        sw[(m,)](
            gate,
            y,
            scale,
            17408,
            0,
            num_warps=8 if m < 32 else 4,
            enable_fp_fusion=False,
        )
        hit(f"swiglu-quant {m}")
        return kernel.apply_scaled_mm(
            A=y,
            B=w,
            As=scale,
            Bs=swgt,
            out_dtype=x.dtype,
            bias=None,
            output_shape=[m, 5120],
        )

    return forward


def gemv(x, weight, sa=None, sb=None):
    n = weight.shape[0]
    y = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    mv[(n // 8,)](
        x,
        weight,
        sa,
        sb,
        y,
        n,
        5120,
        8,
        1024,
        sa is not None,
        num_warps=4,
        num_stages=1,
    )
    return y


@triton.jit
def norm_quant8(X, R, W, Out, Residual, Y, S, EPS: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)
    i = tl.arange(0, 4096)
    j = tl.arange(0, 1024) + 4096
    a = row[:, None] * 5120 + i[None, :]
    b = row[:, None] * 5120 + j[None, :]
    x = tl.load(X + a).to(tl.float32) + tl.load(R + a).to(tl.float32)
    y = tl.load(X + b).to(tl.float32) + tl.load(R + b).to(tl.float32)
    u = 1.0 + tl.load(W + i).to(tl.float32)
    v = 1.0 + tl.load(W + j).to(tl.float32)
    invr = tl.rsqrt((tl.sum(x * x, 1) + tl.sum(y * y, 1)) / 5120.0 + EPS)
    tl.store(Residual + a, x)
    tl.store(Residual + b, y)
    p = (x * invr[:, None] * u[None, :]).to(tl.bfloat16)
    q = (y * invr[:, None] * v[None, :]).to(tl.bfloat16)
    tl.store(Out + a, p)
    tl.store(Out + b, q)
    g = p.to(tl.float32)
    h = q.to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(g), 1), tl.max(tl.abs(h), 1))
    scale = tl.maximum(peak / 448.0, 1.0 / (448.0 * 512.0))
    tl.store(S + row, scale)
    s = scale[:, None]
    inv = 1.0 / s
    m = g * inv
    n = h * inv
    ya = tl.fma(tl.fma(m, s, -g), -inv, m).to(tl.float8e4nv)
    y0, y1 = tl.split(tl.reshape(ya, (1, 2048, 2)))
    ia = tl.arange(0, 2048)[None, :] * 2 + row[:, None] * 5120
    tl.store(Y + ia, y0)
    tl.store(Y + ia + 1, y1)
    tl.store(Y + b, tl.fma(tl.fma(n, s, -h), -inv, n).to(tl.float8e4nv))


@triton.jit
def applygate(X, Z, W, Y, H: tl.constexpr):
    row = tl.program_id(0) * H + tl.arange(0, H)
    c = tl.arange(0, 128)
    col = row[:, None] * 128 + c[None, :]
    x = tl.load(X + col).to(tl.float32)
    z = tl.load(
        Z + (row // 48)[:, None] * 16384 + (row % 48)[:, None] * 128 + c[None, :]
    ).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / 128.0 + 1e-6)
    y = (x * rstd[:, None]) * w[None, :]
    y *= z * tl.sigmoid(z)
    tl.store(Y + col, y)


@triton.jit
def sw(X, Y, S, N: tl.constexpr, TYPE: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, 32768)
    a = tl.load(X + row * N * 2 + i, i < N, 0.0).to(tl.float32)
    b = tl.load(X + row * N * 2 + N + i, i < N, 0.0).to(tl.float32)
    if TYPE == 0:
        h = (
            ((a / (1 + tl.exp(-a))).to(tl.bfloat16).to(tl.float32) * b)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    else:
        h = (
            ((a * tl.sigmoid(a)).to(tl.bfloat16).to(tl.float32) * b)
            .to(tl.bfloat16)
            .to(tl.float32)
        )
    s = tl.maximum(tl.max(tl.abs(h), 0) / 448.0, 1.0 / (448.0 * 512.0))
    inv = 1.0 / s
    r = h * inv
    y = tl.fma(tl.fma(r, s, -h), -inv, r)
    tl.store(Y + row * N + i, y.to(tl.float8e4nv), i < N)
    tl.store(S + row, s)


@triton.jit
def mv(
    X,
    W,
    A,
    D,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FP: tl.constexpr,
):
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    c = tl.arange(0, BK)
    acc = tl.full((BN, BK), 0.0, tl.float32)
    for it in range(K // BK):
        x = tl.load(X + it * BK + c).to(tl.float32)
        w = tl.load(W + j[:, None] * K + it * BK + c[None, :]).to(tl.float32)
        acc += w * x[None, :]
    y = tl.sum(acc, 1)
    if FP:
        y = y * tl.load(A) * tl.load(D + j)
    tl.store(Y + j, y)
