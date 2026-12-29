# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
import torch
import triton
import triton.language as tl


@triton.jit
def q27_norm(X, R, W, Out, Residual, EPS: tl.constexpr, NR: tl.constexpr):
    row = tl.program_id(0) * NR + tl.arange(0, NR)
    i = tl.arange(0, 4096)
    j = tl.arange(0, 1024) + 4096
    a = row[:, None] * 5120 + i[None, :]
    b = row[:, None] * 5120 + j[None, :]
    x = tl.load(X + a).to(tl.float32) + tl.load(R + a).to(tl.float32)
    y = tl.load(X + b).to(tl.float32) + tl.load(R + b).to(tl.float32)
    u = 1.0 + tl.load(W + i).to(tl.float32)
    v = 1.0 + tl.load(W + j).to(tl.float32)
    m = tl.rsqrt((tl.sum(x * x, 1) + tl.sum(y * y, 1)) / 5120.0 + EPS)
    tl.store(Residual + a, x)
    tl.store(Residual + b, y)
    tl.store(Out + a, x * m[:, None] * u[None, :])
    tl.store(Out + b, y * m[:, None] * v[None, :])


def specialize(layer, orig, hit, consumer=None):
    def forward(x, residual=None):
        m = x.shape[0]
        w = layer.weight
        if (
            residual is None
            or x.ndim != 2
            or x.shape[1] != 5120
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or x.shape != residual.shape
            or residual.dtype != x.dtype
            or w.dtype != x.dtype
            or w.shape != (5120,)
            or w.device != x.device
            or residual.device != x.device
            or not x.is_contiguous()
            or not w.is_contiguous()
            or not residual.is_contiguous()
            or layer.variance_epsilon != 1e-6
            or m not in (4, 8, 16, 32, 64, 128, 256)
        ):
            return orig(x, residual)
        if consumer is not None:
            from .fusions import norm_pair

            if norm_pair(x, residual, w, consumer):
                hit(f"add-norm-quant {m}")
                return x, residual
        q27_norm[(m,)](x, residual, w, x, residual, 1.0e-6, 1, num_warps=4)
        hit(f"q27-norm {m}")
        return x, residual

    return forward
