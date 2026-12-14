# SPDX-License-Identifier: Apache-2.0
"""Experimental BF16 Qwen4 tiny-batch MoE without token sorting."""

import os
import torch, triton
import triton.language as tl


@triton.jit
def _g1(X, W, I, H, K: tl.constexpr, N: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    route = tl.program_id(0)
    row = route // T
    expert = tl.load(I + route).to(tl.int64)
    n = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, K)
    x = tl.load(X + row * K + k).to(tl.float32)
    gate = tl.load(
        W + expert * (2 * N * K) + n[:, None] * K + k[None, :], n[:, None] < N, other=0
    ).to(tl.float32)
    up = tl.load(
        W + expert * (2 * N * K) + (n[:, None] + N) * K + k[None, :],
        n[:, None] < N,
        other=0,
    ).to(tl.float32)
    g = tl.sum(gate * x[None, :], 1).to(tl.bfloat16).to(tl.float32)
    u = tl.sum(up * x[None, :], 1).to(tl.bfloat16).to(tl.float32)
    h = g * tl.sigmoid(g) * u
    tl.store(H + route * N + n, h, n < N)


@triton.jit
def _g2(
    H, W, I, P, Y, K: tl.constexpr, N: tl.constexpr, T: tl.constexpr, B: tl.constexpr
):
    route = tl.program_id(0)
    expert = tl.load(I + route).to(tl.int64)
    k = tl.program_id(1) * B + tl.arange(0, B)
    n = tl.arange(0, N)
    h = tl.load(H + route * N + n).to(tl.float32)
    w = tl.load(
        W + expert * (K * N) + k[:, None] * N + n[None, :], k[:, None] < K, other=0
    ).to(tl.float32)
    y = tl.sum(w * h[None, :], 1)
    weight = tl.load(P + route)
    tl.store(Y + route * K + k, y * weight, k < K)


@triton.jit
def _combine(Y, O, K: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    k = tl.program_id(1) * B + tl.arange(0, B)
    t = tl.arange(0, T)
    y = tl.load(Y + (row * T + t[:, None]) * K + k[None, :], k[None, :] < K, other=0)
    tl.store(O + row * K + k, tl.sum(y, 0), k < K)


def tiny_moe(x, w1, w2, weights, ids, b1=4, b2=16):
    m, k = x.shape
    n = w2.shape[2]
    t = ids.shape[1]
    h = torch.empty((m, t, n), device=x.device, dtype=x.dtype)
    y = torch.empty((m, t, k), device=x.device, dtype=torch.float32)
    o = torch.empty_like(x)
    _g1[(m * t, triton.cdiv(n, b1))](x, w1, ids, h, k, n, t, b1, num_warps=4)
    _g2[(m * t, triton.cdiv(k, b2))](h, w2, ids, weights, y, k, n, t, b2, num_warps=4)
    _combine[(m, triton.cdiv(k, 256))](y, o, k, t, 256, num_warps=4)
    return o


from vllm.utils.torch_utils import direct_register_custom_op


def _fake(x, w1, w2, weights, ids):
    return torch.empty_like(x)


def _execute(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    return tiny_moe(x, w1, w2, weights, ids)


direct_register_custom_op(
    op_name="hcu_qwen4_tiny_bf16_moe",
    op_func=_execute,
    fake_impl=_fake,
)


def enable_qwen4_tiny_moe():
    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT or os.getenv("HCU_QWEN4_TINY_MOE", "0") != "1":
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return
    from hcu_adapter.bridges import vllm_moe_aiter as bridge

    # Expert selection can happen after checkpoint loading, later than the
    # model's LM-head hook. Preserve vendor publication and install afterward.
    compatibility = bridge.HcuUnquantizedAiterCompatibility
    if not getattr(compatibility.prepare, "_hcu_qwen4_tiny_prepare", False):
        prepare = compatibility.prepare

        def prepare_and_install():
            prepare()
            _install_dispatch(bridge)

        prepare_and_install._hcu_qwen4_tiny_prepare = True
        compatibility.prepare = staticmethod(prepare_and_install)
    _install_dispatch(bridge)


def _install_dispatch(bridge):
    original = bridge._OP
    if original is None or getattr(original, "_hcu_qwen4_tiny", False):
        return

    def route(hidden, w1, w2, weights, ids, activation):
        # The bridge's semantic, raw-layout, scale and tensor checks have
        # already run. Keep this dispatcher bounded to Qwen4's exact shape.
        if (
            activation == 0
            and hidden.dtype == w1.dtype == w2.dtype == torch.bfloat16
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= 4
            and hidden.shape[1] == 2048
            and w1.shape == (256, 1024, 2048)
            and w2.shape == (256, 2048, 512)
            and ids.shape == weights.shape == (hidden.shape[0], 8)
            and ids.dtype == torch.int32
            and weights.dtype == torch.float32
            and all(t.is_contiguous() for t in (hidden, w1, w2, weights, ids))
        ):
            return torch.ops.vllm.hcu_qwen4_tiny_bf16_moe(hidden, w1, w2, weights, ids)
        return original(hidden, w1, w2, weights, ids, activation)

    route._hcu_qwen4_tiny = True
    bridge._OP = route
    from vllm.logger import init_logger

    init_logger("vllm.hcu_qwen4").info("Enabled experimental HCU Qwen4 tiny BF16 MoE")
