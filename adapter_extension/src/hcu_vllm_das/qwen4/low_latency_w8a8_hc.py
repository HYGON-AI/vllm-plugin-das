# SPDX-License-Identifier: Apache-2.0
"""Qualified opt-in BF16 HC projection fusion for Qwen4 SlimQuant W8A8."""

import os

import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.models.qwen4_exp.amd.ops.hc import (
    _hc_gate_mix,
    _hc_silu,
    grouped_gemma_rmsnorm,
    hc_combine_norm,
)
from vllm.utils.torch_utils import direct_register_custom_op


_w4a8_down_2warps = False


@triton.jit
def _hc_down_gemv_silu(X, W, Y, SX: tl.constexpr):
    n = tl.program_id(0)
    k = tl.arange(0, 8192)
    w = tl.load(W + n * 8192 + k).to(tl.float32)
    x = tl.load(X + k).to(tl.float32)
    down = tl.sum(w * x, 0).to(tl.bfloat16).to(tl.float32)
    a = down / 4.0
    value = tl.where(n < 256, a * tl.sigmoid(a), down)
    tl.store(Y + n, value)


@triton.jit
def _hc_up_mix(L, W, X, Y, M: tl.constexpr, SL: tl.constexpr, SX: tl.constexpr):
    # Same BF16 projection boundary as BLAS -> gate-mix. Keep the upstream
    # stream sum order to avoid introducing a different reduction tree.
    BN: tl.constexpr = 32
    m = tl.arange(0, 16)
    a = tl.arange(0, 4 * BN)
    n = a // BN * 2048 + tl.program_id(0) * BN + a % BN
    k = tl.arange(0, 128)
    acc = tl.zeros((16, 4 * BN), tl.float32)
    for base in range(0, 256, 128):
        low = tl.load(L + m[:, None] * SL + base + k[None, :], m[:, None] < M, other=0)
        w = tl.load(W + n[None, :] * 256 + base + k[:, None])
        acc += tl.dot(low, w)
    gate = acc.to(tl.bfloat16).to(tl.float32)
    x = tl.load(X + m[:, None] * SX + n[None, :], m[:, None] < M, other=0).to(tl.float32)
    terms = tl.reshape(tl.sigmoid(gate) * x, (16, 4, BN))
    stream = tl.arange(0, 4)
    val = tl.sum(tl.where(stream[None, :, None] == 0, terms, 0), axis=1)
    for h in tl.static_range(1, 4):
        val += tl.sum(tl.where(stream[None, :, None] == h, terms, 0), axis=1)
    inner = tl.program_id(0) * BN + tl.arange(0, BN)
    tl.store(Y + m[:, None] * 2048 + inner[None, :], val / 4.0, m[:, None] < M)


def hc_projection_mix(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    if m == 1:
        down = x.new_empty((m, 272))
        _hc_down_gemv_silu[(272,)](x, w_down, down, x.stride(0), num_warps=4)
        lowrank = down[:, :256]
    elif (m == 4 or (m == 3 and os.getenv("HCU_QWEN4_HC_M3_MFMA", "0") == "1")) and os.getenv("HCU_QWEN4_HC_TILE_BUNDLE", "0") == "1":
        from .low_latency_hc_down_mfma_candidate import project
        down = project(
            x, w_down, bn=32, bk=128, split=16,
            warps=2 if m == 3 and _w4a8_down_2warps else 4, stages=2,
        )
        lowrank = down[:, :256]
    else:
        down = rocm_unquantized_gemm_impl(x, w_down)
        lowrank = _hc_silu(down[:, :256], 4)
    if 1 <= m <= 4 and os.getenv("HCU_QWEN4_HC_TILE_BUNDLE", "0") == "1":
        from .low_latency_hc_up_tiled_candidate import hc_up_mix_tiled
        output = x.new_empty((m, 2048))
        hc_up_mix_tiled[(256,)](
            lowrank, w_up, x, output, m, lowrank.stride(0), x.stride(0), 8,
            num_warps=2, num_stages=2 if m == 4 else 1,
        )
    elif 1 <= m <= 4:
        output = x.new_empty((m, 2048))
        _hc_up_mix[(64,)](
            lowrank, w_up, x, output, m, lowrank.stride(0), x.stride(0),
            num_warps=4, num_stages=1,
        )
    else:
        output = _hc_gate_mix(x, rocm_unquantized_gemm_impl(lowrank, w_up), 4)
    return output, down[:, 256:260]


def _fake(x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor):
    down = x.new_empty((x.shape[0], 272))
    return x.new_empty((x.shape[0], 2048)), down[:, 256:260]


direct_register_custom_op(
    op_name="hcu_qwen4_hc_projection_mix", op_func=hc_projection_mix, fake_impl=_fake
)


def enable_qwen4_hc_fusion(module):
    from types import MethodType
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from hcu_vllm_das.slimquant import SlimQuantConfig
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear, ReplicatedLinear, UnquantizedLinearMethod,
    )
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

    if envs.VLLM_BATCH_INVARIANT or os.getenv("HCU_QWEN4_HC_FUSION", "0") != "1":
        return
    context = get_current_vllm_config_or_none()
    if not isinstance(getattr(context, "quant_config", None), SlimQuantConfig):
        return
    if "Qwen4ExpForConditionalGeneration" not in (getattr(context.model_config.hf_config, "architectures", None) or []):
        return
    if torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938":
        return

    def compatible(hc):
        down = hc.input_mix_weight_down_block_inject
        up = hc.input_mix_weight_up
        return (
            type(down) is MergedColumnParallelLinear
            and type(up) is ReplicatedLinear
            and type(down.quant_method) is UnquantizedLinearMethod
            and type(up.quant_method) is UnquantizedLinearMethod
            and down.weight.shape == (272, 8192)
            and up.weight.shape == (8192, 256)
            and down.weight.dtype == up.weight.dtype == torch.bfloat16
            and down.weight.is_contiguous() and up.weight.is_contiguous()
        )

    def mix(hc, hidden_states):
        if not compatible(hc):
            return hc._hcu_original_mix(hidden_states)
        xn = grouped_gemma_rmsnorm(
            hidden_states, hc.hc_norm.weight, hc.config.rms_norm_eps, 4
        )
        output, injection = torch.ops.vllm.hcu_qwen4_hc_projection_mix(
            xn, hc.input_mix_weight_down_block_inject.weight, hc.input_mix_weight_up.weight
        )
        return hidden_states, output, injection

    def combine_and_mix(hc, hidden_states, prev_block_output, prev_injection):
        if not compatible(hc):
            return hc._hcu_original_combine_and_mix(hidden_states, prev_block_output, prev_injection)
        hidden_states, xn = hc_combine_norm(
            hidden_states, prev_block_output, prev_injection,
            hc.hc_norm.weight, hc.config.rms_norm_eps, 4,
        )
        output, injection = torch.ops.vllm.hcu_qwen4_hc_projection_mix(
            xn, hc.input_mix_weight_down_block_inject.weight, hc.input_mix_weight_up.weight
        )
        return hidden_states, output, injection

    count = 0
    for hc in module.modules():
        if (
            isinstance(hc, GatedResidual) and hc.use_combine
            and hc.hc_count == 4 and hc.hidden_size == 2048 and hc.hc_lowrank == 256
            and hc.pad_size == 12 and getattr(hc, "hc_two_stage_max_tokens", 0) == 0
            and not hasattr(hc, "_hcu_original_mix") and compatible(hc)
        ):
            hc._hcu_original_mix = hc.mix
            hc._hcu_original_combine_and_mix = hc.combine_and_mix
            hc.mix = MethodType(mix, hc)
            hc.combine_and_mix = MethodType(combine_and_mix, hc)
            count += 1
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info("Enabled HC projection fusion on %d mixers", count)
