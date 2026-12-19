# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 small-batch BF16 HC fusion for Qwen4 CT W4A8.

The existing HC component is supported separately on gfx936. Restrict its
installer to the tested model, hardware, linears, layouts and 1..4 rows.
The opaque op retains the original projection recipe for larger row counts;
unsupported configurations retain the original mixer methods.
"""
import os
from types import MethodType

import torch
from collections import Counter
from vllm.utils.torch_utils import direct_register_custom_op

_dispatch_counts = Counter()


def projection_mix(x: torch.Tensor, w_down: torch.Tensor,
                   w_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Dispatch on the real row count INSIDE this opaque op. The backbone is
    # compiled with a large profile batch; a Python <=4 branch in its wrapper
    # would freeze the native branch into every small FULL decode graph.
    from .low_latency_w8a8_hc import hc_projection_mix
    _dispatch_counts[int(x.shape[0])] += 1
    return hc_projection_mix(x, w_down, w_up)


def _fake(x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor):
    down = x.new_empty((x.shape[0], 272))
    return x.new_empty((x.shape[0], 2048)), down[:, 256:260]


def audit():
    return {
        "scope": "Eager and graph-capture dispatches; FULL graph replay does not rerun Python counters",
        "selected_calls": sum(v for k, v in _dispatch_counts.items() if 1 <= k <= 4),
        "reference_calls": sum(v for k, v in _dispatch_counts.items() if k > 4),
        "rows": {str(k): v for k, v in sorted(_dispatch_counts.items())},
    }


direct_register_custom_op("hcu_qwen4_gfx936_hc_projection_mix", projection_mix,
                          fake_impl=_fake)


def enable_hc_fusion(module, dtype):
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear, ReplicatedLinear, UnquantizedLinearMethod,
    )
    from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual
    from .ct_w4a8 import Qwen4CTW4A8Config

    if (os.getenv("HCU_QWEN4_GFX936_HC_FUSION", "0") != "1"
            or os.getenv("HCU_QWEN4_HC_TILE_BUNDLE", "0") != "1"
            or os.getenv("HCU_QWEN4_HC_M3_MFMA", "0") != "1"
            or dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx936"):
        return
    context = get_current_vllm_config_or_none()
    if (context is None or type(context.quant_config) is not Qwen4CTW4A8Config
            or context.lora_config is not None
            or context.parallel_config.tensor_parallel_size not in (1, 2)
            or context.parallel_config.enable_expert_parallel
            or "Qwen4ExpForConditionalGeneration" not in (
                getattr(context.model_config.hf_config, "architectures", None) or [])):
        return
    # Import/register the supported op only for explicitly admitted launches.
    from .low_latency_w8a8_hc import hc_projection_mix  # noqa: F401
    from vllm.models.qwen4_exp.amd.ops.hc import (
        grouped_gemma_rmsnorm, hc_combine_norm,
    )

    def compatible(hc):
        down = getattr(hc, "input_mix_weight_down_block_inject", None)
        up = getattr(hc, "input_mix_weight_up", None)
        return (
            type(down) is MergedColumnParallelLinear
            and type(up) is ReplicatedLinear
            and type(down.quant_method) is UnquantizedLinearMethod
            and type(up.quant_method) is UnquantizedLinearMethod
            and down.weight.shape == (272, 8192)
            and up.weight.shape == (8192, 256)
            and down.weight.dtype == up.weight.dtype == torch.bfloat16
            and down.weight.is_cuda and up.weight.device == down.weight.device
            and down.weight.is_contiguous() and up.weight.is_contiguous()
            and down.bias is None and up.bias is None
        )

    def supported(hc, x):
        return (x.ndim == 2 and x.shape[1] == 8192
                and x.dtype == torch.bfloat16 and x.is_cuda and x.stride(1) == 1
                and compatible(hc)
                and x.device == hc.input_mix_weight_down_block_inject.weight.device)

    def mix(hc, hidden_states):
        if not supported(hc, hidden_states):
            return hc._hcu_original_mix(hidden_states)
        xn = grouped_gemma_rmsnorm(
            hidden_states, hc.hc_norm.weight, hc.config.rms_norm_eps, 4)
        output, injection = torch.ops.vllm.hcu_qwen4_gfx936_hc_projection_mix(
            xn, hc.input_mix_weight_down_block_inject.weight,
            hc.input_mix_weight_up.weight)
        return hidden_states, output, injection

    def combine_and_mix(hc, hidden_states, prev_block_output, prev_injection):
        if not supported(hc, hidden_states):
            return hc._hcu_original_combine_and_mix(
                hidden_states, prev_block_output, prev_injection)
        hidden_states, xn = hc_combine_norm(
            hidden_states, prev_block_output, prev_injection,
            hc.hc_norm.weight, hc.config.rms_norm_eps, 4)
        output, injection = torch.ops.vllm.hcu_qwen4_gfx936_hc_projection_mix(
            xn, hc.input_mix_weight_down_block_inject.weight,
            hc.input_mix_weight_up.weight)
        return hidden_states, output, injection

    count = 0
    for hc in module.modules():
        if (type(hc) is GatedResidual and hc.use_combine
                and hc.hc_count == 4 and hc.hidden_size == 2048
                and hc.hc_lowrank == 256 and hc.pad_size == 12
                and getattr(hc, "hc_two_stage_max_tokens", 0) == 0
                and not hasattr(hc, "_hcu_original_mix") and compatible(hc)):
            hc._hcu_original_mix = hc.mix
            hc._hcu_original_combine_and_mix = hc.combine_and_mix
            hc._hcu_gfx936_hc_fusion = True
            hc.mix = MethodType(mix, hc)
            hc.combine_and_mix = MethodType(combine_and_mix, hc)
            count += 1
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info(
        "Enabled opt-in gfx936 BF16 HC fusion on %d mixers (1..4 rows)", count)
