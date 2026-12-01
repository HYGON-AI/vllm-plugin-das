# SPDX-License-Identifier: Apache-2.0
"""Reuse Core's loaded BF16x3 weights for the gfx936 Flash router."""

from types import MethodType

import torch

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.utils.torch_utils import direct_register_custom_op

from .runtime import is_hcu_platform


_QUALIFIED_ROWS = (3072, 4096, 8256, 16384)


def _project(x: torch.Tensor, weight: torch.Tensor, weights_bf16x3: torch.Tensor) -> torch.Tensor:
    # Keep the token-count check in the custom op for PIECEWISE compilation.
    # On gfx936 the same vendor routine loses at 2048 rows and below.
    if x.shape[0] in _QUALIFIED_ROWS and x.stride(1) == 1 and x.device == weights_bf16x3.device:
        from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_rocm import (
            bf16x3_router_gemm,
        )

        return bf16x3_router_gemm(x, weights_bf16x3)
    return torch.nn.functional.linear(x.float(), weight)


def _project_fake(x, weight, weights_bf16x3):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


direct_register_custom_op("hcu_hyv4_flash_router_blaslt", _project, fake_impl=_project_fake)


def _forward(gate, x):
    if gate.allow_rocm_bf16x3_router_gemm and gate._bf16x3_weight is not None and x.dtype == torch.bfloat16:
        return gate._return(torch.ops.vllm.hcu_hyv4_flash_router_blaslt(
            x, gate.weight, gate._bf16x3_weight,
        ))
    return gate._hcu_flash_original_forward(x)


def bind_flash_gate(gate, quant_config):
    from .aiter_w4a8_moe import HYV4FlashAiterW4A8Config

    if (type(gate) is not GateLinear or not gate.is_unquantized
            or not isinstance(quant_config, HYV4FlashAiterW4A8Config)
            or envs.VLLM_BATCH_INVARIANT or not is_hcu_platform() or not torch.cuda.is_available()
            or torch.cuda.get_device_properties().gcnArchName.split(":")[0] != "gfx936"):
        return
    offload = get_current_vllm_config().offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        return
    try:
        from vllm.model_executor.layers.fused_moe.router.gate_linear import _GateLinearMethod
    except ImportError:
        return
    # Reuse the Core's reload hook and account for derived storage before
    # KV cache profiling. The checkpoint parameter and its key stay live.
    gate.allow_rocm_bf16x3_router_gemm = True
    gate.quant_method = _GateLinearMethod()
    gate._hcu_flash_original_forward = gate.forward
    gate.forward = MethodType(_forward, gate)
