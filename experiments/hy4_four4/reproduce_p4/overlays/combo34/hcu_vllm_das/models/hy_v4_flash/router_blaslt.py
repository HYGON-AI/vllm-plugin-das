# SPDX-License-Identifier: Apache-2.0
"""Reuse Core's loaded BF16x3 weights for the Flash router.

Live gfx938 C34 never binds this helper: the original gate only admits gfx936
and rows (3072, 4096, 8256, 16384). C34 local rows are 10206/10208, so the
router stays on the FP32 `F.linear` fallback. Set
`HCU_HY4_FLASH_ROUTER_BF16X3=1` to admit gfx938 and rows >= 2048. The flag
defaults off, so an unmodified bind still matches the live gfx936 whitelist.
"""

from types import MethodType
import os

import torch

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.utils.torch_utils import direct_register_custom_op

from .runtime import is_hcu_platform

_BIND_LOGGED = False


def _platform_ok() -> bool:
    # This Flash container reports RocmPlatform, so is_hcu_platform() is false
    # even on HCU. gfx938 screening still needs the ROCm device path.
    if is_hcu_platform():
        return True
    try:
        from vllm.platforms import current_platform

        checker = getattr(current_platform, "is_rocm", None)
        return bool(checker()) if callable(checker) else False
    except Exception:
        return False


_QUALIFIED_ROWS = (3072, 4096, 8256, 16384)
_FLAG_MIN_ROWS = 2048
_GFX938_FLAG = "HCU_HY4_FLASH_ROUTER_BF16X3"


def _router_bf16x3_enabled() -> bool:
    return os.getenv(_GFX938_FLAG) == "1"


def _rows_admitted(rows: int) -> bool:
    if _router_bf16x3_enabled():
        return rows >= _FLAG_MIN_ROWS
    return rows in _QUALIFIED_ROWS


def _project(x: torch.Tensor, weight: torch.Tensor, weights_bf16x3: torch.Tensor) -> torch.Tensor:
    # Keep the token-count check in the custom op for PIECEWISE compilation.
    # On gfx936 the same vendor routine loses at 2048 rows and below.
    if _rows_admitted(x.shape[0]) and x.stride(1) == 1 and x.device == weights_bf16x3.device:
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
    from .w4a8 import HYV4FlashW4A8Config

    arch = None
    if torch.cuda.is_available():
        arch = torch.cuda.get_device_properties().gcnArchName.split(":")[0]
    arch_ok = arch == "gfx936" or (_router_bf16x3_enabled() and arch == "gfx938")
    # Live MegaMoE serving promotes FlashMegaMoEConfig, a HYV4FlashW4A8Config
    # subclass. The original AITER-only isinstance check never binds this gate.
    quant_ok = isinstance(quant_config, HYV4FlashW4A8Config)
    if (type(gate) is not GateLinear or not gate.is_unquantized
            or not quant_ok
            or envs.VLLM_BATCH_INVARIANT or not _platform_ok() or not torch.cuda.is_available()
            or not arch_ok):
        print(
            "HY4_ROUTER_BF16X3 skip gate=%s unquant=%s quant=%s platform=%s cuda=%s arch=%s"
            % (
                type(gate).__name__,
                getattr(gate, "is_unquantized", None),
                type(quant_config).__name__,
                _platform_ok(),
                torch.cuda.is_available(),
                arch,
            ),
            flush=True,
        )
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
    global _BIND_LOGGED
    if not _BIND_LOGGED:
        print("HY4_ROUTER_BF16X3 bind arch=%s" % arch, flush=True)
        _BIND_LOGGED = True
