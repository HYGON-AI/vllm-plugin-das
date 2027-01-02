# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared LightOp LayerNorm OOT operator for vLLM 0.36.

vLLM 0.36's ``LayerNorm`` CustomOp defaults to PyTorch ``F.layer_norm`` on
CUDA/ROCm. On HCU (both gfx936 and gfx938), ``lightop.layer_norm(..., out=out)``
is 1.22x-3.53x faster than Inductor-compiled ``F.layer_norm`` and 1.05x-1.79x
faster than eager ATen across vision towers, audio encoders, and dense LLMs
while maintaining ``cos=1.0000000`` parity.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .environment import optional_custom_ops_allowed

_LOCK = threading.Lock()
_OPS_REGISTERED = False
_INSTALLED = False
_PROVIDER = None
_PROVIDER_FAILED = False


def _logger():
    from vllm.logger import init_logger

    return init_logger(f"vllm.{__name__}")


def _get_lightop_layer_norm():
    global _PROVIDER, _PROVIDER_FAILED
    if _PROVIDER is not None:
        return _PROVIDER
    if _PROVIDER_FAILED:
        return None
    import torch

    # Never acquire a Python threading.Lock while Dynamo is tracing fullgraph.
    if torch.compiler.is_compiling():
        return None
    with _LOCK:
        if _PROVIDER is not None:
            return _PROVIDER
        if _PROVIDER_FAILED:
            return None
        try:
            import lightop

            fn = getattr(lightop, "layer_norm", None)
            if not callable(fn):
                _PROVIDER_FAILED = True
                return None
            _PROVIDER = fn
            return fn
        except Exception:
            _PROVIDER_FAILED = True
            return None


def _layer_norm_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    import torch

    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    fn = _get_lightop_layer_norm()
    if fn is None:
        raise RuntimeError("lightop.layer_norm is unavailable")
    # Pass an explicit output buffer so lightop.layer_norm never overwrites x.
    fn(x, weight, bias, float(eps), out=out)
    return out


def _layer_norm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    import torch

    del weight, bias, eps
    return torch.empty_like(x)


def _ensure_custom_op_registered() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    with _LOCK:
        if _OPS_REGISTERED:
            return
        import torch
        from vllm.utils.torch_utils import direct_register_custom_op

        globals()["torch"] = torch
        if not hasattr(torch.ops.vllm, "hcu_layer_norm_lightop"):
            direct_register_custom_op(
                op_name="hcu_layer_norm_lightop",
                op_func=_layer_norm_impl,
                mutates_args=[],
                fake_impl=_layer_norm_fake,
            )
        _OPS_REGISTERED = True


def _bind_layernorm(module) -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _ensure_custom_op_registered()
    with _LOCK:
        if _INSTALLED:
            return
        LayerNorm = getattr(module, "LayerNorm", None)
        if LayerNorm is None or not callable(getattr(LayerNorm, "register_oot", None)):
            return

        import torch
        from vllm import envs
        from vllm.model_executor.custom_op import (
            get_cached_compilation_config,
        )

        @LayerNorm.register_oot
        class HcuLayerNorm(LayerNorm):
            """Select LightOp for compatible LayerNorm calls, else Core."""

            @classmethod
            def enabled(cls) -> bool:
                core_enabled = super().enabled()
                custom_ops = get_cached_compilation_config().custom_ops
                return core_enabled or (
                    optional_custom_ops_allowed()
                    and not envs.VLLM_BATCH_INVARIANT
                    and f"-{cls.name}" not in custom_ops
                )

            def _can_use_lightop(self, x: torch.Tensor) -> bool:
                if not optional_custom_ops_allowed() or envs.VLLM_BATCH_INVARIANT:
                    return False
                if (
                    len(self.normalized_shape) != 1
                    or self.weight is None
                    or self.bias is None
                    or self._compute_dtype(x) != x.dtype
                ):
                    return False
                compiling = torch.compiler.is_compiling()
                if (
                    not x.is_cuda
                    or x.ndim < 2
                    or (not compiling and x.numel() == 0)
                    or not x.is_contiguous()
                    or x.dtype not in {torch.bfloat16, torch.float16}
                    or x.shape[-1] != self.normalized_shape[0]
                ):
                    return False
                w = self.weight
                b = self.bias
                if (
                    not w.is_cuda
                    or not b.is_cuda
                    or w.device != x.device
                    or b.device != x.device
                    or w.dtype != x.dtype
                    or b.dtype != x.dtype
                    or not w.is_contiguous()
                    or not b.is_contiguous()
                ):
                    return False
                return _get_lightop_layer_norm() is not None

            def forward_hip(self, x: torch.Tensor) -> torch.Tensor:
                if not self._can_use_lightop(x):
                    return super().forward_cuda(x)
                if not torch.compiler.is_compiling():
                    _logger().info_once(
                        "HCU LightOp LayerNorm active (hidden_size=%d, dtype=%s)",
                        self.normalized_shape[0],
                        x.dtype,
                    )
                return torch.ops.vllm.hcu_layer_norm_lightop(
                    x,
                    self.weight,
                    self.bias,
                    float(self.eps),
                )

        HcuLayerNorm.name = LayerNorm.name
        _INSTALLED = True


def install() -> bool:
    """Eagerly register custom op, resolve provider, and hook HcuLayerNorm OOT."""
    from hcu_adapter.infra import post_import

    _ensure_custom_op_registered()
    # Resolve provider availability ahead of Dynamo tracing so the first
    # LayerNorm call inside torch.compile(fullgraph=True) never acquires _LOCK.
    _get_lightop_layer_norm()
    post_import.on_module_loaded(
        "vllm.model_executor.layers.layernorm",
        _bind_layernorm,
    )
    return True


def check_health() -> None:
    return None


__all__ = [
    "check_health",
    "install",
]
