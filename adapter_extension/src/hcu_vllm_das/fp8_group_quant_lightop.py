# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Shared LightOp FP8 group-128 quantization on gfx938 for vLLM 0.36.

Replaces vLLM's Triton ``per_token_group_quant_fp8`` with
``lightop.quant.per_token_group_quant_fp8`` for eligible row-major E4M3FN
group-128 calls on gfx938 (bit-identical output, 1.00x-2.45x faster in HIP
Graph replay). Falls back cleanly to upstream Core for column-major/TMA/UE8M0
scales, non-128 group sizes, non-gfx938 architectures, batch-invariant mode,
or when ``VLLM_HCU_USE_CUSTOM_OPS=0``.
"""

from __future__ import annotations

from functools import lru_cache, wraps
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .environment import optional_custom_ops_allowed

_LOCK = threading.Lock()
_OPS_REGISTERED = False
_HOOKED = False
_PROVIDER = None
_PROVIDER_FAILED = False


def _logger():
    from vllm.logger import init_logger

    return init_logger(f"vllm.{__name__}")


@lru_cache(maxsize=None)
def _is_gfx938(device_index: int) -> bool:
    try:
        import torch

        props = torch.cuda.get_device_properties(device_index)
        return getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"
    except Exception:
        return False


def _get_lightop_group_quant():
    global _PROVIDER, _PROVIDER_FAILED
    if _PROVIDER is not None:
        return _PROVIDER
    if _PROVIDER_FAILED:
        return None
    import torch

    if torch.compiler.is_compiling():
        return None
    with _LOCK:
        if _PROVIDER is not None:
            return _PROVIDER
        if _PROVIDER_FAILED:
            return None
        try:
            from lightop.quant import per_token_group_quant_fp8

            if not callable(per_token_group_quant_fp8):
                _PROVIDER_FAILED = True
                return None
            _PROVIDER = per_token_group_quant_fp8
            return per_token_group_quant_fp8
        except Exception:
            _PROVIDER_FAILED = True
            return None


def _group_quant_impl(
    x: torch.Tensor,
    group_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    fn = _get_lightop_group_quant()
    if fn is None:
        raise RuntimeError("lightop.quant.per_token_group_quant_fp8 is unavailable")
    return fn(
        x,
        group_size=group_size,
        eps=float(eps),
        dtype=torch.float8_e4m3fn,
        column_major_scales=False,
        use_ue8m0=False,
    )


def _group_quant_fake(
    x: torch.Tensor,
    group_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    del eps
    out_q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    out_s = torch.empty(
        x.shape[:-1] + (x.shape[-1] // group_size,),
        device=x.device,
        dtype=torch.float32,
    )
    return out_q, out_s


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
        direct_register_custom_op(
            op_name="hcu_per_token_group_quant_fp8_lightop",
            op_func=_group_quant_impl,
            mutates_args=[],
            fake_impl=_group_quant_fake,
        )
        _OPS_REGISTERED = True


def _can_use_lightop_group_quant(
    x: torch.Tensor,
    group_size: int,
    dtype: torch.dtype | None,
    column_major_scales: bool,
    tma_aligned_scales: bool,
    out_q: torch.Tensor | None,
    use_ue8m0: bool | None,
    *,
    is_e8m0_default: bool = False,
) -> bool:
    if not optional_custom_ops_allowed():
        return False
    import torch
    from vllm import envs

    if envs.VLLM_BATCH_INVARIANT:
        return False
    effective_ue8m0 = is_e8m0_default if use_ue8m0 is None else bool(use_ue8m0)
    if (
        group_size != 128
        or column_major_scales
        or tma_aligned_scales
        or effective_ue8m0
        or out_q is not None
    ):
        return False
    if dtype is not None and dtype != torch.float8_e4m3fn:
        return False
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim < 2
        or x.numel() == 0
        or not x.is_contiguous()
        or x.dtype not in {torch.bfloat16, torch.float16}
        or x.shape[-1] % group_size != 0
    ):
        return False
    if not _is_gfx938(x.device.index or 0):
        return False
    return _get_lightop_group_quant() is not None


def _bind_fp8_utils(module) -> None:
    global _HOOKED
    original = getattr(module, "per_token_group_quant_fp8", None)
    if original is None or getattr(original, "_hcu_lightop_fp8_group_quant", False):
        _HOOKED = True
        return

    @wraps(original)
    def hcu_per_token_group_quant_fp8(
        x: torch.Tensor,
        group_size: int,
        eps: float = 1e-10,
        dtype: torch.dtype | None = None,
        column_major_scales: bool = False,
        tma_aligned_scales: bool = False,
        out_q: torch.Tensor | None = None,
        use_ue8m0: bool | None = None,
        *args,
        **kwargs,
    ):
        is_e8m0_fn = getattr(module, "is_deep_gemm_e8m0_used", None)
        is_e8m0_default = bool(is_e8m0_fn()) if (use_ue8m0 is None and callable(is_e8m0_fn)) else False
        if (
            not args
            and not kwargs
            and _can_use_lightop_group_quant(
                x=x,
                group_size=group_size,
                dtype=dtype,
                column_major_scales=column_major_scales,
                tma_aligned_scales=tma_aligned_scales,
                out_q=out_q,
                use_ue8m0=use_ue8m0,
                is_e8m0_default=is_e8m0_default,
            )
        ):
            import torch

            _ensure_custom_op_registered()
            if not torch.compiler.is_compiling():
                _logger().info_once(
                    "HCU LightOp per_token_group_quant_fp8 active "
                    "(group_size=%d, dtype=%s)",
                    group_size,
                    x.dtype,
                )
            return torch.ops.vllm.hcu_per_token_group_quant_fp8_lightop(
                x,
                int(group_size),
                float(eps),
            )
        if not args:
            return original(
                x,
                group_size,
                eps=eps,
                dtype=dtype,
                column_major_scales=column_major_scales,
                tma_aligned_scales=tma_aligned_scales,
                out_q=out_q,
                use_ue8m0=use_ue8m0,
                **kwargs,
            )
        return original(
            x,
            group_size,
            eps,
            dtype,
            column_major_scales,
            tma_aligned_scales,
            out_q,
            use_ue8m0,
            *args,
            **kwargs,
        )

    hcu_per_token_group_quant_fp8._hcu_lightop_fp8_group_quant = True
    hcu_per_token_group_quant_fp8._hcu_original = original
    module.per_token_group_quant_fp8 = hcu_per_token_group_quant_fp8
    _HOOKED = True


def install() -> bool:
    """Register custom op, resolve provider, and hook gfx938 FP8 group-128 quant."""
    from hcu_adapter.infra import post_import

    _ensure_custom_op_registered()
    _get_lightop_group_quant()
    post_import.on_module_loaded(
        "vllm.model_executor.layers.quantization.utils.fp8_utils",
        _bind_fp8_utils,
    )
    return True


def check_health() -> None:
    return None


__all__ = [
    "check_health",
    "install",
]
