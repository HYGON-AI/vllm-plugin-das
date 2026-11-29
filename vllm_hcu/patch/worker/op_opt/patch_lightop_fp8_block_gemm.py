# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Use LightOp for selected Qwen block FP8 projections on HCU."""

from __future__ import annotations

import functools
from inspect import signature
from types import ModuleType

import torch

from vllm_hcu.platforms import envs as henvs

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.model_executor.kernels.linear.scaled_mm.triton"
PATCH_ID = "worker.op_opt.scaled_mm.lightop_fp8_block_gemm"
_CLASS = f"{TARGET_MODULE}.TritonFp8BlockScaledMMKernel"
TARGETS = (
    f"{_CLASS}.process_weights_after_loading",
    f"{_CLASS}.apply_block_scaled_mm",
)
_MARKER = "_vllm_hcu_lightop_fp8_block_gemm_applied"
_WRAPPER = "_vllm_hcu_lightop_fp8_block_gemm_wrapper"
_OP = "hcu_lightop_fp8_block_gemm"
_BLOCK = 128
# The reviewed hipBLASLt binding can return an uninitialized tensor for an
# unsupported algorithm. Keep the default path inside the tested envelope.
_PROJECTIONS = frozenset({
    (5120, 6144), (5120, 17408), (14336, 5120), (16384, 5120), (34816, 5120),
})
_PREFILL_ROWS = frozenset({512, 1024, 2048, 4096, 4148, 8192, 12676, 16384})


@functools.lru_cache(maxsize=2)
def _backend(architecture: str):
    try:
        from lightop.gemm_ops import BlockSize, hipblaslt_w8a8_blockwise_gemm

        if architecture == "gfx946":
            # The updated LightOp wrapper exposes its reference fallback.
            # Older bindings could return uninitialized output on failure.
            from lightop._lmslim_native.quantize import quant_ops

            if not callable(getattr(quant_ops, "_blockwise_gemm_torch", None)):
                return None

        block = BlockSize.block_128x128
        torch.ops.lmslim.hipblaslt_gemm_blockwise
        parameters = tuple(signature(hipblaslt_w8a8_blockwise_gemm).parameters)
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        return None
    if parameters[:10] != (
        "a", "b", "scale_a", "scale_b", "m", "n", "k",
        "transpose_flag", "out_dtype", "block_size",
    ):
        return None
    return hipblaslt_w8a8_blockwise_gemm, block


@functools.lru_cache(maxsize=None)
def _device_architecture(device: torch.device) -> str:
    if device.type != "cuda" or torch.version.hip is None:
        return ""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]


def _eligible_weights(weight, scale) -> bool:
    if (
        weight.ndim != 2
        or tuple(weight.shape) not in _PROJECTIONS
        or weight.dtype != torch.float8_e4m3fn
        or scale is None
        or scale.device != weight.device
        or scale.dtype != torch.float32
    ):
        return False
    n, k = weight.shape
    return (
        tuple(scale.shape) == (n // _BLOCK, k // _BLOCK)
        and _device_architecture(weight.device) in ("gfx938", "gfx946")
    )


def _dispatch(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    fallback = torch.ops.vllm.w8a8_triton_block_scaled_mm_func
    if (
        out_dtype != torch.bfloat16
        or not henvs.lightop_fp8_block_gemm_enabled()
        or not _eligible_weights(B, Bs)
        or A.ndim != 2
        or A.device != B.device
        or A.dtype != B.dtype
        or As.device != A.device
        or As.dtype != torch.float32
    ):
        return fallback(A, B, As, Bs, [_BLOCK, _BLOCK], out_dtype)
    m, k = A.shape
    n = B.size(0)
    if (
        k != B.size(1)
        or not (1 <= m <= 256 or m in _PREFILL_ROWS)
        or tuple(As.shape) != (m, k // _BLOCK)
        or not B.t().is_contiguous()
        or not Bs.t().is_contiguous()
    ):
        return fallback(A, B, As, Bs, [_BLOCK, _BLOCK], out_dtype)

    provider = _backend(_device_architecture(B.device))
    if provider is None:
        return fallback(A, B, As, Bs, [_BLOCK, _BLOCK], out_dtype)
    gemm, block = provider
    ok, result = gemm(
        A.contiguous(), B.t(), As.contiguous(), Bs.t(),
        m, n, k, "NN", out_dtype, block,
    )
    if not ok:
        return fallback(A, B, As, Bs, [_BLOCK, _BLOCK], out_dtype)
    return result.view(m, n)


def _fake(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return A.new_empty((A.size(0), B.size(0)), dtype=out_dtype)


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    kernel = require_class(target, "TritonFp8BlockScaledMMKernel", _CLASS)
    wrapped = tuple(
        (kernel, name.rsplit(".", 1)[1], name, _WRAPPER) for name in TARGETS
    )
    if already_applied(kernel, _MARKER, wrapped):
        return False

    prepare_original = require_callable(kernel, "process_weights_after_loading", TARGETS[0])
    apply_original = require_callable(kernel, "apply_block_scaled_mm", TARGETS[1])
    require_exact_signature(prepare_original, TARGETS[0], positional=("self", "layer"))
    require_exact_signature(
        apply_original, TARGETS[1], positional=("self", "A", "B", "As", "Bs")
    )
    from vllm.model_executor.utils import replace_parameter
    from vllm.utils.torch_utils import direct_register_custom_op

    if not hasattr(torch.ops.vllm, _OP):
        direct_register_custom_op(_OP, _dispatch, fake_impl=_fake)

    @functools.wraps(prepare_original)
    def prepare(self, layer):
        prepare_original(self, layer)
        if (
            self.config.out_dtype != torch.bfloat16
            or tuple(self.weight_group_shape) != (_BLOCK, _BLOCK)
            or not henvs.lightop_fp8_block_gemm_enabled()
        ):
            return
        params = self._get_layer_params(layer)
        scale_name = (
            params.WEIGHT_SCALE if params.weight_scale_inv is None
            else params.WEIGHT_SCALE_INV
        )
        weight = params.weight
        scale = getattr(layer, scale_name)
        if (
            not _eligible_weights(weight, scale)
            or _backend(_device_architecture(weight.device)) is None
        ):
            return
        # Keep vLLM logical shapes and give both consumers valid strides.
        # Pack only at load time; never copy the weights in a decode step.
        if not weight.t().is_contiguous():
            replace_parameter(layer, params.WEIGHT, weight.detach().t().contiguous().t())
        if not scale.t().is_contiguous():
            replace_parameter(layer, scale_name, scale.detach().t().contiguous().t())

    @functools.wraps(apply_original)
    def apply(self, A, B, As, Bs):
        if (
            self.config.out_dtype == torch.bfloat16
            and tuple(self.weight_group_shape) == (_BLOCK, _BLOCK)
            and henvs.lightop_fp8_block_gemm_enabled()
        ):
            return torch.ops.vllm.hcu_lightop_fp8_block_gemm(A, B, As, Bs, self.config.out_dtype)
        return apply_original(self, A, B, As, Bs)

    setattr(prepare, _WRAPPER, True)
    setattr(apply, _WRAPPER, True)
    kernel.process_weights_after_loading = prepare
    kernel.apply_block_scaled_mm = apply
    setattr(kernel, _MARKER, True)
    return True
