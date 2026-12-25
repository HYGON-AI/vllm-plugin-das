# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Replace Qwen4Exp PLE's graph-unsafe HCU depthwise convolution."""

from __future__ import annotations

import functools
import importlib
import inspect
from types import ModuleType

import torch

from vllm.utils.torch_utils import direct_register_custom_op
from vllm_hcu.platforms.envs import custom_ops_enabled

from ._common import PatchCompatibilityError, require_class

TARGET_MODULE = "vllm.models.qwen4_exp.amd.ple_layer"
REPLACEMENT_MODULE = "vllm_hcu.models.qwen4_exp.amd.ple_layer"
PATCH_ID = "worker.core_fix.qwen4_exp.ple_depthwise_conv1d"
_MARKER = "_vllm_hcu_qwen4_exp_ple_conv_applied"
_WRAPPER = "_vllm_hcu_qwen4_exp_ple_fallback_wrapper"
_NGRAM_WRAPPER = "_vllm_hcu_qwen4_exp_ple_ngram_wrapper"
_NGRAM_OP_REGISTERED = False


def _single_int(value) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return int(value[0])
    return None


def _can_use_hcu_depthwise_conv1d(
    inputs,
    weight,
    bias,
    stride,
    padding,
    dilation,
    groups,
) -> bool:
    stride_value = _single_int(stride)
    padding_value = _single_int(padding)
    dilation_value = _single_int(dilation)
    return bool(
        getattr(inputs, "ndim", None) == 3
        and getattr(weight, "ndim", None) == 3
        and weight.shape[1] == 1
        and inputs.shape[1] == weight.shape[0] == groups
        and (bias is None or tuple(bias.shape) == (groups,))
        and stride_value == 1
        and padding_value is not None
        and padding_value >= 0
        and dilation_value is not None
        and dilation_value > 0
    )


def _depthwise_conv1d(inputs, weight, bias, *, padding: int, dilation: int):
    from vllm_hcu.ops.depthwise_conv1d import depthwise_conv1d

    return depthwise_conv1d(
        inputs,
        weight,
        bias,
        padding=padding,
        dilation=dilation,
    )


class _HcuFunctionalProxy:
    def __init__(self, functional):
        self._functional = functional

    def __getattr__(self, name):
        return getattr(self._functional, name)

    def conv1d(
        self,
        inputs,
        weight,
        bias=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
    ):
        if _can_use_hcu_depthwise_conv1d(
            inputs, weight, bias, stride, padding, dilation, groups
        ):
            return _depthwise_conv1d(
                inputs,
                weight,
                bias,
                padding=_single_int(padding),
                dilation=_single_int(dilation),
            )
        return self._functional.conv1d(
            inputs,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        )


def _run_ngram_embedding(
    ngram_ids: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    torch.ops.vllm.qwen4_exp_amd_ple_ngram_embedding(
        ngram_ids,
        output,
        layer_name,
    )


def _run_fused_ngram_forward(
    ngram,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    successor = getattr(ngram, "_hcu_prefetch_successor", None)
    if successor is not None:
        successor._start_prefetch_impl(input_ids, query_start_loc, ngram_context)

    num_tokens = input_ids.reshape(-1).shape[0]
    if getattr(ngram, "_hcu_prefetch_enabled", False):
        output.copy_(ngram._consume_prefetched_impl(num_tokens))
        return

    compute_ngram_ids = getattr(ngram, "compute_ngram_ids", None)
    if callable(compute_ngram_ids):
        ngram_ids = compute_ngram_ids(input_ids, query_start_loc, ngram_context)
    else:
        num_reqs = query_start_loc.numel() - 1
        from vllm_hcu.models.qwen4_exp.common.ops.ple import ple_ngram_ids

        ngram_ids = ple_ngram_ids(
            input_ids.reshape(-1),
            query_start_loc,
            ngram_context[:num_reqs],
            ngram.layer_multipliers,
            ngram.ngram_heads_vocab_sizes,
            ngram.ngram_heads_offsets,
            ngram.eos_token_id,
            ngram.heads_per_ngram,
        )
    _run_ngram_embedding(ngram_ids, output, layer_name)


def _hcu_qwen4_exp_ple_ngram(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    current_ids_buffer: torch.Tensor,
    current_rows_buffer: torch.Tensor,
    successor_ids_buffer: torch.Tensor,
    successor_rows_buffer: torch.Tensor,
    layer_name: str,
) -> None:
    from vllm.forward_context import get_forward_context

    owner = get_forward_context().no_compile_layers[layer_name]
    ngram = owner.ple_embedding
    if hasattr(ngram, "_hcu_prefetch_ids_buffer"):
        if current_ids_buffer is not ngram._hcu_prefetch_ids_buffer:
            raise RuntimeError(f"PLE current ids workspace mismatch for {layer_name}")
        if current_rows_buffer is not ngram._hcu_prefetch_rows_buffer:
            raise RuntimeError(f"PLE current rows workspace mismatch for {layer_name}")
        successor = ngram._hcu_prefetch_successor
        expected_ids = (
            successor._hcu_prefetch_ids_buffer
            if successor is not None
            else ngram._hcu_prefetch_successor_ids_sentinel
        )
        expected_rows = (
            successor._hcu_prefetch_rows_buffer
            if successor is not None
            else ngram._hcu_prefetch_successor_rows_sentinel
        )
        if successor_ids_buffer is not expected_ids:
            raise RuntimeError(f"PLE successor ids workspace mismatch for {layer_name}")
        if successor_rows_buffer is not expected_rows:
            raise RuntimeError(
                f"PLE successor rows workspace mismatch for {layer_name}"
            )
    _run_fused_ngram_forward(
        ngram,
        input_ids,
        query_start_loc,
        ngram_context,
        output,
        layer_name,
    )


def _ensure_ngram_custom_op_registered() -> None:
    global _NGRAM_OP_REGISTERED
    if _NGRAM_OP_REGISTERED:
        return
    direct_register_custom_op(
        op_name="hcu_qwen4_exp_ple_ngram",
        op_func=_hcu_qwen4_exp_ple_ngram,
        mutates_args=[
            "output",
            "current_rows_buffer",
            "successor_ids_buffer",
            "successor_rows_buffer",
        ],
    )
    _NGRAM_OP_REGISTERED = True


def _run_ple_ngram_custom_op(
    input_ids,
    query_start_loc,
    ngram_context,
    output,
    current_ids_buffer,
    current_rows_buffer,
    successor_ids_buffer,
    successor_rows_buffer,
    layer_name,
) -> None:
    torch.ops.vllm.hcu_qwen4_exp_ple_ngram(
        input_ids,
        query_start_loc,
        ngram_context,
        output,
        current_ids_buffer,
        current_rows_buffer,
        successor_ids_buffer,
        successor_rows_buffer,
        layer_name,
    )


def _load_ple_module(module: ModuleType | None) -> ModuleType:
    if module is None:
        module = importlib.import_module(TARGET_MODULE)
    if module.__name__ not in (TARGET_MODULE, REPLACEMENT_MODULE):
        raise PatchCompatibilityError(
            f"expected module {TARGET_MODULE} or {REPLACEMENT_MODULE}, "
            f"got {module.__name__}"
        )
    return module


def apply_to_module(module: ModuleType) -> bool:
    ple = _load_ple_module(module)
    if not custom_ops_enabled():
        return False
    ple_class = require_class(
        ple, "Qwen4ExpPLELayer", f"{TARGET_MODULE}.Qwen4ExpPLELayer"
    )
    ngram_class = require_class(
        ple,
        "Qwen4ExpNGramEmbedding",
        f"{TARGET_MODULE}.Qwen4ExpNGramEmbedding",
    )
    short_conv = getattr(ple_class, "_short_conv", None)
    fused_short_conv = callable(short_conv) and tuple(
        inspect.signature(short_conv).parameters
    ) == ("self", "inputs", "residual", "outer_residual")

    if getattr(ple, _MARKER, False):
        ngram_is_wrapped = getattr(ngram_class.forward, _NGRAM_WRAPPER, False)
        fallback_is_wrapped = fused_short_conv or (
            isinstance(getattr(ple, "F", None), _HcuFunctionalProxy)
            and getattr(
                getattr(ple_class, "_short_conv_fallback", None),
                _WRAPPER,
                False,
            )
        )
        if not ngram_is_wrapped or not fallback_is_wrapped:
            raise PatchCompatibilityError(
                f"required HCU patch marker for {TARGET_MODULE} is stale"
            )
        return False

    ngram_forward = getattr(ngram_class, "forward", None)
    if not callable(ngram_forward) or tuple(
        inspect.signature(ngram_forward).parameters
    ) != ("self", "input_ids", "query_start_loc", "ngram_context"):
        raise PatchCompatibilityError(
            f"required target {TARGET_MODULE}.Qwen4ExpNGramEmbedding.forward "
            "has incompatible signature"
        )

    functional = fallback = hcu_short_conv_fallback = None
    if not fused_short_conv:
        functional = getattr(ple, "F", None)
        if functional is None or not callable(getattr(functional, "conv1d", None)):
            raise PatchCompatibilityError(
                f"required target {TARGET_MODULE}.F.conv1d is missing"
            )
        fallback = getattr(ple_class, "_short_conv_fallback", None)
        if not callable(fallback) or tuple(inspect.signature(fallback).parameters) != (
            "self",
            "inputs",
        ):
            raise PatchCompatibilityError(
                f"required target {TARGET_MODULE}.Qwen4ExpPLELayer."
                "_short_conv_fallback has incompatible signature"
            )

        @functools.wraps(fallback)
        def hcu_short_conv_fallback(self, inputs):
            inputs_t = inputs.transpose(0, 1).unsqueeze(0)
            output = _depthwise_conv1d(
                inputs_t,
                self.conv1d.weight,
                self.conv1d.bias,
                padding=self.conv_state_len,
                dilation=self.short_conv_dilation,
            )[..., : inputs_t.size(-1)]
            return functional.silu(output).squeeze(0).transpose(0, 1)

    # Registration is process-global and cannot be rolled back. Validate the
    # complete target ABI before exposing the custom op so a drifted vLLM
    # module cannot leave a partially applied patch state behind.
    _ensure_ngram_custom_op_registered()

    @functools.wraps(ngram_forward)
    def hcu_ngram_forward(self, input_ids, query_start_loc, ngram_context):
        output = torch.empty(
            (input_ids.reshape(-1).shape[0], self.embedding_dim),
            dtype=self.ngram_embedding.params_dtype,
            device=input_ids.device,
        )
        if hasattr(self, "_hcu_prefetch_ids_buffer"):
            current_ids_buffer = self._hcu_prefetch_ids_buffer
            current_rows_buffer = self._hcu_prefetch_rows_buffer
            successor = self._hcu_prefetch_successor
            successor_ids_buffer = (
                successor._hcu_prefetch_ids_buffer
                if successor is not None
                else self._hcu_prefetch_successor_ids_sentinel
            )
            successor_rows_buffer = (
                successor._hcu_prefetch_rows_buffer
                if successor is not None
                else self._hcu_prefetch_successor_rows_sentinel
            )
        else:
            # Without prefetch workspaces, satisfy the one stable custom-op
            # schema with zero-sized sentinel tensors.
            current_ids_buffer = input_ids.new_empty((0,), dtype=torch.int64)
            current_rows_buffer = output.new_empty((0,))
            successor_ids_buffer = input_ids.new_empty((0,), dtype=torch.int64)
            successor_rows_buffer = output.new_empty((0,))
        _run_ple_ngram_custom_op(
            input_ids,
            query_start_loc,
            ngram_context,
            output,
            current_ids_buffer,
            current_rows_buffer,
            successor_ids_buffer,
            successor_rows_buffer,
            self.layer_name,
        )
        return output

    if hcu_short_conv_fallback is not None:
        setattr(hcu_short_conv_fallback, _WRAPPER, True)
    setattr(hcu_ngram_forward, _NGRAM_WRAPPER, True)
    setattr(ple, "_vllm_hcu_original_ngram_forward", ngram_forward)
    if not fused_short_conv:
        setattr(ple, "_vllm_hcu_original_functional", functional)
        setattr(ple, "_vllm_hcu_original_short_conv_fallback", fallback)
        setattr(ple, "F", _HcuFunctionalProxy(functional))
        setattr(ple_class, "_short_conv_fallback", hcu_short_conv_fallback)
    setattr(ngram_class, "forward", hcu_ngram_forward)
    setattr(ple, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(_load_ple_module(module))


__all__ = [
    "PATCH_ID",
    "REPLACEMENT_MODULE",
    "TARGET_MODULE",
    "apply",
    "apply_to_module",
]
