# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen-local NN-layout deltas for vLLM v0.28 GDN causal-conv1d."""

from __future__ import annotations

import functools
import inspect
from types import ModuleType

from ._common import already_applied, load_exact_module, require_callable
from ._gdn_common import (
    normalize_nn_conv_weight,
    require_parameter_names,
    shape_dim,
    use_nn_layout,
)

TARGET_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
PATCH_ID = "worker.op_opt.mamba.gdn.causal_conv1d"
TARGETS = (
    f"{TARGET_MODULE}.causal_conv1d_fn",
    f"{TARGET_MODULE}.causal_conv1d_update",
)
_MARKER = "_vllm_hcu_gdn_causal_conv1d_applied"
_WRAPPER = "_vllm_hcu_gdn_causal_conv1d_wrapper"


@functools.lru_cache(maxsize=8)
def _prefill_backend(device_index):
    import torch

    props = torch.cuda.get_device_properties(device_index)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        return None
    try:
        from causal_conv1d import causal_conv1d_fn_hcu
    except ImportError:
        return None
    return causal_conv1d_fn_hcu


def _try_prefill(p):
    """Offer the installed HCU implementation only an unpadded Qwen GDN batch."""
    import torch

    m = p.get("metadata")
    if (
        m is None
        or getattr(m, "num_prefills", 0) < 1
        or getattr(m, "num_spec_decodes", None) != 0
        or getattr(m, "spec_sequence_masks", None) is not None
        or p.get("bias") is not None
        or p.get("activation", "silu") != "silu"
        or p.get("pad_slot_id", -1) != -1
        or p.get("null_block_id", 0) != 0
        or p.get("validate_data", False)
        or p.get("block_size_to_align", 0)
        or any(p.get(k) is not None for k in (
            "block_idx_first_scheduled_token", "block_idx_last_scheduled_token",
            "initial_state_idx", "num_computed_tokens",
        ))
    ):
        return None
    x, w, state = p["x"], p["weight"], p["conv_states"]
    cu, ids, has = (p.get(k) for k in (
        "query_start_loc", "cache_indices", "has_initial_state",
    ))
    if not all(torch.is_tensor(t) for t in (x, w, state, cu, ids, has)):
        return None
    if not x.is_cuda or x.ndim != 2 or x.shape[0] != 8192:
        return None
    n = x.shape[1]
    b = m.num_prefills + m.num_decodes
    if (
        not 4096 <= n <= 30000
        or not 1 <= b <= 32
        or m.num_actual_tokens != n
        or m.num_decode_tokens != m.num_decodes
        or m.num_prefill_tokens + m.num_decode_tokens != n
        or any(t.device != x.device for t in (w, state, cu, ids, has))
        or not (x.dtype == state.dtype == w.dtype == torch.bfloat16)
        or x.stride() not in ((1, 8192), (1, 12288))
        or w.shape != (8192, 4) or not w.is_contiguous()
        or state.ndim != 3 or state.shape[1:] != (8192, 3)
        or state.stride()[1:] != (1, 8192) or state.stride(0) < 24576
        or cu.shape != (b + 1,) or cu.dtype != torch.int32 or not cu.is_contiguous()
        or ids.shape != (b,) or ids.dtype != torch.int32
        or has.shape != (b,) or has.dtype != torch.bool or not has.is_contiguous()
        or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    backend = _prefill_backend(x.device.index)
    if backend is None:
        return None
    # The installed wrapper uses max(seq_lens_cpu) for grid sizing only.
    # A safe upper bound avoids reading query_start_loc back from the device.
    bound = n - m.num_decodes
    # Setting pad_slot_id=0 would also skip the first valid sequence.
    # Translate vLLM null pages to the native sentinel without changing ids.
    return backend(
        x, w, None, initial_states=state, activation="silu",
        query_start_loc=cu, cache_indices=ids.masked_fill(ids == 0, -1).contiguous(),
        has_initial_state=has, seq_lens_cpu=[bound], pad_slot_id=-1,
    )


def apply_to_module(module: ModuleType) -> bool:
    qwen = load_exact_module(TARGET_MODULE, module)
    wrapped = (
        (qwen, "causal_conv1d_fn", TARGETS[0], _WRAPPER),
        (qwen, "causal_conv1d_update", TARGETS[1], _WRAPPER),
    )
    if already_applied(qwen, _MARKER, wrapped):
        return False

    causal = require_callable(qwen, "causal_conv1d_fn", TARGETS[0])
    causal_signature = inspect.signature(causal)
    require_parameter_names(
        causal,
        TARGETS[0],
        (
            "x",
            "weight",
            "bias",
            "conv_states",
            "query_start_loc",
            "cache_indices",
            "has_initial_state",
            "activation",
            "pad_slot_id",
            "null_block_id",
            "block_idx_first_scheduled_token",
            "block_idx_last_scheduled_token",
            "initial_state_idx",
            "num_computed_tokens",
            "block_size_to_align",
            "metadata",
            "validate_data",
        ),
    )
    causal_update = require_callable(
        qwen, "causal_conv1d_update", TARGETS[1]
    )
    causal_update_signature = inspect.signature(causal_update)
    require_parameter_names(
        causal_update,
        TARGETS[1],
        (
            "x",
            "conv_state",
            "weight",
            "bias",
            "activation",
            "conv_state_indices",
            "num_accepted_tokens",
            "query_start_loc",
            "max_query_len",
            "null_block_id",
            "block_idx_last_scheduled_token",
            "initial_state_idx",
            "validate_data",
            "out",
        ),
    )

    from vllm_hcu.platforms import envs as henvs

    opt_in = (
        getattr(henvs, "VLLM_HCU_GDN_PREFILL_CONV", False)
        and henvs.VLLM_HCU_USE_CUSTOM_OPS
        and henvs.VLLM_HCU_USE_CUSTOM_CAUSAL_CONV1D
    )
    if opt_in:
        from vllm.logger import init_logger
        logger = init_logger(__name__)

    @functools.wraps(causal)
    def hcu_causal_conv(*args, **kwargs):
        nn = use_nn_layout()
        if not nn and not opt_in:
            return causal(*args, **kwargs)
        bound = causal_signature.bind(*args, **kwargs)
        if nn:
            conv_states = bound.arguments.get("conv_states")
            expected_dim = shape_dim(conv_states, -2) or shape_dim(bound.arguments["x"], 0)
            bound.arguments["weight"] = normalize_nn_conv_weight(
                bound.arguments["weight"], expected_dim, TARGETS[0]
            )
        if opt_in:
            out = _try_prefill(bound.arguments)
            if out is not None:
                logger.info_once("Selected gfx936 HCU GDN prefill convolution")
                return out
        return causal(*bound.args, **bound.kwargs)

    @functools.wraps(causal_update)
    def hcu_causal_update(*args, **kwargs):
        if not use_nn_layout():
            return causal_update(*args, **kwargs)
        bound = causal_update_signature.bind(*args, **kwargs)
        x = bound.arguments["x"]
        conv_state = bound.arguments["conv_state"]
        expected_dim = shape_dim(conv_state, -2) or shape_dim(x, 1)
        bound.arguments["weight"] = normalize_nn_conv_weight(
            bound.arguments["weight"], expected_dim, TARGETS[1]
        )
        return causal_update(*bound.args, **bound.kwargs)

    for function in (hcu_causal_conv, hcu_causal_update):
        setattr(function, _WRAPPER, True)
    setattr(qwen, "_vllm_hcu_original_causal_conv1d_fn", causal)
    setattr(qwen, "_vllm_hcu_original_causal_conv1d_update", causal_update)
    setattr(qwen, "causal_conv1d_fn", hcu_causal_conv)
    setattr(qwen, "causal_conv1d_update", hcu_causal_update)
    setattr(qwen, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
