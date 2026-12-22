# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU AITER GDN prefill/decode backend support for vLLM 0.33.

Adds ``--gdn-prefill-backend hcu-aiter`` to vLLM's CLI / ``EngineArgs`` and
routes GDN prefill (``chunk_gated_delta_rule_fwd_h``, ``chunk_fwd_o``) and
decode (``fused_sigmoid_gating_delta_rule_update``,
``fused_recurrent_gated_delta_rule_packed_decode``) to ``aiter.ops.fla`` HIP
kernels when requested.

Selection rules:
- Prefill: defaults to ``"hcu-aiter"`` (falling back to stock Triton if the
  kernel is unavailable or inputs are unsupported). Passing
  ``--gdn-prefill-backend hcu-aiter`` (propagated via
  ``additional_config["hcu_gdn_prefill_backend"]`` while vLLM Core sees
  ``"triton"``) or ``--gdn-prefill-backend triton`` explicitly selects the
  backend; env ``VLLM_HCU_GDN_PREFILL_BACKEND`` / ``VLLM_HCU_GDN_BACKEND``
  applies when no explicit CLI backend is set.
- Decode: defaults to ``"hcu-aiter"``; env ``VLLM_HCU_GDN_DECODE_BACKEND=triton``
  switches back to stock Triton.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import os
from collections.abc import Callable
from types import ModuleType

import torch

logger = logging.getLogger(__name__)

HCU_AITER = "hcu-aiter"
HCU_CK = "hcu-ck"
TRITON = "triton"
ADDITIONAL_CONFIG_KEY = "hcu_gdn_prefill_backend"

_AITER_MODULE = "aiter.ops.fla"
_ARG_UTILS_MODULE = "vllm.engine.arg_utils"
_FLA_CHUNK_MODULE = "vllm.third_party.flash_linear_attention.ops.chunk"
_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"

_CLI_MARKER = "_hcu_gdn_aiter_cli_applied"
_FLA_MARKER = "_hcu_gdn_aiter_fla_applied"
_GDN_MARKER = "_hcu_gdn_aiter_gdn_applied"

_PREFILL_ENV_VARS = (
    "VLLM_HCU_GDN_PREFILL_BACKEND",
    "VLLM_HCU_GDN_BACKEND",
)
_DECODE_ENV_VAR = "VLLM_HCU_GDN_DECODE_BACKEND"

_AITER_SIGMOID_HEAD_DIMS = (32, 64, 128, 256, 512)

_prefill_backend_override: str | None = None
_warned_keys: set[str] = set()


def _warn_once(key: str, msg: str, *args: object) -> None:
    if key not in _warned_keys:
        _warned_keys.add(key)
        logger.warning(msg, *args)


def _normalize_backend(raw: str | None) -> str | None:
    if raw is None:
        return None
    normalized = str(raw).strip().lower()
    if not normalized:
        return None
    if normalized in ("aiter", HCU_AITER):
        return HCU_AITER
    if normalized in ("ck", HCU_CK, "hcu_ck"):
        return HCU_CK
    return normalized


def record_prefill_backend(vllm_config: object) -> str | None:
    """Record the requested HCU GDN prefill backend from ``vllm_config``."""
    global _prefill_backend_override
    additional = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional, dict):
        _prefill_backend_override = None
        return None

    hcu_req = _normalize_backend(additional.get(ADDITIONAL_CONFIG_KEY))
    if hcu_req is not None:
        _prefill_backend_override = hcu_req
        return _prefill_backend_override

    upstream_req = _normalize_backend(additional.get("gdn_prefill_backend"))
    if upstream_req == HCU_AITER:
        _prefill_backend_override = HCU_AITER
    elif upstream_req not in (None, "auto"):
        _prefill_backend_override = upstream_req
    else:
        _prefill_backend_override = None
    return _prefill_backend_override


def requested_prefill_backend() -> str:
    """Return the active GDN prefill backend request (defaults to ``'hcu-aiter'``)."""
    if _prefill_backend_override is not None:
        return _prefill_backend_override
    for env_name in _PREFILL_ENV_VARS:
        value = _normalize_backend(os.environ.get(env_name))
        if value is not None:
            return value
    return HCU_AITER


def aiter_prefill_selected() -> bool:
    """Return whether AITER HIP prefill kernels back the GDN frontend."""
    return requested_prefill_backend() in (HCU_AITER, HCU_CK)


def requested_decode_backend() -> str:
    """Return the active GDN decode backend request (defaults to ``'hcu-aiter'``)."""
    value = _normalize_backend(os.environ.get(_DECODE_ENV_VAR))
    if value is not None:
        return value
    return HCU_AITER


def reset_state() -> None:
    """Reset process-local state (for unit tests)."""
    global _prefill_backend_override
    _prefill_backend_override = None
    _warned_keys.clear()
    cache_clear = getattr(_resolve_aiter_kernel, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


@functools.lru_cache(maxsize=16)
def _resolve_aiter_kernel(attr_name: str) -> Callable | None:
    try:
        module = importlib.import_module(_AITER_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name is None or not _AITER_MODULE.startswith(exc.name):
            raise
        return None
    candidate = getattr(module, attr_name, None)
    if candidate is None or not callable(candidate):
        return None
    return candidate


def _aiter_state_indices(ssm_state_indices: torch.Tensor | None) -> torch.Tensor | None:
    """Map vLLM NULL_BLOCK_ID (0) padding to aiter's negative null index (-1)."""
    if ssm_state_indices is None:
        return None
    return torch.where(
        ssm_state_indices > 0,
        ssm_state_indices,
        torch.full_like(ssm_state_indices, -1),
    )


def _output_buffer(v: torch.Tensor, core_attn_out: torch.Tensor | None) -> torch.Tensor:
    if core_attn_out is None:
        return torch.empty_like(v)
    if core_attn_out.numel() < v.numel():
        raise ValueError("core_attn_out is too small for HCU FLA chunk_o")
    return core_attn_out[: v.numel()].view(*v.shape)


def _aiter_fwd_h_unsupported(k, u, g, gk, initial_state, chunk_size) -> str | None:
    if not k.is_cuda:
        return "non-CUDA/HIP tensors"
    if k.shape[-1] != 128 or u.shape[-1] != 128:
        return "head dims other than K=V=128"
    if chunk_size != 64:
        return "chunk_size other than 64"
    if k.dtype not in (torch.float16, torch.bfloat16):
        return f"{k.dtype} activations"
    if any(x is not None and x.dtype != torch.float32 for x in (g, gk)):
        return "non-fp32 gates"
    if initial_state is not None and initial_state.dtype != torch.float32:
        return f"{initial_state.dtype} initial_state"
    return None


def _aiter_fwd_o_unsupported(q, v, h, g, chunk_size) -> str | None:
    if not q.is_cuda:
        return "non-CUDA/HIP tensors"
    if q.shape[-1] != 128 or v.shape[-1] != 128:
        return "head dims other than K=V=128"
    if chunk_size != 64:
        return "chunk_size other than 64"
    if q.dtype not in (torch.float16, torch.bfloat16) or h.dtype != q.dtype:
        return f"{q.dtype} activations with {h.dtype} state"
    if g is not None and g.dtype != torch.float32:
        return "non-fp32 gates"
    return None


def _aiter_sigmoid_unsupported(arguments: dict[str, object]) -> str | None:
    q = arguments["q"]
    state = arguments["initial_state"]
    indices = arguments["ssm_state_indices"]
    cu_seqlens = arguments["cu_seqlens"]
    if not q.is_cuda:
        return "non-CUDA/HIP tensors"
    if state is None or state.dtype != torch.float32 or state.stride(-1) != 1:
        return "a missing or non-fp32 recurrent state"
    if indices is not None and indices.dtype != torch.int32:
        return f"{indices.dtype} state indices"
    if cu_seqlens is not None and cu_seqlens.dtype != torch.int32:
        return f"{cu_seqlens.dtype} cu_seqlens"
    if arguments["num_accepted_tokens"] is not None and (
        indices is None or indices.dim() != 2
    ):
        return "spec decode without 2D state indices"
    if q.shape[-1] not in _AITER_SIGMOID_HEAD_DIMS:
        return f"head_k_dim={q.shape[-1]}"
    activations = ("k", "v", "a", "b", "dt_bias")
    if (
        q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or any(arguments[name].dtype != q.dtype for name in activations)
        or arguments["A_log"].dtype != torch.float32
    ):
        return "mixed activation dtypes or non-fp32 A_log"
    return None


def _aiter_packed_decode_unsupported(arguments: dict[str, object]) -> str | None:
    state = arguments["initial_state"]
    indices = arguments["ssm_state_indices"]
    out = arguments["out"]
    if not state.is_cuda:
        return "non-CUDA/HIP tensors"
    if indices.dim() != 1 or indices.dtype not in (torch.int32, torch.int64):
        return "non-1D or non-integer state indices"
    if state.stride(-1) != 1 or state.stride(-2) != state.shape[-1]:
        return "a non-contiguous recurrent state"
    if not out.is_contiguous():
        return "a non-contiguous output buffer"
    return None


def patch_engine_args(module: ModuleType | None = None) -> bool:
    """Allow ``--gdn-prefill-backend hcu-aiter`` on vLLM 0.33 ``EngineArgs``."""
    if module is None:
        module = importlib.import_module(_ARG_UTILS_MODULE)
    engine_args = module.EngineArgs
    if vars(engine_args).get(_CLI_MARKER, False):
        return False

    original_add_cli_args = engine_args.add_cli_args
    original_create_engine_config = engine_args.create_engine_config

    @functools.wraps(original_add_cli_args)
    def hcu_add_cli_args(parser):
        result = original_add_cli_args(parser)
        for action in getattr(result, "_actions", ()):
            if getattr(action, "dest", None) == "gdn_prefill_backend":
                choices = getattr(action, "choices", None)
                if choices is not None:
                    for extra in (HCU_AITER, HCU_CK):
                        if extra not in choices:
                            choices = list(choices) + [extra]
                    action.choices = choices
                break
        return result

    @functools.wraps(original_create_engine_config)
    def hcu_create_engine_config(self, *args, **kwargs):
        requested = _normalize_backend(getattr(self, "gdn_prefill_backend", None))
        extra = getattr(self, "additional_config", None)
        extra_req = (
            _normalize_backend(extra.get("gdn_prefill_backend"))
            if isinstance(extra, dict)
            else None
        )
        selected = next(
            (value for value in (requested, extra_req) if value in (HCU_AITER, HCU_CK)),
            None,
        )
        if selected is not None:
            self.gdn_prefill_backend = TRITON
            updated = dict(extra) if isinstance(extra, dict) else {}
            updated[ADDITIONAL_CONFIG_KEY] = selected
            updated["gdn_prefill_backend"] = TRITON
            self.additional_config = updated
        return original_create_engine_config(self, *args, **kwargs)

    setattr(engine_args, "add_cli_args", staticmethod(hcu_add_cli_args))
    setattr(engine_args, "create_engine_config", hcu_create_engine_config)
    setattr(engine_args, _CLI_MARKER, True)
    return True


def patch_fla_prefill(module: ModuleType | None = None) -> bool:
    """Route vLLM FLA prefill kernels to ``aiter.ops.fla`` when ``hcu-aiter`` is active."""
    if module is None:
        module = importlib.import_module(_FLA_CHUNK_MODULE)
    if getattr(module, _FLA_MARKER, False):
        return False

    original_fwd_h = module.chunk_gated_delta_rule_fwd_h
    original_fwd_o = module.chunk_fwd_o
    default_chunk_size = getattr(module, "FLA_CHUNK_SIZE", 64)

    @functools.wraps(original_fwd_h)
    def hcu_chunk_delta_h(
        k,
        w,
        u,
        g=None,
        gk=None,
        initial_state=None,
        output_final_state=False,
        chunk_size=default_chunk_size,
        save_new_value=True,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_offsets=None,
        use_exp2=False,
    ):
        if aiter_prefill_selected():
            kernel = _resolve_aiter_kernel(
                "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64"
            )
            if kernel is None:
                _warn_once(
                    "missing:fwd_h",
                    "GDN prefill hcu-aiter requested, but %s."
                    "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 is unavailable; "
                    "falling back to Triton.",
                    _AITER_MODULE,
                )
            else:
                reason = _aiter_fwd_h_unsupported(
                    k, u, g, gk, initial_state, chunk_size
                )
                if reason is None:
                    aiter_chunk_offsets = chunk_offsets
                    if (
                        aiter_chunk_offsets is not None
                        and aiter_chunk_offsets.dtype != torch.int64
                    ):
                        aiter_chunk_offsets = aiter_chunk_offsets.to(torch.int64)
                    return kernel(
                        k=k,
                        w=w,
                        u=u,
                        g=g,
                        gk=gk,
                        initial_state=initial_state,
                        initial_state_indices=None,
                        output_final_state=output_final_state,
                        chunk_size=chunk_size,
                        save_new_value=save_new_value,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        chunk_offsets=aiter_chunk_offsets,
                        use_exp2=use_exp2,
                        transpose_state_layout=True,
                    )
                _warn_once(
                    f"fallback:fwd_h:{reason}",
                    "GDN prefill chunk_gated_delta_rule_fwd_h: hcu-aiter does not "
                    "support %s; falling back to Triton.",
                    reason,
                )
        return original_fwd_h(
            k,
            w,
            u,
            g,
            gk,
            initial_state,
            output_final_state,
            chunk_size,
            save_new_value,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            use_exp2,
        )

    @functools.wraps(original_fwd_o)
    def hcu_chunk_fwd_o(
        q,
        k,
        v,
        h,
        g=None,
        scale=None,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=default_chunk_size,
        core_attn_out=None,
    ):
        if aiter_prefill_selected():
            kernel = _resolve_aiter_kernel("chunk_fwd_o_vllm_hip_blockdim64")
            if kernel is None:
                _warn_once(
                    "missing:fwd_o",
                    "GDN prefill hcu-aiter requested, but %s."
                    "chunk_fwd_o_vllm_hip_blockdim64 is unavailable; "
                    "falling back to Triton.",
                    _AITER_MODULE,
                )
            else:
                reason = _aiter_fwd_o_unsupported(q, v, h, g, chunk_size)
                if reason is None:
                    output = kernel(
                        q=q,
                        k=k,
                        v=v,
                        h=h,
                        g=g,
                        g_gamma=None,
                        scale=scale,
                        cu_seqlens=cu_seqlens,
                        chunk_size=chunk_size,
                        chunk_indices=chunk_indices,
                        use_exp2=False,
                        transpose_state_layout=True,
                        kernel_cfg=None,
                    )
                    if core_attn_out is None:
                        return output
                    out = _output_buffer(v, core_attn_out)
                    out.copy_(output)
                    return out
                _warn_once(
                    f"fallback:fwd_o:{reason}",
                    "GDN prefill chunk_fwd_o: hcu-aiter does not support %s; "
                    "falling back to Triton.",
                    reason,
                )
        return original_fwd_o(
            q,
            k,
            v,
            h,
            g,
            scale,
            cu_seqlens,
            chunk_indices,
            chunk_size,
            core_attn_out,
        )

    module._hcu_original_chunk_gated_delta_rule_fwd_h = original_fwd_h
    module._hcu_original_chunk_fwd_o = original_fwd_o
    module.chunk_gated_delta_rule_fwd_h = hcu_chunk_delta_h
    module.chunk_fwd_o = hcu_chunk_fwd_o
    setattr(module, _FLA_MARKER, True)
    return True


def patch_gdn_module(module: ModuleType | None = None) -> bool:
    """Record HCU GDN prefill choice and route GDN decode ops to ``aiter.ops.fla``."""
    if module is None:
        module = importlib.import_module(_GDN_MODULE)
    if getattr(module, _GDN_MARKER, False):
        return False

    original_resolve = getattr(module, "_resolve_gdn_prefill_backend", None)
    original_log = getattr(module, "_log_gdn_backend_decision", None)
    original_sigmoid = module.fused_sigmoid_gating_delta_rule_update
    original_packed = module.fused_recurrent_gated_delta_rule_packed_decode

    sigmoid_sig = inspect.signature(original_sigmoid)
    packed_sig = inspect.signature(original_packed)

    if callable(original_resolve):

        @functools.wraps(original_resolve)
        def hcu_resolve_gdn_prefill_backend(vllm_config):
            recorded = record_prefill_backend(vllm_config)
            additional = getattr(vllm_config, "additional_config", None)
            if (
                recorded in (HCU_AITER, HCU_CK)
                and isinstance(additional, dict)
                and _normalize_backend(additional.get("gdn_prefill_backend"))
                in (HCU_AITER, HCU_CK)
            ):
                return recorded, TRITON
            return original_resolve(vllm_config)

        module._hcu_original_resolve_gdn_prefill_backend = original_resolve
        module._resolve_gdn_prefill_backend = hcu_resolve_gdn_prefill_backend

    if callable(original_log):

        @functools.wraps(original_log)
        def hcu_log_gdn_backend_decision(
            vllm_config, requested_backend_name, active_backend
        ):
            if active_backend == TRITON and aiter_prefill_selected():
                module.logger.info_once(
                    "Using Triton/FLA GDN prefill frontend with HCU %s HIP "
                    "kernels (%s).",
                    "CK" if requested_prefill_backend() == HCU_CK else "AITER",
                    requested_prefill_backend(),
                )
                return
            return original_log(vllm_config, requested_backend_name, active_backend)

        module._hcu_original_log_gdn_backend_decision = original_log
        module._log_gdn_backend_decision = hcu_log_gdn_backend_decision

    @functools.wraps(original_sigmoid)
    def hcu_sigmoid_update(*args, **kwargs):
        bound = sigmoid_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if requested_decode_backend() == HCU_AITER:
            kernel = _resolve_aiter_kernel(
                "vllm_fused_sigmoid_gating_delta_rule_update"
            )
            if kernel is None:
                _warn_once(
                    "missing:sigmoid",
                    "GDN decode hcu-aiter requested, but %s."
                    "vllm_fused_sigmoid_gating_delta_rule_update is unavailable; "
                    "falling back to Triton.",
                    _AITER_MODULE,
                )
            else:
                reason = _aiter_sigmoid_unsupported(bound.arguments)
                if reason is None:
                    bound.arguments["ssm_state_indices"] = _aiter_state_indices(
                        bound.arguments["ssm_state_indices"]
                    )
                    return kernel(*bound.args, **bound.kwargs)
                _warn_once(
                    f"fallback:sigmoid:{reason}",
                    "GDN decode fused_sigmoid_gating_delta_rule_update: hcu-aiter "
                    "does not support %s; falling back to Triton.",
                    reason,
                )
        return original_sigmoid(*bound.args, **bound.kwargs)

    @functools.wraps(original_packed)
    def hcu_packed_decode(*args, **kwargs):
        bound = packed_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if requested_decode_backend() == HCU_AITER:
            kernel = _resolve_aiter_kernel(
                "aiter_fused_recurrent_gated_delta_rule_packed_decode"
            )
            if kernel is None:
                _warn_once(
                    "missing:packed",
                    "GDN decode hcu-aiter requested, but %s."
                    "aiter_fused_recurrent_gated_delta_rule_packed_decode is "
                    "unavailable; falling back to Triton.",
                    _AITER_MODULE,
                )
            else:
                reason = _aiter_packed_decode_unsupported(bound.arguments)
                if reason is None:
                    bound.arguments["ssm_state_indices"] = _aiter_state_indices(
                        bound.arguments["ssm_state_indices"]
                    )
                    return kernel(*bound.args, **bound.kwargs)
                _warn_once(
                    f"fallback:packed:{reason}",
                    "GDN decode fused_recurrent_gated_delta_rule_packed_decode: "
                    "hcu-aiter does not support %s; falling back to Triton.",
                    reason,
                )
        return original_packed(*bound.args, **bound.kwargs)

    module._hcu_original_fused_sigmoid_gating_delta_rule_update = original_sigmoid
    module._hcu_original_fused_recurrent_gated_delta_rule_packed_decode = (
        original_packed
    )
    module.fused_sigmoid_gating_delta_rule_update = hcu_sigmoid_update
    module.fused_recurrent_gated_delta_rule_packed_decode = hcu_packed_decode
    setattr(module, _GDN_MARKER, True)
    return True


def install() -> None:
    """Install all HCU AITER GDN patches idempotently."""
    patch_engine_args()
    patch_fla_prefill()
    patch_gdn_module()


__all__ = [
    "ADDITIONAL_CONFIG_KEY",
    "HCU_AITER",
    "HCU_CK",
    "TRITON",
    "aiter_prefill_selected",
    "install",
    "patch_engine_args",
    "patch_fla_prefill",
    "patch_gdn_module",
    "record_prefill_backend",
    "requested_decode_backend",
    "requested_prefill_backend",
    "reset_state",
]
