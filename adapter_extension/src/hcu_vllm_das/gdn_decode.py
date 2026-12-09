# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU GDN decode backend routing (hcu-aiter -> hcu-boltops -> triton).

Rebinds the two decode entry points imported by
``vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn``:
- ``fused_sigmoid_gating_delta_rule_update`` (speculative MTP & non-spec decode)
- ``fused_recurrent_gated_delta_rule_packed_decode`` (packed non-spec decode)

Preserves Core's ``NULL_BLOCK_ID=0`` padding contract on both vendor paths:
- ``hcu-aiter`` remaps ``<= 0`` state indices out-of-place on device to ``-1``
  (zero host sync, CUDA/HIP Graph capture safe).
- ``hcu-boltops`` receives explicit ``null_state_index=0``.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import importlib
import inspect
import os
import threading
from types import ModuleType

import torch

from .environment import gdn_core_fused_mtp_allowed, gdn_decode_backend, gdn_master_enabled
from .gdn_backend import (
    AITER,
    BOLTOPS,
    GdnAbiError,
    TRITON,
    aiter_input_fallback,
    make_aiter_gdn_resolver,
    make_boltops_gdn_resolver,
    make_provider_selector,
    preflight_vendor_abis,
    requested_backend,
    require_exact_signature,
    resolve_stage_compile_identity,
)

_TARGET_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_CUSTOM_OP_MODULE = "vllm.model_executor.custom_op"
_ATTENTION_CLASS = "QwenGatedDeltaNetAttention"
_CANONICAL_LEAVES = (
    (
        "fused_sigmoid_gating_delta_rule_update",
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating",
    ),
    (
        "fused_recurrent_gated_delta_rule_packed_decode",
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent",
    ),
)
_DECODE_OPS = tuple(name for name, _ in _CANONICAL_LEAVES)
_AITER_SIGMOID_HEAD_DIMS = frozenset({32, 64, 128, 256, 512})

_lock = threading.RLock()
_installing = False
_failure: str | None = None
_installed: tuple[ModuleType, dict[str, Callable], dict[str, Callable], object] | None = None
_plan_state: tuple[dict[str, dict[str, Callable]], dict[str, str]] | None = None


def _after_fork_child() -> None:
    global _lock, _failure
    _lock = threading.RLock()
    if _installing and _failure is None:
        _failure = (
            "fork inherited unfinished HCU GDN decode activation; "
            "use a fresh spawned process"
        )


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _aiter_state_indices(ssm_state_indices: torch.Tensor | None):
    """Map vLLM NULL_BLOCK_ID (0) padding to aiter's negative null index.

    vLLM and BoltOPs (``null_state_index=0``) skip state index ``<= 0``;
    aiter HIP decode kernels only skip ``< 0`` and would otherwise read/write
    reserved slot 0 for CUDA-graph padding rows.
    """
    if ssm_state_indices is None:
        return None
    return torch.where(
        ssm_state_indices > 0,
        ssm_state_indices,
        torch.full_like(ssm_state_indices, -1),
    )


def _aiter_sigmoid_unsupported(arguments: dict[str, object]) -> str | None:
    """Return why aiter's HIP sigmoid update rejects these inputs, or None."""
    q = arguments["q"]
    state = arguments["initial_state"]
    indices = arguments["ssm_state_indices"]
    cu_seqlens = arguments["cu_seqlens"]
    if not isinstance(q, torch.Tensor) or not q.is_cuda:
        return "non-CUDA query"
    if (
        not isinstance(state, torch.Tensor)
        or not state.is_cuda
        or state.dtype != torch.float32
        or state.stride(-1) != 1
    ):
        return "a missing or non-fp32 recurrent state"
    if indices is not None and (not indices.is_cuda or indices.dtype != torch.int32):
        return f"{getattr(indices, 'dtype', None)} state indices"
    if cu_seqlens is not None and (
        not cu_seqlens.is_cuda or cu_seqlens.dtype != torch.int32
    ):
        return f"{getattr(cu_seqlens, 'dtype', None)} cu_seqlens"
    if arguments["num_accepted_tokens"] is not None and (
        indices is None or indices.dim() != 2
    ):
        return "spec decode without 2D state indices"
    if q.shape[-1] not in _AITER_SIGMOID_HEAD_DIMS:
        return f"head_k_dim={q.shape[-1]}"
    activations = ("k", "v", "a", "b", "dt_bias")
    if (
        q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or any(
            not getattr(arguments[name], "is_cuda", False)
            or arguments[name].dtype != q.dtype
            for name in activations
        )
        or not getattr(arguments["A_log"], "is_cuda", False)
        or arguments["A_log"].dtype != torch.float32
    ):
        return "mixed activation dtypes or non-fp32 A_log"
    return None


def _aiter_recurrent_unsupported(arguments: dict[str, object]) -> str | None:
    """Return why aiter's HIP packed decode rejects these inputs, or None."""
    state = arguments["initial_state"]
    indices = arguments["ssm_state_indices"]
    out = arguments["out"]
    mixed_qkv = arguments["mixed_qkv"]
    if not getattr(mixed_qkv, "is_cuda", False) or not getattr(state, "is_cuda", False):
        return "non-CUDA tensors"
    if (
        not getattr(indices, "is_cuda", False)
        or indices.dim() != 1
        or indices.dtype not in (torch.int32, torch.int64)
    ):
        return "non-1D or non-integer state indices"
    if state.stride(-1) != 1 or state.stride(-2) != state.shape[-1]:
        return "a non-contiguous recurrent state"
    if not getattr(out, "is_cuda", False) or not out.is_contiguous():
        return "a non-contiguous output buffer"
    return None


def _validate_core_targets(
    qwen: ModuleType,
    importer: Callable[[str], object],
) -> dict[str, Callable]:
    originals: dict[str, Callable] = {}
    for name, leaf_module_name in _CANONICAL_LEAVES:
        current = getattr(qwen, name, None)
        if not callable(current):
            raise GdnAbiError(f"{_TARGET_MODULE}.{name} is unavailable")
        leaf_module = importer(leaf_module_name)
        canonical = getattr(leaf_module, name, None)
        if current is not canonical:
            raise GdnAbiError(
                f"{_TARGET_MODULE}.{name} already has a foreign owner; "
                "refusing to wrap non-canonical Core leaf"
            )
        originals[name] = current

    require_exact_signature(
        originals["fused_sigmoid_gating_delta_rule_update"],
        f"{_TARGET_MODULE}.fused_sigmoid_gating_delta_rule_update",
        positional=(
            "A_log", "a", "b", "dt_bias", "q", "k", "v", "beta", "threshold",
            "scale", "initial_state", "inplace_final_state", "cu_seqlens",
            "ssm_state_indices", "num_accepted_tokens",
            "use_qk_l2norm_in_kernel", "is_kda",
        ),
        defaults={
            "beta": 1.0,
            "threshold": 20.0,
            "scale": None,
            "initial_state": None,
            "inplace_final_state": True,
            "cu_seqlens": None,
            "ssm_state_indices": None,
            "num_accepted_tokens": None,
            "use_qk_l2norm_in_kernel": False,
            "is_kda": False,
        },
    )
    require_exact_signature(
        originals["fused_recurrent_gated_delta_rule_packed_decode"],
        f"{_TARGET_MODULE}.fused_recurrent_gated_delta_rule_packed_decode",
        positional=(
            "mixed_qkv", "a", "b", "A_log", "dt_bias", "scale",
            "initial_state", "out", "ssm_state_indices",
            "use_qk_l2norm_in_kernel",
        ),
        defaults={"use_qk_l2norm_in_kernel": False},
    )
    return originals


def _build_wrappers(
    originals: dict[str, Callable],
    *,
    aiter_importer: Callable[[str], object],
    boltops_importer: Callable[[str], object],
) -> dict[str, Callable]:
    sigmoid_op = "fused_sigmoid_gating_delta_rule_update"
    recurrent_op = "fused_recurrent_gated_delta_rule_packed_decode"
    official_sigmoid = originals[sigmoid_op]
    official_recurrent = originals[recurrent_op]
    sigmoid_sig = inspect.signature(official_sigmoid)
    recurrent_sig = inspect.signature(official_recurrent)

    resolve_boltops_sigmoid = make_boltops_gdn_resolver(
        sigmoid_op, importer=boltops_importer
    )
    resolve_boltops_recurrent = make_boltops_gdn_resolver(
        recurrent_op, importer=boltops_importer
    )
    select_sigmoid = make_provider_selector(
        "decode",
        sigmoid_op,
        {
            BOLTOPS: resolve_boltops_sigmoid,
            AITER: make_aiter_gdn_resolver(sigmoid_op, importer=aiter_importer),
        },
    )
    select_recurrent = make_provider_selector(
        "decode",
        recurrent_op,
        {
            BOLTOPS: resolve_boltops_recurrent,
            AITER: make_aiter_gdn_resolver(recurrent_op, importer=aiter_importer),
        },
    )

    @functools.wraps(official_sigmoid)
    def hcu_sigmoid_update(*args, **kwargs):
        bound = sigmoid_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        provider, kernel = select_sigmoid()
        if provider == AITER:
            reason = _aiter_sigmoid_unsupported(bound.arguments)
            if reason is not None:
                provider, kernel = aiter_input_fallback(
                    "decode", sigmoid_op, reason, resolve_boltops_sigmoid
                )
        q = bound.arguments["q"]
        if provider == BOLTOPS and getattr(q, "is_cuda", False):
            return kernel(*bound.args, **bound.kwargs, null_state_index=0)
        if provider == AITER:
            bound.arguments["ssm_state_indices"] = _aiter_state_indices(
                bound.arguments["ssm_state_indices"]
            )
            return kernel(*bound.args, **bound.kwargs)
        return official_sigmoid(*bound.args, **bound.kwargs)

    @functools.wraps(official_recurrent)
    def hcu_recurrent_update(*args, **kwargs):
        bound = recurrent_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        provider, kernel = select_recurrent()
        if provider == AITER:
            reason = _aiter_recurrent_unsupported(bound.arguments)
            if reason is not None:
                provider, kernel = aiter_input_fallback(
                    "decode", recurrent_op, reason, resolve_boltops_recurrent
                )
        mixed_qkv = bound.arguments["mixed_qkv"]
        if provider == BOLTOPS and getattr(mixed_qkv, "is_cuda", False):
            return kernel(*bound.args, **bound.kwargs, null_state_index=0)
        if provider == AITER:
            bound.arguments["ssm_state_indices"] = _aiter_state_indices(
                bound.arguments["ssm_state_indices"]
            )
            return kernel(*bound.args, **bound.kwargs)
        return official_recurrent(*bound.args, **bound.kwargs)

    resolvers_by_op = _default_resolvers_by_op(
        aiter_importer=aiter_importer, boltops_importer=boltops_importer
    )
    selectors = (select_sigmoid, select_recurrent)
    return (
        {
            sigmoid_op: hcu_sigmoid_update,
            recurrent_op: hcu_recurrent_update,
        },
        resolvers_by_op,
        selectors,
    )


def _default_resolvers_by_op(
    *,
    aiter_importer: Callable[[str], object] = importlib.import_module,
    boltops_importer: Callable[[str], object] = importlib.import_module,
) -> dict[str, dict[str, Callable]]:
    return {
        "fused_sigmoid_gating_delta_rule_update": {
            AITER: make_aiter_gdn_resolver(
                "fused_sigmoid_gating_delta_rule_update", importer=aiter_importer
            ),
            BOLTOPS: make_boltops_gdn_resolver(
                "fused_sigmoid_gating_delta_rule_update", importer=boltops_importer
            ),
        },
        "fused_recurrent_gated_delta_rule_packed_decode": {
            AITER: make_aiter_gdn_resolver(
                "fused_recurrent_gated_delta_rule_packed_decode",
                importer=aiter_importer,
            ),
            BOLTOPS: make_boltops_gdn_resolver(
                "fused_recurrent_gated_delta_rule_packed_decode",
                importer=boltops_importer,
            ),
        },
    }


def _prepare_decode_attention_oot(qwen, importer):
    """Keep Core's independent fused MTP path behind the selected HCU backend."""
    target = getattr(qwen, _ATTENTION_CLASS, None)
    if not isinstance(target, type) or not callable(getattr(target, "register_oot", None)):
        raise GdnAbiError(f"{_TARGET_MODULE}.{_ATTENTION_CLASS}.register_oot is unavailable")
    require_exact_signature(
        target.__init__, f"{_ATTENTION_CLASS}.__init__",
        positional=("self", "config", "vllm_config", "prefix", "gqa_interleaved_layout", "reduce_results"),
        defaults={"prefix": "", "gqa_interleaved_layout": False, "reduce_results": True},
    )
    require_exact_signature(
        getattr(target, "_can_use_fused_gdn_mtp_decode", None),
        f"{_ATTENTION_CLASS}._can_use_fused_gdn_mtp_decode",
        positional=("self", "attn_metadata"),
    )
    custom_op = importer(_CUSTOM_OP_MODULE)
    core_registry = getattr(custom_op, "op_registry", None)
    if (not isinstance(core_registry, dict)
            or core_registry.get("qwen_gated_delta_net_attention") is not target):
        raise GdnAbiError(f"{_ATTENTION_CLASS} has a foreign Core owner")
    registry = getattr(custom_op, "op_registry_oot", None)
    if not isinstance(registry, dict):
        raise GdnAbiError(f"{_CUSTOM_OP_MODULE}.op_registry_oot is unavailable")
    existing = registry.get(_ATTENTION_CLASS)
    if existing is not None:
        if (not isinstance(existing, type) or not issubclass(existing, target)
                or not getattr(existing, "_hcu_gdn_decode_owner", False)):
            raise GdnAbiError(f"{_ATTENTION_CLASS} OOT slot has a foreign owner")
        return custom_op, existing, None

    class HcuQwenGatedDeltaNetAttention(target):
        _hcu_gdn_decode_owner = True

        @property
        def enable_fused_gdn_spec_decode(self):
            return self._hcu_core_fused_spec_decode and gdn_core_fused_mtp_allowed()

        @enable_fused_gdn_spec_decode.setter
        def enable_fused_gdn_spec_decode(self, enabled):
            self._hcu_core_fused_spec_decode = enabled

        def _can_use_fused_gdn_mtp_decode(self, attn_metadata):
            return (gdn_core_fused_mtp_allowed()
                    and super()._can_use_fused_gdn_mtp_decode(attn_metadata))

    return custom_op, HcuQwenGatedDeltaNetAttention, target


def compile_identity() -> str:
    """Return the frozen per-op provider/source compile identity for decode."""
    requested = requested_backend("decode")
    if _plan_state is not None:
        resolvers_by_op, frozen = _plan_state
        cached = frozen.get(requested)
        if cached is not None:
            return cached
        identity = resolve_stage_compile_identity(
            "decode", _DECODE_OPS, resolvers_by_op
        )
        frozen[requested] = identity
        return identity
    return resolve_stage_compile_identity(
        "decode", _DECODE_OPS, _default_resolvers_by_op()
    )


def install(
    *,
    importer: Callable[[str], object] = importlib.import_module,
    aiter_importer: Callable[[str], object] | None = None,
    boltops_importer: Callable[[str], object] | None = None,
) -> bool:
    """Preflight ABIs and rebind the two Core decode GDN symbols once."""
    global _installed, _installing, _failure, _plan_state

    with _lock:
        if _failure is not None:
            raise RuntimeError(_failure)
        if _installing:
            _failure = "recursive HCU GDN decode activation"
            raise RuntimeError(_failure)
        if _installed is not None:
            check_health()
            return True
        if not gdn_master_enabled():
            return False

        backend = gdn_decode_backend()
        _installing = True
        try:
            qwen = importer(_TARGET_MODULE)
            if _failure is not None:
                raise RuntimeError(_failure)
            if backend == TRITON:
                # Explicit VLLM_HCU_GDN_DECODE_BACKEND=triton keeps Core's
                # official Triton decode leaves untouched, but still disables
                # Core's ROCm AITER single-token fast path (GDN_AITER_TRITON_AVAILABLE)
                # so VLLM_ROCM_USE_AITER=1 cannot bypass the explicit Triton choice.
                if getattr(qwen, "GDN_AITER_TRITON_AVAILABLE", False):
                    setattr(qwen, "GDN_AITER_TRITON_AVAILABLE", False)
                    _installed = (qwen, {}, {}, None)
                    return True
                return False

            vendor_aiter = importer if aiter_importer is None else aiter_importer
            vendor_boltops = importer if boltops_importer is None else boltops_importer
            originals = _validate_core_targets(qwen, importer)
            preflight_vendor_abis(
                _DECODE_OPS,
                aiter_importer=vendor_aiter,
                boltops_importer=vendor_boltops,
            )
            custom_op, oot_cls, register_target = _prepare_decode_attention_oot(qwen, importer)
            wrappers, resolvers_by_op, selectors = _build_wrappers(
                originals,
                aiter_importer=vendor_aiter,
                boltops_importer=vendor_boltops,
            )
            for selector in selectors:
                selector()
            frozen_identities: dict[str, str] = {}
            active_requested = requested_backend("decode")
            frozen_identities[active_requested] = resolve_stage_compile_identity(
                "decode", _DECODE_OPS, resolvers_by_op
            )
            if _failure is not None:
                raise RuntimeError(_failure)
            try:
                if register_target is not None:
                    register_target.register_oot(oot_cls)
                # Disable Core's ROCm AITER single-token fast path so single-token
                # decode routes through our HCU decode wrappers and slot-0 guard.
                if hasattr(qwen, "GDN_AITER_TRITON_AVAILABLE"):
                    setattr(qwen, "GDN_AITER_TRITON_AVAILABLE", False)
                for name, wrapper in wrappers.items():
                    setattr(qwen, name, wrapper)
            except BaseException as exc:
                _failure = (
                    "partial HCU GDN decode publication failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise RuntimeError(_failure) from exc
            _plan_state = (resolvers_by_op, frozen_identities)
            _installed = (qwen, originals, wrappers,
                          (custom_op, oot_cls, getattr(qwen, _ATTENTION_CLASS)))
            return True
        finally:
            _installing = False


def check_owned() -> bool:
    """Report whether all installed decode rebindings are still owned."""
    if _installed is None:
        return False
    qwen, _, wrappers, oot_state = _installed
    if getattr(qwen, "GDN_AITER_TRITON_AVAILABLE", False):
        return False
    if oot_state is not None:
        custom_op, oot_cls, target = oot_state
        registry = getattr(custom_op, "op_registry_oot", None)
        if not isinstance(registry, dict) or registry.get(_ATTENTION_CLASS) is not oot_cls:
            return False
        core_registry = getattr(custom_op, "op_registry", None)
        if (getattr(qwen, _ATTENTION_CLASS, None) is not target
                or not isinstance(core_registry, dict)
                or core_registry.get("qwen_gated_delta_net_attention") is not target):
            return False
    return all(
        getattr(qwen, name, None) is wrapper
        for name, wrapper in wrappers.items()
    )


def check_health() -> None:
    """Verify prior activation and ownership without repairing."""
    if _failure is not None:
        raise RuntimeError(_failure)
    if _installed is not None and not check_owned():
        raise RuntimeError(
            f"{_TARGET_MODULE} GDN decode bindings are no longer owned by hcu_vllm_das"
        )


__all__ = ["check_health", "check_owned", "compile_identity", "install"]
