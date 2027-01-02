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
import sys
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
    make_provider_selector,
    make_stage_resolvers,
    preflight_vendor_abis,
    requested_backend,
    require_exact_signature,
    resolve_stage_compile_identity,
)
from . import gdn_mtp_fused
from .gdn_installation import installation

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
_fused_mtp_kernel: Callable[..., torch.Tensor] | None = None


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


def _validate_packed_decode(arguments: dict[str, object]) -> None:
    """Enforce Core's packed tensor contract before either vendor can mutate state."""
    mixed_qkv = arguments["mixed_qkv"]
    initial_state = arguments["initial_state"]
    ssm_state_indices = arguments["ssm_state_indices"]
    out = arguments["out"]
    gates = (arguments["a"], arguments["b"])
    params = (arguments["A_log"], arguments["dt_bias"])
    if mixed_qkv.ndim != 2 or mixed_qkv.stride(-1) != 1:
        raise ValueError("mixed_qkv must be 2D with contiguous last dimension")
    batch, packed_width = mixed_qkv.shape
    if ssm_state_indices.shape != (batch,):
        raise ValueError("ssm_state_indices must have shape [B] for packed decode")
    if initial_state.ndim != 4 or initial_state.stride()[1:] != (
        initial_state.shape[2] * initial_state.shape[3], initial_state.shape[3], 1
    ):
        raise ValueError("packed decode requires dense initial_state [HV, V, K] dimensions")
    heads, value_dim, key_dim = initial_state.shape[1:]
    if any(gate.shape != (batch, heads) or gate.stride(-1) != 1 for gate in gates):
        raise ValueError("a and b must have shape [B, HV] with contiguous last dimension")
    if any(param.shape != (heads,) or param.stride(0) != 1 for param in params):
        raise ValueError("A_log and dt_bias must be contiguous with shape [HV]")
    if out.shape != (batch, 1, heads, value_dim) or not out.is_contiguous():
        raise ValueError("packed decode requires a contiguous output buffer [B, 1, HV, V]")
    tensors = (*gates, *params, initial_state, out, ssm_state_indices)
    if any(tensor.device != mixed_qkv.device for tensor in tensors):
        raise ValueError("All packed decode inputs must be on the same device")
    qk_width = packed_width - heads * value_dim
    if (min(heads, key_dim, value_dim, qk_width) <= 0 or qk_width % (2 * key_dim)
            or heads % (qk_width // (2 * key_dim))):
        raise ValueError("Invalid packed mixed_qkv width or head count")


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
    if not getattr(out, "is_cuda", False):
        return "a non-CUDA output buffer"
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
            "use_qk_l2norm_in_kernel", "is_kda", "beta_scale",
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
            "beta_scale": 1.0,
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
    resolvers_by_op: dict[str, dict[str, Callable]],
) -> tuple[dict[str, Callable], tuple[Callable, ...]]:
    sigmoid_op = "fused_sigmoid_gating_delta_rule_update"
    recurrent_op = "fused_recurrent_gated_delta_rule_packed_decode"
    official_sigmoid = originals[sigmoid_op]
    official_recurrent = originals[recurrent_op]
    sigmoid_sig = inspect.signature(official_sigmoid)
    recurrent_sig = inspect.signature(official_recurrent)

    resolve_boltops_sigmoid = resolvers_by_op[sigmoid_op][BOLTOPS]
    resolve_boltops_recurrent = resolvers_by_op[recurrent_op][BOLTOPS]
    select_sigmoid = make_provider_selector(
        "decode", sigmoid_op, resolvers_by_op[sigmoid_op]
    )
    select_recurrent = make_provider_selector(
        "decode", recurrent_op, resolvers_by_op[recurrent_op]
    )

    @functools.wraps(official_sigmoid)
    def hcu_sigmoid_update(*args, **kwargs):
        bound = sigmoid_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        # The local AITER and BoltOps signatures predate beta_scale.
        # Core owns the scaled update, including the recurrent state write.
        if bound.arguments["beta_scale"] != 1.0:
            return official_sigmoid(*args, **kwargs)
        bound.arguments.pop("beta_scale")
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
        mixed_qkv = bound.arguments["mixed_qkv"]
        if provider != TRITON and getattr(mixed_qkv, "is_cuda", False):
            _validate_packed_decode(bound.arguments)
        if provider == AITER:
            reason = _aiter_recurrent_unsupported(bound.arguments)
            if reason is not None:
                provider, kernel = aiter_input_fallback(
                    "decode", recurrent_op, reason, resolve_boltops_recurrent
                )
        if provider == BOLTOPS and getattr(mixed_qkv, "is_cuda", False):
            return kernel(*bound.args, **bound.kwargs, null_state_index=0)
        if provider == AITER:
            bound.arguments["ssm_state_indices"] = _aiter_state_indices(
                bound.arguments["ssm_state_indices"]
            )
            return kernel(*bound.args, **bound.kwargs)
        return official_recurrent(*bound.args, **bound.kwargs)

    selectors = (select_sigmoid, select_recurrent)
    return (
        {
            sigmoid_op: hcu_sigmoid_update,
            recurrent_op: hcu_recurrent_update,
        },
        selectors,
    )


def _prepare_decode_attention_oot(qwen, importer):
    """Keep Core's independent fused MTP path behind the selected HCU backend."""
    target = getattr(qwen, _ATTENTION_CLASS, None)
    if not isinstance(target, type) or not callable(getattr(target, "register_oot", None)):
        raise GdnAbiError(f"{_TARGET_MODULE}.{_ATTENTION_CLASS}.register_oot is unavailable")
    require_exact_signature(
        target.__init__, f"{_ATTENTION_CLASS}.__init__",
        positional=("self", "config", "vllm_config", "prefix", "gqa_interleaved_layout", "reduce_results",
                    "overlap_ba_proj", "fused_gdn_gated_rms_norm", "norm_eps", "a_log_dtype"),
        defaults={"prefix": "", "gqa_interleaved_layout": False, "reduce_results": True,
                  "overlap_ba_proj": False, "fused_gdn_gated_rms_norm": None,
                  "norm_eps": None, "a_log_dtype": torch.float32},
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
    if _ATTENTION_CLASS in registry:
        if (not isinstance(existing, type) or not issubclass(existing, target)
                or not getattr(existing, "_hcu_gdn_decode_owner", False)):
            raise GdnAbiError(f"{_ATTENTION_CLASS} OOT slot has a foreign owner")
        return custom_op, existing, None

    class HcuQwenGatedDeltaNetAttention(target):
        _hcu_gdn_decode_owner = True

        def _hcu_aiter_fused_mtp_active(self) -> bool:
            return (
                _installed is not None
                and _fused_mtp_kernel is not None
                and gdn_decode_backend() == AITER
                and not getattr(self, "use_replayssm", False)
                and getattr(self, "_hcu_gdn_replay", None) is None
            )

        @property
        def enable_fused_gdn_spec_decode(self):
            return self._hcu_core_fused_spec_decode and (
                gdn_core_fused_mtp_allowed() or self._hcu_aiter_fused_mtp_active()
            )

        @enable_fused_gdn_spec_decode.setter
        def enable_fused_gdn_spec_decode(self, enabled):
            self._hcu_core_fused_spec_decode = enabled

        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            # Keep Core's normal frontend and output projection for every batch.
            # A fallback must see the original QKV view, including its row stride.
            replay = getattr(self, "_hcu_gdn_replay", None)
            if getattr(self, "beta_scale", 1.0) == 1.0 and replay is not None and replay.decode(
                self, mixed_qkv, b, a, core_attn_out, qwen.causal_conv1d_update
            ):
                return
            return super()._forward_core(mixed_qkv, b, a, core_attn_out)

        def _can_use_fused_gdn_mtp_decode(self, attn_metadata):
            return (
                (gdn_core_fused_mtp_allowed() or self._hcu_aiter_fused_mtp_active())
                and super()._can_use_fused_gdn_mtp_decode(attn_metadata)
            )

        def _forward_core_decode_spec_fused_norm(
            self,
            mixed_qkv,
            b,
            a,
            output_gate,
            core_attn_out,
            attn_metadata,
        ):
            if self._hcu_aiter_fused_mtp_active() and gdn_mtp_fused.try_forward(
                _fused_mtp_kernel,
                self,
                mixed_qkv,
                b,
                a,
                output_gate,
                core_attn_out,
                attn_metadata,
            ):
                return
            if gdn_core_fused_mtp_allowed():
                return super()._forward_core_decode_spec_fused_norm(
                    mixed_qkv=mixed_qkv,
                    b=b,
                    a=a,
                    output_gate=output_gate,
                    core_attn_out=core_attn_out,
                    attn_metadata=attn_metadata,
                )
            self._forward_core(
                mixed_qkv=mixed_qkv,
                b=b,
                a=a,
                core_attn_out=core_attn_out,
            )
            num_actual_tokens = attn_metadata.num_actual_tokens
            self._rms_norm_gated_cuda(
                core_attn_out[:num_actual_tokens],
                output_gate[:num_actual_tokens],
                core_attn_out[:num_actual_tokens],
            )

    return custom_op, HcuQwenGatedDeltaNetAttention, target


def _with_fused_mtp_identity(identity: str, requested: str, fused_mtp: object) -> str:
    if requested == AITER and fused_mtp is not None:
        return f"{identity}|fused-mtp=aiter"
    return identity


def compile_identity() -> str:
    """Return the frozen per-op provider/source compile identity for decode."""
    requested = requested_backend("decode")
    if _plan_state is not None:
        resolvers_by_op, frozen = _plan_state
        cached = frozen.get(requested)
        if cached is not None:
            return cached
        identity = _with_fused_mtp_identity(
            resolve_stage_compile_identity("decode", _DECODE_OPS, resolvers_by_op),
            requested,
            _fused_mtp_kernel,
        )
        frozen[requested] = identity
        return identity
    return resolve_stage_compile_identity(
        "decode", _DECODE_OPS, make_stage_resolvers(_DECODE_OPS)
    )


def install(
    *,
    importer: Callable[[str], object] = importlib.import_module,
    aiter_importer: Callable[[str], object] | None = None,
    boltops_importer: Callable[[str], object] | None = None,
    transaction=None,
) -> bool:
    """Prepare Core and vendor bindings for a standalone or joint install."""
    stage = sys.modules[__name__]
    with installation(transaction) as plan:
        if not plan.prepare(stage, "GDN decode"):
            return True
        if not gdn_master_enabled():
            return False

        backend = gdn_decode_backend()
        qwen = importer(_TARGET_MODULE)
        if backend == TRITON:
            if not getattr(qwen, "GDN_AITER_TRITON_AVAILABLE", False):
                return False
            plan.bind(qwen, "GDN_AITER_TRITON_AVAILABLE", False)
            plan.bind(stage, "_installed", (qwen, {}, {}, None))
            return True

        originals = _validate_core_targets(qwen, importer)
        custom_op, oot_cls, register_target = _prepare_decode_attention_oot(qwen, importer)
        effective_aiter_importer = importer if aiter_importer is None else aiter_importer
        preflighted_aiter_mods: list[object] = []

        def _tracking_aiter_importer(name: str):
            mod = effective_aiter_importer(name)
            if name == "aiter.ops.fla":
                preflighted_aiter_mods.append(mod)
            return mod

        resolvers = preflight_vendor_abis(
            _DECODE_OPS, backend=backend,
            aiter_importer=_tracking_aiter_importer,
            boltops_importer=importer if boltops_importer is None else boltops_importer,
        )
        mtp_aiter_importer = (
            (lambda name: preflighted_aiter_mods[-1] if name == "aiter.ops.fla" else effective_aiter_importer(name))
            if preflighted_aiter_mods
            else effective_aiter_importer
        )
        fused_mtp = (
            gdn_mtp_fused.resolve_kernel(mtp_aiter_importer)
            if backend == AITER
            else None
        )
        wrappers, selectors = _build_wrappers(originals, resolvers)
        for selector in selectors:
            selector()
        requested = requested_backend("decode")
        identity = _with_fused_mtp_identity(
            resolve_stage_compile_identity("decode", _DECODE_OPS, resolvers),
            requested,
            fused_mtp,
        )
        if register_target is not None:
            plan.register(custom_op.op_registry_oot, register_target, oot_cls)
        if hasattr(qwen, "GDN_AITER_TRITON_AVAILABLE"):
            plan.bind(qwen, "GDN_AITER_TRITON_AVAILABLE", False)
        for name, wrapper in wrappers.items():
            plan.bind(qwen, name, wrapper)
        oot_state = (custom_op, oot_cls, getattr(qwen, _ATTENTION_CLASS))
        plan.bind(stage, "_fused_mtp_kernel", fused_mtp)
        plan.bind(stage, "_plan_state", (resolvers, {requested: identity}))
        plan.bind(stage, "_installed", (qwen, originals, wrappers, oot_state))
        return True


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
