# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""EngineArgs compatibility adapter for HCU-owned feature configuration.

The adapter intentionally does not add dataclass fields.  It removes legacy
HCU keyword arguments before the generated vLLM constructor sees them and
stores their normalized representation under ``additional_config['hcu']``.
"""

from __future__ import annotations
import os

import functools
import inspect
import json
import sys
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass as official_dataclass
from types import ModuleType
from typing import Any

from vllm_hcu.patch.config import (
    HCU_GDN_PREFILL_BACKENDS,
    HcuFeatureConfig,
    bind_hcu_eplb_config,
    get_hcu_config,
    normalize_hcu_moe_backend,
    set_hcu_config,
)
from vllm_hcu.patch.runtime_state import PATCH_REGISTRY, PatchRegistry, run_patch

from ._common import PatchCompatibilityError, apply_once, load_exact_module

TARGET_MODULE = "vllm.engine.arg_utils"
PATCH_ID = "platform.core_fix.hcu_config.engine_args"
TARGETS = (
    f"{TARGET_MODULE}.EngineArgs.__init__",
    f"{TARGET_MODULE}.AsyncEngineArgs.__init__",
    f"{TARGET_MODULE}.EngineArgs.from_cli_args",
    f"{TARGET_MODULE}.EngineArgs.create_engine_config",
    f"{TARGET_MODULE}.EngineArgs.add_cli_args",
)
_MARKER = "_vllm_hcu_feature_sidecar_patch_applied"
_DATACLASS_BRIDGE_MARKER = "_vllm_hcu_engine_args_dataclass_bridge"
_MISSING = object()
_HCU_BOOLEAN_KWARGS = (
    "enable_lightly_cp",
    "enable_lightly_cplb",
    "enable_custom_sp",
    "enable_multi_layers_mtp",
    "enable_dsa_cache_layer_split",
)
_HCU_EPLB_FIELDS = {
    "expert_map_path": "expert_map_path",
    "expert_map_record_path": "expert_map_record_path",
    "disable_rearrange": "eplb_disable_rearrange",
    "static_dispatch_policy": "eplb_static_dispatch_policy",
}
_DEEP_GEMM_BACKEND = "deep_gemm"
_LEGACY_DEEP_GEMM_BACKEND = "dpsk_deep_gemm"
_UPSTREAM_BACKEND = "auto"
_DEEPEP_AUTO_BACKEND = "deepep_auto"
_DEEPEP_AUTO_UPSTREAM_BACKEND = "deepep_low_latency"
_FLASH_ATTN_BACKEND = "FLASH_ATTN"
_GDN_PREFILL_UPSTREAM_BACKEND = "triton"
_HCU_FLASH_ATTN_ALIASES = {
    "FLASH_ATTN_CLASSIC": "classic",
    "FLASH_ATTN_CUTLASS": "cutlass",
    "FLASH_ATTN_VARLEN": "varlen",
}


def _resolve_requested_flash_mode(
    backend: str,
    existing_mode: str | None,
) -> str | None:
    normalized = backend.upper()
    if normalized == _FLASH_ATTN_BACKEND:
        return existing_mode
    return _HCU_FLASH_ATTN_ALIASES.get(normalized)


def _require_engine_args_class(module: ModuleType, name: str) -> type:
    value = getattr(module, name, None)
    if not isinstance(value, type):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.{name} is missing"
        )
    init = vars(value).get("__init__")
    if not callable(init):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.{name}.__init__ is missing"
        )
    try:
        parameters = inspect.signature(init).parameters
    except (TypeError, ValueError) as exc:
        raise PatchCompatibilityError(
            f"cannot inspect required HCU patch target {TARGET_MODULE}.{name}.__init__"
        ) from exc
    required = {
        "additional_config",
        "all2all_backend",
        "attention_backend",
        "attention_config",
        "gdn_prefill_backend",
        "moe_backend",
        "kernel_config",
        "eplb_config",
        "speculative_config",
    }
    if not required.issubset(parameters):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.{name}.__init__ has "
            f"incompatible signature {inspect.signature(init)}"
        )
    return value


def _normalise_constructor_kwargs(
    signature: inspect.Signature,
    self: object,
    args: tuple[Any, ...],
    kwargs: MutableMapping[str, Any],
) -> HcuFeatureConfig:
    top_level_multi_mtp = kwargs.get("enable_multi_layers_mtp")
    top_level_multi_mtp_present = "enable_multi_layers_mtp" in kwargs
    updates = {
        name: kwargs.pop(name)
        for name in _HCU_BOOLEAN_KWARGS
        if name in kwargs
    }
    eplb_payload = kwargs.get("eplb_config")
    if isinstance(eplb_payload, Mapping):
        official_eplb = dict(eplb_payload)
        for public_name, sidecar_name in _HCU_EPLB_FIELDS.items():
            if public_name in official_eplb:
                updates[sidecar_name] = official_eplb.pop(public_name)
        kwargs["eplb_config"] = official_eplb
    # Bind after removing HCU-only keywords so positional official arguments
    # (especially additional_config) participate in normalization instead of
    # being overwritten by a default sidecar after construction.
    try:
        bound = signature.bind_partial(self, *args, **kwargs)
    except TypeError:
        # Preserve the generated dataclass constructor's normal diagnostics.
        raise

    additional = bound.arguments.get("additional_config")
    if additional is not None and not isinstance(additional, Mapping):
        raise TypeError("additional_config must be a mapping or None")
    feature_config = get_hcu_config({"additional_config": additional})
    explicit_sidecar: Mapping[str, Any] = {}
    if isinstance(additional, Mapping):
        raw_hcu = additional.get("hcu")
        if isinstance(raw_hcu, HcuFeatureConfig):
            explicit_sidecar = raw_hcu.to_dict()
        elif isinstance(raw_hcu, Mapping):
            explicit_sidecar = raw_hcu
    for name, value in updates.items():
        if name in explicit_sidecar and explicit_sidecar[name] != value:
            raise ValueError(
                f"conflicting {name} values in HCU sidecar and top-level "
                "EngineArgs keyword"
            )

    requested_flash_mode: str | None = None
    top_level_attention_backend = bound.arguments.get("attention_backend")
    if isinstance(top_level_attention_backend, str):
        requested_flash_mode = _resolve_requested_flash_mode(
            top_level_attention_backend,
            feature_config.hcu_flash_attn_mode,
        )
        if requested_flash_mode is not None:
            if "attention_backend" not in kwargs:
                raise TypeError(
                    "positional HCU flash-attention aliases are not supported; "
                    "pass attention_backend by keyword"
                )
            kwargs["attention_backend"] = _FLASH_ATTN_BACKEND

    attention_config = bound.arguments.get("attention_config")
    if isinstance(attention_config, Mapping):
        nested_backend = attention_config.get("backend")
        if isinstance(nested_backend, str):
            nested_mode = _resolve_requested_flash_mode(
                nested_backend,
                feature_config.hcu_flash_attn_mode,
            )
            if nested_mode is not None:
                if "attention_config" not in kwargs:
                    raise TypeError(
                        "positional attention_config containing an HCU "
                        "flash-attention alias is not supported; pass it by keyword"
                    )
                if requested_flash_mode is not None and requested_flash_mode != nested_mode:
                    raise ValueError(
                        "conflicting HCU flash-attention aliases in attention_backend "
                        "and attention_config.backend"
                    )
                requested_flash_mode = nested_mode
                normalized_attention = dict(attention_config)
                normalized_attention["backend"] = _FLASH_ATTN_BACKEND
                kwargs["attention_config"] = normalized_attention

    if requested_flash_mode is not None:
        existing_mode = feature_config.hcu_flash_attn_mode
        if existing_mode is not None and existing_mode != requested_flash_mode:
            raise ValueError(
                "conflicting hcu_flash_attn_mode in HCU sidecar and attention backend alias"
            )
        feature_config = feature_config.with_updates(
            hcu_flash_attn_mode=requested_flash_mode
        )

    requested_deepep_auto = feature_config.deepep_auto
    top_level_all2all = bound.arguments.get("all2all_backend")
    if top_level_all2all == _DEEPEP_AUTO_BACKEND:
        if "all2all_backend" not in kwargs:
            raise TypeError(
                "positional deepep_auto is not supported; pass "
                "all2all_backend='deepep_auto' so HCU can normalize it before "
                "upstream validation"
            )
        requested_deepep_auto = True
        kwargs["all2all_backend"] = _DEEPEP_AUTO_UPSTREAM_BACKEND
    elif requested_deepep_auto and top_level_all2all not in (
        None,
        _DEEPEP_AUTO_UPSTREAM_BACKEND,
    ):
        raise ValueError(
            "HCU sidecar selects deepep_auto but EngineArgs.all2all_backend "
            f"selects {top_level_all2all!r}"
        )

    requested_gdn_prefill = feature_config.hcu_gdn_prefill_backend
    top_level_gdn_prefill = bound.arguments.get("gdn_prefill_backend")
    if top_level_gdn_prefill in HCU_GDN_PREFILL_BACKENDS:
        if "gdn_prefill_backend" not in kwargs:
            raise TypeError(
                "positional HCU gdn_prefill_backend values are not supported; "
                "pass gdn_prefill_backend by keyword"
            )
        if (
            requested_gdn_prefill is not None
            and requested_gdn_prefill != top_level_gdn_prefill
        ):
            raise ValueError(
                "conflicting hcu_gdn_prefill_backend in HCU sidecar and "
                "EngineArgs.gdn_prefill_backend"
            )
        requested_gdn_prefill = top_level_gdn_prefill
        kwargs["gdn_prefill_backend"] = _GDN_PREFILL_UPSTREAM_BACKEND
    elif requested_gdn_prefill is not None and top_level_gdn_prefill not in (
        None,
        _GDN_PREFILL_UPSTREAM_BACKEND,
    ):
        raise ValueError(
            f"HCU sidecar selects {requested_gdn_prefill} but "
            f"EngineArgs.gdn_prefill_backend selects {top_level_gdn_prefill!r}"
        )
    elif (
        requested_gdn_prefill is not None
        and top_level_gdn_prefill is None
        and "gdn_prefill_backend" not in bound.arguments
    ):
        # Sidecar-only selection: pin vLLM to the FLA path the HCU wrappers own.
        kwargs["gdn_prefill_backend"] = _GDN_PREFILL_UPSTREAM_BACKEND

    requested_deep_gemm = feature_config.moe_backend == _DEEP_GEMM_BACKEND
    raw_top_level_backend = bound.arguments.get("moe_backend")
    top_level_backend = normalize_hcu_moe_backend(raw_top_level_backend)
    if raw_top_level_backend == _LEGACY_DEEP_GEMM_BACKEND:
        if "moe_backend" not in kwargs:
            raise TypeError(
                "positional dpsk_deep_gemm is not supported; pass "
                "moe_backend='dpsk_deep_gemm' by keyword"
            )
        kwargs["moe_backend"] = top_level_backend
    if top_level_backend == _DEEP_GEMM_BACKEND:
        requested_deep_gemm = True
    elif requested_deep_gemm and top_level_backend in (None, _UPSTREAM_BACKEND):
        # The sidecar is a mirror of the explicit public backend selection.
        # Restore that selection when an EngineArgs instance is constructed
        # from serialized additional_config. argparse supplies ``auto`` even
        # when the CLI option was omitted, so both forms mean "no overriding
        # explicit official backend" here.
        kwargs["moe_backend"] = _DEEP_GEMM_BACKEND
    elif requested_deep_gemm:
        raise ValueError(
            "HCU sidecar selects deep_gemm but EngineArgs.moe_backend "
            f"selects {top_level_backend!r}"
        )

    kernel_config = bound.arguments.get("kernel_config")
    if isinstance(kernel_config, Mapping) or kernel_config is not None:
        nested_backend = (
            kernel_config.get("moe_backend")
            if isinstance(kernel_config, Mapping)
            else getattr(kernel_config, "moe_backend", None)
        )
        raw_nested_backend = nested_backend
        nested_backend = normalize_hcu_moe_backend(raw_nested_backend)
        if raw_nested_backend == _LEGACY_DEEP_GEMM_BACKEND:
            if isinstance(kernel_config, Mapping):
                if "kernel_config" not in kwargs:
                    raise TypeError(
                        "positional KernelConfig with dpsk_deep_gemm is not "
                        "supported; pass kernel_config by keyword"
                    )
                normalized_kernel = dict(kernel_config)
                normalized_kernel["moe_backend"] = nested_backend
                kwargs["kernel_config"] = normalized_kernel
            else:
                setattr(kernel_config, "moe_backend", nested_backend)
        if nested_backend == _DEEP_GEMM_BACKEND:
            if top_level_backend not in (
                None,
                _UPSTREAM_BACKEND,
                _DEEP_GEMM_BACKEND,
            ):
                raise ValueError(
                    "KernelConfig selects deep_gemm but EngineArgs.moe_backend "
                    f"selects {top_level_backend!r}"
                )
            requested_deep_gemm = True
        elif requested_deep_gemm and nested_backend not in (None, _UPSTREAM_BACKEND):
            raise ValueError(
                "HCU sidecar selects deep_gemm but "
                f"KernelConfig.moe_backend selects {nested_backend!r}"
            )

    speculative_config = bound.arguments.get("speculative_config")
    if isinstance(speculative_config, Mapping) and (
        "enable_multi_layers_mtp" in speculative_config
    ):
        if "speculative_config" not in kwargs:
            raise TypeError(
                "positional speculative_config containing enable_multi_layers_mtp "
                "is not supported; pass speculative_config by keyword"
            )
        nested_multi_mtp = speculative_config["enable_multi_layers_mtp"]
        if (
            "enable_multi_layers_mtp" in explicit_sidecar
            and explicit_sidecar["enable_multi_layers_mtp"] != nested_multi_mtp
        ):
            raise ValueError(
                "conflicting enable_multi_layers_mtp values in HCU sidecar "
                "and speculative_config"
            )
        if (
            top_level_multi_mtp_present
            and top_level_multi_mtp != nested_multi_mtp
        ):
            raise ValueError(
                "conflicting enable_multi_layers_mtp values in the top-level "
                "EngineArgs keyword and speculative_config"
            )
        normalized_speculative = dict(speculative_config)
        normalized_speculative.pop("enable_multi_layers_mtp")
        kwargs["speculative_config"] = normalized_speculative
        updates["enable_multi_layers_mtp"] = nested_multi_mtp

    if requested_deep_gemm:
        updates["moe_backend"] = _DEEP_GEMM_BACKEND
    if requested_deepep_auto:
        updates["deepep_auto"] = True
    if requested_gdn_prefill is not None:
        updates["hcu_gdn_prefill_backend"] = requested_gdn_prefill
    return feature_config.with_updates(**updates) if updates else feature_config


def _normalise_existing_engine_args(engine_args: object) -> HcuFeatureConfig:
    feature_config = get_hcu_config(engine_args)

    attention_backend = getattr(engine_args, "attention_backend", None)
    if isinstance(attention_backend, str):
        requested_flash_mode = _resolve_requested_flash_mode(
            attention_backend,
            feature_config.hcu_flash_attn_mode,
        )
        if requested_flash_mode is not None:
            if (
                feature_config.hcu_flash_attn_mode is not None
                and feature_config.hcu_flash_attn_mode != requested_flash_mode
            ):
                raise ValueError(
                    "conflicting hcu_flash_attn_mode in HCU sidecar and "
                    "attention backend alias"
                )
            setattr(engine_args, "attention_backend", _FLASH_ATTN_BACKEND)
            feature_config = feature_config.with_updates(
                hcu_flash_attn_mode=requested_flash_mode
            )

    attention_config = getattr(engine_args, "attention_config", None)
    direct_mode = getattr(attention_config, "hcu_flash_attn_mode", None)
    if direct_mode is not None:
        if (
            feature_config.hcu_flash_attn_mode is not None
            and feature_config.hcu_flash_attn_mode != direct_mode
        ):
            raise ValueError(
                "conflicting hcu_flash_attn_mode in HCU sidecar and AttentionConfig"
            )
        feature_config = feature_config.with_updates(
            hcu_flash_attn_mode=direct_mode
        )
    requested_deep_gemm = feature_config.moe_backend == _DEEP_GEMM_BACKEND

    requested_deepep_auto = feature_config.deepep_auto
    all2all_backend = getattr(engine_args, "all2all_backend", None)
    if all2all_backend == _DEEPEP_AUTO_BACKEND:
        requested_deepep_auto = True
        setattr(
            engine_args,
            "all2all_backend",
            _DEEPEP_AUTO_UPSTREAM_BACKEND,
        )
    elif requested_deepep_auto and all2all_backend != _DEEPEP_AUTO_UPSTREAM_BACKEND:
        raise ValueError(
            "HCU sidecar selects deepep_auto but EngineArgs.all2all_backend "
            f"selects {all2all_backend!r}"
        )

    gdn_prefill_backend = getattr(engine_args, "gdn_prefill_backend", None)
    if gdn_prefill_backend in HCU_GDN_PREFILL_BACKENDS:
        if (
            feature_config.hcu_gdn_prefill_backend is not None
            and feature_config.hcu_gdn_prefill_backend != gdn_prefill_backend
        ):
            raise ValueError(
                "conflicting hcu_gdn_prefill_backend in HCU sidecar and "
                "EngineArgs.gdn_prefill_backend"
            )
        setattr(engine_args, "gdn_prefill_backend", _GDN_PREFILL_UPSTREAM_BACKEND)
        feature_config = feature_config.with_updates(
            hcu_gdn_prefill_backend=gdn_prefill_backend
        )
    elif (
        feature_config.hcu_gdn_prefill_backend is not None
        and gdn_prefill_backend not in (None, _GDN_PREFILL_UPSTREAM_BACKEND)
    ):
        raise ValueError(
            f"HCU sidecar selects {feature_config.hcu_gdn_prefill_backend} but "
            f"EngineArgs.gdn_prefill_backend selects {gdn_prefill_backend!r}"
        )
    elif (
        feature_config.hcu_gdn_prefill_backend is not None
        and gdn_prefill_backend is None
    ):
        # Sidecar-only selection: pin vLLM to the FLA path the HCU wrappers own.
        setattr(engine_args, "gdn_prefill_backend", _GDN_PREFILL_UPSTREAM_BACKEND)

    backend = normalize_hcu_moe_backend(
        getattr(engine_args, "moe_backend", _UPSTREAM_BACKEND)
    )
    setattr(engine_args, "moe_backend", backend)
    if backend == _DEEP_GEMM_BACKEND:
        requested_deep_gemm = True
    elif requested_deep_gemm and backend == _UPSTREAM_BACKEND:
        setattr(engine_args, "moe_backend", _DEEP_GEMM_BACKEND)
    elif requested_deep_gemm:
        raise ValueError(
            "HCU sidecar selects deep_gemm but EngineArgs.moe_backend "
            f"selects {backend!r}"
        )

    kernel_config = getattr(engine_args, "kernel_config", None)
    nested_backend = (
        kernel_config.get("moe_backend", _UPSTREAM_BACKEND)
        if isinstance(kernel_config, Mapping)
        else getattr(kernel_config, "moe_backend", _UPSTREAM_BACKEND)
    )
    nested_backend = normalize_hcu_moe_backend(nested_backend)
    if isinstance(kernel_config, MutableMapping):
        kernel_config["moe_backend"] = nested_backend
    elif kernel_config is not None:
        setattr(kernel_config, "moe_backend", nested_backend)
    if nested_backend == _DEEP_GEMM_BACKEND:
        if backend not in (_UPSTREAM_BACKEND, _DEEP_GEMM_BACKEND):
            raise ValueError(
                "KernelConfig selects deep_gemm but EngineArgs.moe_backend "
                f"selects {backend!r}"
            )
        requested_deep_gemm = True
    elif requested_deep_gemm and nested_backend != _UPSTREAM_BACKEND:
        raise ValueError(
            "HCU sidecar selects deep_gemm but KernelConfig.moe_backend "
            f"selects {nested_backend!r}"
        )

    if requested_deep_gemm and feature_config.moe_backend != _DEEP_GEMM_BACKEND:
        feature_config = feature_config.with_updates(moe_backend=_DEEP_GEMM_BACKEND)
    if requested_deepep_auto and not feature_config.deepep_auto:
        feature_config = feature_config.with_updates(deepep_auto=True)

    speculative_config = getattr(engine_args, "speculative_config", None)
    if isinstance(speculative_config, Mapping) and (
        "enable_multi_layers_mtp" in speculative_config
    ):
        nested_multi_mtp = speculative_config["enable_multi_layers_mtp"]
        if feature_config.enable_multi_layers_mtp != nested_multi_mtp:
            raise ValueError(
                "conflicting enable_multi_layers_mtp values in HCU sidecar "
                "and speculative_config"
            )
        feature_config = feature_config.with_updates(
            enable_multi_layers_mtp=nested_multi_mtp
        )
        normalized_speculative = dict(speculative_config)
        normalized_speculative.pop("enable_multi_layers_mtp")
        setattr(engine_args, "speculative_config", normalized_speculative)
    set_hcu_config(engine_args, feature_config)
    return feature_config


def _wrap_constructor(owner: type) -> None:
    original = vars(owner)["__init__"]
    signature = inspect.signature(original)

    @functools.wraps(original)
    def hcu_init(self, *args: Any, **kwargs: Any) -> None:
        feature_config = _normalise_constructor_kwargs(
            signature,
            self,
            args,
            kwargs,
        )
        original(self, *args, **kwargs)
        # The upstream generated constructor has now initialized
        # additional_config.  Store a plain dict for hash/pickle/JSON support.
        set_hcu_config(self, feature_config)

    setattr(owner, "_vllm_hcu_original_init", original)
    setattr(owner, "__init__", hcu_init)


def apply_to_module(module: ModuleType) -> bool:
    """Install constructor/config wrappers on the exact audited target module."""

    arg_utils = load_exact_module(TARGET_MODULE, module)
    if getattr(arg_utils, _MARKER, False):
        return False

    engine_args = _require_engine_args_class(arg_utils, "EngineArgs")
    async_engine_args = _require_engine_args_class(arg_utils, "AsyncEngineArgs")
    create_engine_config = vars(engine_args).get("create_engine_config")
    from_cli_descriptor = vars(engine_args).get("from_cli_args")
    add_cli_descriptor = vars(engine_args).get("add_cli_args")
    if not callable(create_engine_config):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}."
            "EngineArgs.create_engine_config is missing"
        )
    if not isinstance(from_cli_descriptor, classmethod):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}."
            "EngineArgs.from_cli_args must be a classmethod"
        )
    if not isinstance(add_cli_descriptor, staticmethod):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}."
            "EngineArgs.add_cli_args must be a staticmethod"
        )
    from_cli_args = from_cli_descriptor.__func__
    from_cli_signature = inspect.signature(from_cli_args)
    if tuple(from_cli_signature.parameters) != ("cls", "args"):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}."
            f"EngineArgs.from_cli_args has incompatible signature {from_cli_signature}"
        )
    signature = inspect.signature(create_engine_config)
    if tuple(signature.parameters) != ("self", "usage_context", "headless"):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}."
            f"EngineArgs.create_engine_config has incompatible signature {signature}"
        )
    add_cli_args = add_cli_descriptor.__func__
    add_cli_signature = inspect.signature(add_cli_args)
    if tuple(add_cli_signature.parameters) != ("parser",):
        raise PatchCompatibilityError(
            f"required HCU patch target {TARGETS[4]} has incompatible "
            f"signature {add_cli_signature}"
        )

    _wrap_constructor(engine_args)
    _wrap_constructor(async_engine_args)

    @classmethod
    @functools.wraps(from_cli_args)
    def hcu_from_cli_args(cls, args):
        engine_args_instance = from_cli_args(cls, args)
        feature_config = get_hcu_config(engine_args_instance)
        # Include every registered HCU boolean (not just the lightly-CP trio)
        # so flags like --enable-dsa-cache-layer-split reach the sidecar.
        updates = {
            name: getattr(args, name)
            for name in _HCU_BOOLEAN_KWARGS
            if hasattr(args, name)
        }
        if updates:
            feature_config = feature_config.with_updates(**updates)
            set_hcu_config(engine_args_instance, feature_config)
        return engine_args_instance

    setattr(engine_args, "_vllm_hcu_original_from_cli_args", from_cli_descriptor)
    setattr(engine_args, "from_cli_args", hcu_from_cli_args)

    @functools.wraps(add_cli_args)
    def hcu_add_cli_args(parser):
        result = add_cli_args(parser)
        actions = {
            getattr(action, "dest", None): action
            for action in getattr(result, "_actions", ())
        }
        all2all_action = actions.get("all2all_backend")
        if all2all_action is None:
            raise PatchCompatibilityError(
                "EngineArgs.add_cli_args did not install --all2all-backend"
            )
        choices = getattr(all2all_action, "choices", None)
        if choices is None:
            raise PatchCompatibilityError(
                "--all2all-backend CLI action has no audited choices"
            )
        if _DEEPEP_AUTO_BACKEND not in choices:
            all2all_action.choices = tuple(choices) + (_DEEPEP_AUTO_BACKEND,)

        eplb_action = actions.get("eplb_config")
        if eplb_action is None or not callable(getattr(eplb_action, "type", None)):
            raise PatchCompatibilityError(
                "EngineArgs.add_cli_args did not install an audited "
                "--eplb-config converter"
            )
        # Upstream eagerly constructs EPLBConfig inside argparse.  Delay that
        # validation so the wrapped EngineArgs constructor can first extract
        # the HCU-owned offline fields and then pass only official fields to
        # EPLBConfig.
        eplb_action.type = json.loads

        gdn_action = actions.get("gdn_prefill_backend")
        if gdn_action is None:
            raise PatchCompatibilityError(
                "EngineArgs.add_cli_args did not install --gdn-prefill-backend"
            )
        gdn_choices = getattr(gdn_action, "choices", None)
        if gdn_choices is None:
            raise PatchCompatibilityError(
                "--gdn-prefill-backend CLI action has no audited choices"
            )
        missing = tuple(
            name for name in HCU_GDN_PREFILL_BACKENDS if name not in gdn_choices
        )
        if missing:
            gdn_action.choices = tuple(gdn_choices) + missing
        return result

    setattr(engine_args, "_vllm_hcu_original_add_cli_args", add_cli_descriptor)
    setattr(engine_args, "add_cli_args", staticmethod(hcu_add_cli_args))

    @functools.wraps(create_engine_config)
    def hcu_create_engine_config(self, *args: Any, **kwargs: Any):
        feature_config = _normalise_existing_engine_args(self)
        config = create_engine_config(self, *args, **kwargs)
        # Host synchronisation and dynamic compact KV cannot be CUDA-captured.
        # Explicit EAGER also makes a residency-off comparison use the same mode.
        if (os.environ.get('VLLM_HCU_HISPARSE_EAGER') == '1' or
            (os.environ.get('VLLM_HCU_HISPARSE_RESIDENCY') == '1' and
             os.environ.get('VLLM_HCU_HISPARSE_DEVICE') == '1')):
            from vllm.config.compilation import CUDAGraphMode
            config.model_config.enforce_eager = True
            config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            if config.speculative_config is not None:
                config.speculative_config.enforce_eager = True
        _hisparse_blocks = os.environ.get("VLLM_HCU_HISPARSE_GPU_BLOCKS")
        if _hisparse_blocks:
            config.cache_config.num_gpu_blocks_override = int(_hisparse_blocks)
        # Compose native CPU KV offloading *under* MultiConnector: the wheel's
        # VllmConfig._post_init_kv_transfer_config would otherwise overwrite
        # kv_connector with OffloadingConnector and drop the other children.
        try:
            from vllm.config.vllm import VllmConfig as _VC

            if not getattr(_VC, "_hcu_hisparse_offload_wrapped", False):
                _orig_post = _VC._post_init_kv_transfer_config

                def _post(self):
                    ktc = getattr(self, "kv_transfer_config", None)
                    cache = getattr(self, "cache_config", None)
                    size = getattr(cache, "kv_offloading_size", None)
                    if size and ktc is not None and ktc.kv_connector == "MultiConnector":
                        connectors = ktc.kv_connector_extra_config.setdefault(
                            "connectors", []
                        )
                        if not any(
                            c.get("kv_connector") == "OffloadingConnector"
                            for c in connectors
                        ):
                            connectors.append(
                                {
                                    "kv_connector": "OffloadingConnector",
                                    "kv_role": "kv_both",
                                    "kv_connector_extra_config": {
                                        "cpu_bytes_to_use": int(size * (1 << 30))
                                    },
                                }
                            )
                        ktc.kv_role = "kv_both"
                        return
                    return _orig_post(self)

                _VC._post_init_kv_transfer_config = _post
                _VC._hcu_hisparse_offload_wrapped = True
        except Exception:
            pass
        _all2all = os.environ.get("VLLM_HCU_ALL2ALL_BACKEND")
        if _all2all:
            try:
                config.parallel_config.all2all_backend = _all2all
            except Exception:
                pass
        _hisparse_kvbytes = os.environ.get("VLLM_HCU_HISPARSE_KV_CACHE_BYTES")
        if _hisparse_kvbytes:
            config.cache_config.kv_cache_memory_bytes = int(_hisparse_kvbytes)
        _hisparse_mbt = os.environ.get("VLLM_HCU_HISPARSE_MAX_BATCHED_TOKENS")
        if _hisparse_mbt:
            config.scheduler_config.max_num_batched_tokens = int(_hisparse_mbt)
        _hisparse_mns = os.environ.get("VLLM_HCU_HISPARSE_MAX_NUM_SEQS")
        if _hisparse_mns:
            config.scheduler_config.max_num_seqs = int(_hisparse_mns)
        _hisparse_offload = os.environ.get("VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB")
        if _hisparse_offload and float(_hisparse_offload) > 0:
            # Compose OffloadingConnector directly as a MultiConnector child and
            # leave cache_config.kv_offloading_size unset: the wheel's
            # VllmConfig._post_init_kv_transfer_config would otherwise overwrite
            # the top-level connector with OffloadingConnector in some processes
            # but not others, causing scheduler/worker metadata mismatch.
            _ktc = getattr(config, "kv_transfer_config", None)
            if _ktc is not None and _ktc.kv_connector == "MultiConnector":
                _conns = _ktc.kv_connector_extra_config.setdefault("connectors", [])
                if not any(
                    c.get("kv_connector") == "OffloadingConnector" for c in _conns
                ):
                    # MultiConnector loads from the FIRST child that advertises
                    # matched tokens; put the CPU offload tier first so a prefix
                    # already evicted from GPU is reloaded (CPU_to_GPU) instead of
                    # being shadowed by DecodeBench's synthetic fills.
                    _conns.insert(0, 
                        {
                            "kv_connector": "OffloadingConnector",
                            "kv_role": "kv_both",
                            "kv_connector_extra_config": {
                                "cpu_bytes_to_use": int(
                                    float(_hisparse_offload) * (1 << 30)
                                )
                            },
                        }
                    )
                _ktc.kv_role = "kv_both"
        _hisparse_mml = os.environ.get("VLLM_HCU_HISPARSE_MAX_MODEL_LEN")
        if _hisparse_mml:
            config.model_config.max_model_len = int(_hisparse_mml)

        resolved_config = get_hcu_config(config)
        # VllmConfig.__post_init__ calls the platform hook before returning
        # here. That hook resolves graph-affecting values (for example the
        # effective Qwen3 fusion policy and FlashAttention sub-mode). Keep its
        # serialized result authoritative instead of replacing it with the
        # pre-validation EngineArgs sidecar.
        requested = feature_config.to_dict()
        resolved = resolved_config.to_dict()
        for name, expected in requested.items():
            if name in (
                "fused_qwen3_rms_rope",
                "qwen4_exp_hc_sp",
                "k3_sp_moe",
                "k3_sp_moe_shared_replicate",
                "dp_int8_allgather",
            ) or (
                name == "hcu_flash_attn_mode" and expected is None
            ):
                continue
            if resolved[name] != expected:
                raise PatchCompatibilityError(
                    "VllmConfig did not retain normalized HCU field "
                    f"{name!r}: expected {expected!r}, got {resolved[name]!r}"
                )
        bind_hcu_eplb_config(config)
        return config

    setattr(engine_args, "_vllm_hcu_original_create_engine_config", create_engine_config)
    setattr(engine_args, "create_engine_config", hcu_create_engine_config)
    setattr(arg_utils, _MARKER, True)
    return True


def _run_bridge_patch(module: ModuleType, registry: PatchRegistry) -> bool:
    """Apply at the AsyncEngineArgs decorator boundary and verify the marker."""

    def install_and_verify() -> bool:
        result = apply_to_module(module)
        if not getattr(module, _MARKER, False):
            raise PatchCompatibilityError(
                f"required HCU patch {PATCH_ID!r} did not install its target marker"
            )
        return result

    applied = run_patch(
        PATCH_ID,
        TARGETS,
        install_and_verify,
        registry=registry,
    )
    if not getattr(module, _MARKER, False):
        raise PatchCompatibilityError(
            f"required HCU patch {PATCH_ID!r} did not install its target marker"
        )
    return applied is not None


def arm_partial_import_bridge(
    module: ModuleType | None = None,
    *,
    registry: PatchRegistry = PATCH_REGISTRY,
) -> bool:
    """Bridge recursive platform discovery inside ``vllm.engine.arg_utils``.

    vLLM imports ``current_platform`` before defining ``EngineArgs``.  When
    platform discovery recursively installs HCU from that import, the normal
    exact post-import callback correctly remains armed, but there may be no
    later plugin boundary before a caller constructs ``EngineArgs``.  For this
    one exact audited target module, temporarily wrap its already-imported ``dataclass``
    global.  The wrapper applies the public patch transaction after
    ``AsyncEngineArgs`` has been decorated (so both generated constructors
    exist) and before the import statement publishes the completed module.

    No global import or dataclasses state is changed.  The module global is
    restored to the official decorator before control returns from the final
    class decorator, including on a latched compatibility failure.
    """

    if module is None:
        candidate = sys.modules.get(TARGET_MODULE)
        if candidate is None:
            return False
        if not isinstance(candidate, ModuleType):
            raise PatchCompatibilityError(
                f"required HCU patch expected module {TARGET_MODULE!r}, "
                f"got {type(candidate).__name__}"
            )
        module = candidate
    module = load_exact_module(TARGET_MODULE, module)

    engine_args = getattr(module, "EngineArgs", None)
    async_engine_args = getattr(module, "AsyncEngineArgs", None)
    if isinstance(engine_args, type) and isinstance(async_engine_args, type):
        current_dataclass = getattr(module, "dataclass", None)
        original = getattr(current_dataclass, _DATACLASS_BRIDGE_MARKER, None)
        if original is not None:
            setattr(module, "dataclass", original)
        return _run_bridge_patch(module, registry)

    spec = getattr(module, "__spec__", None)
    if not bool(getattr(spec, "_initializing", False)):
        error = PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE!r} is only partially "
            "defined after module initialization completed"
        )

        def fail_incomplete_target() -> None:
            raise error

        run_patch(PATCH_ID, TARGETS, fail_incomplete_target, registry=registry)
        raise AssertionError("run_patch must propagate the compatibility error")

    current_dataclass = getattr(module, "dataclass", None)
    previous_original = getattr(current_dataclass, _DATACLASS_BRIDGE_MARKER, None)
    if previous_original is not None:
        # A recursive platform/general-plugin entry has already armed this
        # exact module object.  Keep the first bridge and its captured official
        # decorator authoritative.
        return False
    if current_dataclass is not official_dataclass:
        error = PatchCompatibilityError(
            f"required HCU patch target {TARGET_MODULE}.dataclass does not "
            "reference the official dataclasses.dataclass decorator"
        )

        def fail_unexpected_decorator() -> None:
            raise error

        run_patch(PATCH_ID, TARGETS, fail_unexpected_decorator, registry=registry)
        raise AssertionError("run_patch must propagate the compatibility error")

    original_dataclass = current_dataclass

    def after_dataclass(candidate: type) -> type:
        if (
            not isinstance(candidate, type)
            or candidate.__module__ != TARGET_MODULE
            or candidate.__name__ != "AsyncEngineArgs"
        ):
            return candidate

        previous_async = module.__dict__.get("AsyncEngineArgs", _MISSING)
        module.AsyncEngineArgs = candidate
        try:
            _run_bridge_patch(module, registry)
        finally:
            # The wrapper is deliberately one-shot and exact.  Restore the
            # official module global even when application fails and latches.
            module.dataclass = original_dataclass
            if previous_async is _MISSING:
                module.__dict__.pop("AsyncEngineArgs", None)
            else:
                module.AsyncEngineArgs = previous_async
        return candidate

    @functools.wraps(original_dataclass)
    def hcu_dataclass(cls=None, /, **kwargs):
        if cls is not None:
            return after_dataclass(original_dataclass(cls, **kwargs))

        decorator = original_dataclass(**kwargs)

        @functools.wraps(decorator)
        def decorate(candidate):
            return after_dataclass(decorator(candidate))

        return decorate

    setattr(hcu_dataclass, _DATACLASS_BRIDGE_MARKER, original_dataclass)
    module.dataclass = hcu_dataclass
    return True


def apply(module: ModuleType | None = None) -> bool:
    arg_utils = load_exact_module(TARGET_MODULE, module)
    return apply_once(
        patch_id=PATCH_ID,
        targets=TARGETS,
        marker_owner=arg_utils,
        marker=_MARKER,
        callback=lambda: apply_to_module(arg_utils),
    )


__all__ = [
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "apply",
    "apply_to_module",
    "arm_partial_import_bridge",
]
