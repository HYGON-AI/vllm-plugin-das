# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Expose the ported HiSparse pieces to the wheel without editing wheel files.

Why
---
The HiSparse port lives in ``vllm_hcu.hisparse`` and must reach engine code that
imports from the wheel (``vllm.v1.kv_cache_interface``,
``vllm.v1.kv_cache_layout``, ``KVConnectorFactory``).  Upstream solves this by
adding the classes to the wheel itself (see vLLM PR #67262, Kimi-K3.1 hybrid
KDA+DSA layout support); this plugin keeps the wheel untouched and injects the
same symbols at import time instead.

What
----
* ``inject_kv_cache_interface``: add the HiSparse enums/page-specs/group classes
  that the 0.28.1 wheel lacks (``SparseCacheRole``, ``KVCacheGroupRole``,
  ``HiSparsePageSpec``, ``HiSparseHotPageSpec``, ``KVCacheLayerConfig``,
  ``KVCacheGroup``) from :mod:`vllm_hcu.hisparse.kv_cache_compat`.  Existing
  wheel symbols are never overwritten.
* ``inject_kv_cache_layout``: if the wheel has no ``vllm.v1.kv_cache_layout``
  module at all, register the vendored ``KVCacheLayout`` as that module; if the
  wheel has one, leave it alone (a missing ``BLHNC`` member is reported, not
  patched over, because Enum members cannot be extended safely).
* ``register_connector``: register
  ``HiSparseConnector`` in ``KVConnectorFactory`` pointing at
  ``vllm_hcu.hisparse.connector_meta``, so an explicit
  ``--kv-transfer-config {"kv_connector": "HiSparseConnector", ...}`` is the
  only switch: no environment variable is involved.

Everything is idempotent and guarded by a module marker; the dispatcher arms it
through ``core_fix._ORDERED_ADAPTERS`` like the other platform patches.
"""

from __future__ import annotations

import os
import sys
from types import ModuleType
from typing import Any

from ._common import load_exact_module

TARGET_MODULE = "vllm.v1.kv_cache_interface"
PATCH_ID = "platform.core_fix.hisparse_wheel_bridge"
TARGETS = (
    f"{TARGET_MODULE}",
    "vllm.v1.kv_cache_layout",
    "vllm.distributed.kv_transfer.kv_connector.factory",
)
_MARKER = "_vllm_hcu_hisparse_wheel_bridge_applied"
FACTORY_MODULE = "vllm.distributed.kv_transfer.kv_connector.factory"
FACTORY_PATCH_ID = "platform.core_fix.hisparse_connector_registration"
_CONNECTOR_NAME = "HiSparseConnector"
_CONNECTOR_MODULE = "vllm_hcu.hisparse.connector_meta"
_CONNECTOR_CLASS = "HiSparseConnector"

#: Symbols the wheel is missing for the HiSparse port (probed 0.28.1).
INJECTED_INTERFACE_SYMBOLS = (
    "SparseCacheRole",
    "KVCacheGroupRole",
    "HiSparsePageSpec",
    "HiSparseHotPageSpec",
    "KVCacheLayerConfig",
    "KVCacheGroup",
)


def _env_enabled() -> bool:
    """Deprecated: the connector is enabled by --kv-transfer-config alone."""
    return True


def inject_kv_cache_interface(module: ModuleType) -> list[str]:
    """Add the missing HiSparse symbols to the wheel interface module."""
    from vllm_hcu.hisparse import kv_cache_compat

    injected: list[str] = []
    for name in INJECTED_INTERFACE_SYMBOLS:
        if hasattr(module, name):
            continue
        value = getattr(kv_cache_compat, name, None)
        if value is None:  # pragma: no cover - compat drift guard
            raise RuntimeError(
                f"kv_cache_compat is missing {name}; the HiSparse bridge cannot "
                "expose it to the wheel"
            )
        setattr(module, name, value)
        injected.append(name)
    return injected


def inject_kv_cache_layout() -> str:
    """Provide ``vllm.v1.kv_cache_layout`` when the wheel lacks the module."""
    from vllm_hcu.hisparse import kv_cache_compat

    existing = sys.modules.get("vllm.v1.kv_cache_layout")
    if existing is not None:
        if not hasattr(existing, "KVCacheLayout"):
            existing.KVCacheLayout = kv_cache_compat.KVCacheLayout  # type: ignore[attr-defined]
            return "added-to-existing-module"
        if not hasattr(existing.KVCacheLayout, "BLHNC"):
            # Enum members cannot be added safely; report instead of guessing.
            return "existing-without-BLHNC"
        return "existing-complete"
    try:
        import vllm.v1.kv_cache_layout  # type: ignore  # noqa: F401

        return "imported"
    except Exception:
        pass
    module = ModuleType("vllm.v1.kv_cache_layout")
    module.KVCacheLayout = kv_cache_compat.KVCacheLayout  # type: ignore[attr-defined]
    sys.modules["vllm.v1.kv_cache_layout"] = module
    try:
        import vllm.v1  # type: ignore

        setattr(vllm.v1, "kv_cache_layout", module)
    except Exception:  # pragma: no cover - best effort attribute wiring
        pass
    return "registered"


def register_connector(*, force: bool = False) -> bool:
    """Register the plugin HiSparse connector in the wheel factory.

    Returns True when this call performed the registration.  No-op when the env
    gate is off (unless *force*), when the name is already registered, or when
    the wheel factory is unavailable.
    """
    del force  # connector selection is --kv-transfer-config itself
    try:
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )
    except Exception:  # pragma: no cover - wheel without connector framework
        return False
    registry = getattr(KVConnectorFactory, "_registry", None)
    if registry is None:  # pragma: no cover - API drift guard
        return False
    if _CONNECTOR_NAME in registry:
        return False
    KVConnectorFactory.register_connector(
        _CONNECTOR_NAME, _CONNECTOR_MODULE, _CONNECTOR_CLASS
    )
    return True


def _on_factory_import(module: ModuleType) -> bool:
    """Register the plugin connector once the wheel factory module is loaded."""
    del module
    return register_connector(force=True)


def arm_factory_callback(coordinator: Any) -> Any:
    """Arm connector registration on the connector-factory import boundary.

    Registering eagerly from platform activation re-enters partially initialised
    vllm modules (the connector factory imports config, which imports the
    platform plugin).  Hooking the factory's own import is the supported order:
    the registry is populated before ``create_connector`` resolves a name.
    """
    return coordinator.register_callback(
        FACTORY_PATCH_ID,
        FACTORY_MODULE,
        _on_factory_import,
        targets=(FACTORY_MODULE,),
    )


def apply_to_module(module: ModuleType | None = None) -> bool:
    """Arm the bridge on the wheel KV-cache interface module (idempotent)."""
    target = load_exact_module(TARGET_MODULE, module)
    if getattr(target, _MARKER, False):
        return False
    injected = inject_kv_cache_interface(target)
    layout_state = inject_kv_cache_layout()
    setattr(target, _MARKER, True)
    setattr(
        target,
        "_vllm_hcu_hisparse_bridge_state",
        {"injected": injected, "layout": layout_state},
    )
    register_connector()
    # Opt-in plugin-only sparse gather: compacts the sparse-MLA kernel's KV
    # argument from the step's top-k indices (and host-resident rows when a
    # residency source is wired later). Off unless VLLM_HCU_HISPARSE_GATHER=1.
    try:
        from vllm_hcu.hisparse import sparse_gather

        sparse_gather.install_from_env()
    except Exception:  # pragma: no cover - optional path
        pass
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(module)


__all__ = [
    "FACTORY_MODULE",
    "FACTORY_PATCH_ID",
    "arm_factory_callback",
    "PATCH_ID",
    "TARGET_MODULE",
    "TARGETS",
    "INJECTED_INTERFACE_SYMBOLS",
    "inject_kv_cache_interface",
    "inject_kv_cache_layout",
    "register_connector",
    "apply_to_module",
    "apply",
]
