# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HiSparse local KV offload - plugin-side porting layer.

Upstream vLLM (``vllm/v1/hisparse``, ``vllm/distributed/kv_transfer/kv_connector/
v1/hisparse``) is experimental and not present in the 0.28.1 wheel this plugin
targets.  This package carries the pieces that are portable without touching the
wheel (compat shims, data classes, block pool, connector stats, platform backend
contract) and documents the remaining wheel-side work in ``MIGRATION.md``.

Imports are **lazy** on purpose: the wheel-side bridge patch injects these symbols
while ``vllm.v1.kv_cache_interface`` is still initialising, so importing modules
that themselves import engine internals at package-import time would create a
circular import (``single_type_kv_cache_manager`` -> ``kv_cache_utils`` ->
``vllm.v1.request`` -> ``vllm.v1.engine``).  ``from vllm_hcu.hisparse import X``
still works through ``__getattr__``.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY: dict[str, str] = {
    "compat": ".compat",
    "block_pool": ".block_pool",
    "types": ".types",
    "backend": ".backend",
    "stats": ".stats",
    "hot_page": ".hot_page",
    "manager_shim": ".manager_shim",
    "residency": ".residency",
    "lease": ".lease",
    "layout": ".layout",
    "binding": ".binding",
    "managers": ".managers",
    "kv_cache_compat": ".kv_cache_compat",
    "runtime": ".runtime",
    "coordinator_state": ".coordinator_state",
    "coordinator": ".coordinator",
    "residency_planner": ".residency_planner",
    "decode_step": ".decode_step",
    "index_convert": ".index_convert",
    "prefill_stage": ".prefill_stage",
    "engine_glue": ".engine_glue",
    "engine_hooks": ".engine_hooks",
    "manager_glue": ".manager_glue",
    "connector_meta": ".connector_meta",
    "worker_state": ".worker_state",
    "HiSparseBackend": ".backend",
    "HCUHiSparseBackend": ".backend",
    "get_hisparse_backend": ".backend",
    "HiSparseKVConnectorStats": ".stats",
    "HiSparsePromMetrics": ".stats",
}

__all__ = list(_LAZY)


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target, __name__)
    value = getattr(module, name, module)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
