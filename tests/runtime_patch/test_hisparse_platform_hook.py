# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Platform hook wiring for HiSparse (CPU-only test).

``HCUPlatform.get_hisparse_backend_cls`` must
  * return None when the wheel lacks the upstream HiSparse core pieces
    (HiSparseHotManager / HiSparseMLAIndexGroup) so vLLM reports an
    unsupported platform instead of failing inside the connector, and
  * return the plugin backend qualname once those pieces exist.
"""

from __future__ import annotations

import pytest

from vllm_hcu.hisparse import compat


def _platform_cls():
    from vllm_hcu.platforms.hcu import HCUPlatform

    return HCUPlatform


def test_hook_exists():
    cls = _platform_cls()
    assert hasattr(cls, "get_hisparse_backend_cls")


def test_returns_none_without_upstream_core(monkeypatch):
    cls = _platform_cls()
    monkeypatch.setattr(compat, "hi_sparse_hot_manager_cls", lambda: None)
    monkeypatch.setattr(compat, "hi_sparse_mla_index_group_cls", lambda: object)
    assert cls.get_hisparse_backend_cls() is None


def test_returns_qualname_when_core_present(monkeypatch):
    cls = _platform_cls()
    monkeypatch.setattr(compat, "hi_sparse_hot_manager_cls", lambda: object)
    monkeypatch.setattr(compat, "hi_sparse_mla_index_group_cls", lambda: object)
    qualname = cls.get_hisparse_backend_cls()
    assert qualname == "vllm_hcu.hisparse.backend.HCUHiSparseBackend"


def test_qualname_resolves_to_the_backend_class(monkeypatch):
    from vllm.utils.import_utils import resolve_obj_by_qualname

    cls = _platform_cls()
    monkeypatch.setattr(compat, "hi_sparse_hot_manager_cls", lambda: object)
    monkeypatch.setattr(compat, "hi_sparse_mla_index_group_cls", lambda: object)
    backend_cls = resolve_obj_by_qualname(cls.get_hisparse_backend_cls())
    assert backend_cls.__name__ == "HCUHiSparseBackend"
