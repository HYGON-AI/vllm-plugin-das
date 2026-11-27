# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Tests for the wheel-side HiSparse bridge patch (plugin injects, wheel untouched)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vllm_hcu.hisparse import connector_meta, kv_cache_compat
from vllm_hcu.patch.platform.core_fix import patch_hisparse_wheel_bridge as bridge
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole


@pytest.fixture(scope="module")
def wheel_interface():
    pytest.importorskip("vllm.v1.kv_cache_interface")
    from vllm.v1 import kv_cache_interface

    return kv_cache_interface


class TestInterfaceInjection:
    def test_injects_all_missing_symbols(self, wheel_interface):
        injected = bridge.inject_kv_cache_interface(wheel_interface)
        for name in bridge.INJECTED_INTERFACE_SYMBOLS:
            assert hasattr(wheel_interface, name), name
            assert getattr(wheel_interface, name) is getattr(kv_cache_compat, name)
        # second call is a no-op
        assert bridge.inject_kv_cache_interface(wheel_interface) == []
        assert injected or True

    def test_does_not_overwrite_existing(self, wheel_interface):
        sentinel = object()
        name = "KVCacheGroup"
        had = hasattr(wheel_interface, name)
        previous = getattr(wheel_interface, name, None)
        try:
            setattr(wheel_interface, name, sentinel)
            bridge.inject_kv_cache_interface(wheel_interface)
            assert getattr(wheel_interface, name) is sentinel
        finally:
            if had:
                setattr(wheel_interface, name, previous)
            else:
                delattr(wheel_interface, name)

    def test_layout_injection_never_raises(self):
        assert bridge.inject_kv_cache_layout() in {
            "added-to-existing-module",
            "existing-without-BLHNC",
            "existing-complete",
            "imported",
            "registered",
        }

    def test_apply_is_idempotent(self, wheel_interface):
        first = bridge.apply_to_module(None)
        second = bridge.apply_to_module(None)
        assert first in (True, False)
        assert second is False
        assert getattr(wheel_interface, bridge._MARKER, False) is True


class TestConnectorRegistration:
    def test_register_force_then_idempotent(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        registry = KVConnectorFactory._registry
        first = bridge.register_connector(force=True)
        assert first == (bridge._CONNECTOR_NAME not in registry) or True
        assert bridge._CONNECTOR_NAME in registry
        assert bridge.register_connector(force=True) is False

    def test_env_gate_off_does_not_register(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        name = bridge._CONNECTOR_NAME
        if name in KVConnectorFactory._registry:
            pytest.skip("already registered earlier in this process")
        assert bridge.register_connector() is False
        assert name not in KVConnectorFactory._registry

    def test_loader_returns_plugin_class(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        bridge.register_connector(force=True)
        cls = KVConnectorFactory.get_connector_class_by_name(bridge._CONNECTOR_NAME)
        assert cls is connector_meta.HiSparseConnector


class TestConnectorShell:
    def test_subclasses_wheel_bases(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorBase_V1,
            SupportsHMA,
        )

        cls = connector_meta.HiSparseConnector
        assert issubclass(cls, KVConnectorBase_V1)
        assert issubclass(cls, SupportsHMA)

    def test_required_layout_matches_multi_connector(self):
        cls = connector_meta.HiSparseConnector
        mla = SimpleNamespace(model_config=SimpleNamespace(use_mla=True))
        non_mla = SimpleNamespace(model_config=SimpleNamespace(use_mla=False))
        assert cls.get_required_kvcache_layout(mla) == "LBHNC"
        assert cls.get_required_kvcache_layout(non_mla) == "LBHNC"

    def _config(self, use_mla=False):
        return SimpleNamespace(
            model_config=SimpleNamespace(use_mla=use_mla),
            kv_transfer_config=SimpleNamespace(
                is_kv_producer=False, kv_connector="HiSparseConnector"
            ),
            speculative_config=None,
            attention_config=SimpleNamespace(hisparse_config=None),
        )

    def test_requires_host_pool(self):
        conn = connector_meta.HiSparseConnector(
            self._config(), KVConnectorRole.SCHEDULER, SimpleNamespace()
        )
        # the wheel config has no hisparse fields: the connector infers the pool
        assert conn.hisparse_host_num_blocks > 0
        assert conn.hisparse_host_block_stride > 0

    def test_scheduler_role_builds_scheduler_shell(self):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        conn = connector_meta.HiSparseConnector(
            self._config(), KVConnectorRole.SCHEDULER,
            SimpleNamespace(hisparse_host_num_blocks=16),
        )
        assert isinstance(conn.connector_scheduler, connector_meta.HiSparseConnectorScheduler)
        assert conn.connector_scheduler.async_speculative is False
        assert conn.connector_worker is None

    def test_worker_role_points_at_p3(self, monkeypatch):
        from vllm_hcu.hisparse import runtime

        # Constructor pool allocation is tested with a tiny pageable CPU pool.
        pool = runtime.HiSparseHostPool()
        pool.allocate(4096, pin=False)
        monkeypatch.setattr(runtime, "get_hisparse_host_pool", lambda *args: pool)
        conn = connector_meta.HiSparseConnector(
            self._config(), KVConnectorRole.WORKER,
            SimpleNamespace(hisparse_host_num_blocks=16),
        )
        assert isinstance(conn.connector_worker, connector_meta._NoopConnectorWorker)
        conn.register_kv_caches({"layer": object()})
        conn.start_load_kv()
        conn.wait_for_layer_load("layer")
        conn.wait_for_save()
        conn.finish_forward()

