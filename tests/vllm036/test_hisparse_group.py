# SPDX-License-Identifier: Apache-2.0
"""Core owner and ABI boundaries for HiSparse resident KV selection."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.hisparse import runtime as core

from hcu_vllm_das.attention import hisparse_group as bridge
from hcu_vllm_das.attention import qwen4_hisparse as provider


@pytest.fixture
def wide(monkeypatch):
    cfg = NS()
    config = core.ResolvedHiSparseConfig(2051, 10255, 8204)
    device = torch.device("cuda:0")
    selector = Mock(return_value=(Mock(), Mock()))
    guard = Mock(side_effect=ValueError("requires more shared memory per block"))
    monkeypatch.setattr(core, "_check_residency_shared_memory", guard)
    monkeypatch.setattr(core.ResolvedHiSparseConfig, "from_vllm_config",
                        Mock(return_value=config))
    monkeypatch.setattr(bridge, "optional_custom_ops_allowed", lambda: True)
    monkeypatch.setattr(provider, "select_hisparse_ops", selector)
    backend = NS(create_cache_ops=Mock(return_value=Mock()))
    runtime = NS(device=device, hot_buffer_stride=10255, max_union_rows=8204,
                 cache_ops=None, backend=backend, max_swap_rows=4)
    group = Mock()
    group.cache.return_value = NS(runtime=runtime)

    def call(factory):
        return bridge.build_index_group(factory, cfg, 2051, device=device)

    return NS(config=config, device=device, selector=selector, guard=guard, backend=backend,
              runtime=runtime, group=group, call=call)


def test_core_result_never_loads_private(wide):
    assert wide.call(Mock(return_value=wide.group)) is wide.group
    wide.selector.assert_not_called()
    assert wide.runtime.backend is wide.backend


@pytest.mark.parametrize("message,enabled", [("invalid device", True),
                                             ("shared memory per block", False)])
def test_unrelated_error_and_disabled_fail_closed(wide, monkeypatch, message, enabled):
    monkeypatch.setattr(bridge, "optional_custom_ops_allowed", lambda: enabled)
    with pytest.raises(ValueError, match=message):
        wide.call(Mock(side_effect=ValueError(message)))
    wide.selector.assert_not_called()
    assert core._check_residency_shared_memory is wide.guard


def test_missing_provider_preserves_core_guard(wide):
    wide.selector.side_effect = RuntimeError("missing native extension")
    with pytest.raises(RuntimeError, match="missing native extension"):
        wide.call(wide.guard)
    assert core._check_residency_shared_memory is wide.guard


def test_construction_guard_is_once_and_scoped(wide):
    def build(cfg, device):
        check = core._check_residency_shared_memory
        if check is not wide.guard:
            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(ValueError, match="shared memory"):
                    pool.submit(check, device, wide.config).result()
            with pytest.raises(ValueError, match="shared memory"):
                check(torch.device("cuda:1"), wide.config)
            with pytest.raises(ValueError, match="shared memory"):
                check(device, core.ResolvedHiSparseConfig(2051, 10256, 8204))
        check(device, wide.config)
        with pytest.raises(ValueError, match="shared memory"):
            check(device, wide.config)
        return wide.group

    assert wide.call(build) is wide.group
    wide.selector.assert_called_once_with(wide.device, 10255, 2051, 4)
    assert core._check_residency_shared_memory is wide.guard
    assert wide.runtime.backend is not wide.backend
    wide.runtime.device = torch.device("cpu")
    ops = wide.runtime.backend.create_cache_ops(wide.runtime)
    original = wide.backend.create_cache_ops.return_value
    assert ops.hisparse_invalidate_written_slots is original.hisparse_invalidate_written_slots
    assert ops.hisparse_gather_plan is original.hisparse_gather_plan
    assert ops.hisparse_gather_compact is wide.selector.return_value[1]


def test_error_after_admission_restores_guard(wide):
    def fail(cfg, device):
        core._check_residency_shared_memory(device, wide.config)
        raise RuntimeError("allocation failed")

    with pytest.raises(RuntimeError, match="allocation failed"):
        wide.call(fail)
    assert core._check_residency_shared_memory is wide.guard
    assert wide.runtime.backend is wide.backend


@pytest.mark.parametrize("valid", [0, 2, 4])
def test_private_padding_preserves_source_ids_and_core_abi(valid):
    resolve = Mock()
    rt = NS(device="cpu", max_swap_rows=4)
    ops = bridge._WideCacheOps(Mock(), resolve, Mock(), rt)
    ids = torch.tensor([0, 1, 1, 1], dtype=torch.int32)
    original = ids.clone()
    args = [object() for _ in range(22)]
    args[13] = ids
    ops.hisparse_resolve_residency(*args, torch.tensor([valid], dtype=torch.int32))
    called = resolve.call_args
    assert called.args == tuple(args[:10])
    assert called.kwargs["request_ids"].tolist() == original[:valid].tolist() + [-1] * (4 - valid)
    assert torch.equal(ids, original)
    assert called.kwargs["host_block_table"] is args[14]
    assert called.kwargs["device_block_table"] is args[20]
    assert called.kwargs["valid_counts"] is args[16]
    assert called.kwargs["swap_counts"] is args[19]
