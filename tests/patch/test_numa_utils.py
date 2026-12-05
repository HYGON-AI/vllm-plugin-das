# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Explicit CPU binding for uni, and unchanged multiprocess NUMA behavior."""

from __future__ import annotations

import inspect
from types import ModuleType, SimpleNamespace

import pytest
from vllm.utils import numa_utils
from vllm_hcu.patch.platform.core_fix import patch_numa_utils
from vllm_hcu.patch.platform.core_fix._common import PatchCompatibilityError


def _config(*, backend="uni", nodes=(0,), cpus=None, dp_rank=0, tp=1):
    return SimpleNamespace(
        distributed_executor_backend=backend,
        data_parallel_backend="mp",
        nnodes_within_dp=1,
        data_parallel_rank_local=dp_rank,
        data_parallel_index=0,
        pipeline_parallel_size=1,
        tensor_parallel_size=tp,
        numa_bind_nodes=list(nodes),
        numa_bind_cpus=None if cpus is None else list(cpus),
    )


@pytest.fixture
def target(monkeypatch):
    # Reuse the installed target's real rank/list validation while keeping
    # mutation and idempotence markers isolated from other patch tests.
    monkeypatch.setattr(numa_utils, "_maybe_get_pct_cpu_binding", lambda nodes: None)
    module = ModuleType(patch_numa_utils.TARGET_MODULE)
    module.__dict__.update(vars(numa_utils))
    module.__dict__.pop("_vllm_hcu_numa_uni_cpu_binding_applied", None)
    return module


@pytest.mark.parametrize(
    ("nodes", "cpus", "rank", "expected"),
    [
        ((0,), ("0-1",), 0, "--physcpubind=0-1 --membind=0"),
        ((1,), ("96,98,100-103",), 0, "--physcpubind=96,98,100-103 --membind=1"),
        ((0, 1), ("0-1", "96-97"), 1, "--physcpubind=96-97 --membind=1"),
    ],
)
def test_uni_explicit_cpu_list(target, nodes, cpus, rank, expected):
    patch_numa_utils.apply_to_module(target)
    config = _config(nodes=nodes, cpus=cpus, dp_rank=rank)
    assert target._get_numactl_enginecore_args(config, 0) == expected


def test_uni_explicit_dp_rank_overrides_config(target):
    patch_numa_utils.apply_to_module(target)
    config = _config(nodes=(0, 1), cpus=("0-1", "96-97"))
    assert target._get_numactl_enginecore_args(config, 0, dp_local_rank=1) == (
        "--physcpubind=96-97 --membind=1"
    )


def test_uni_without_cpu_list_preserves_node_binding(target):
    patch_numa_utils.apply_to_module(target)
    assert target._get_numactl_enginecore_args(_config(), 0) == (
        "--cpunodebind=0 --membind=0"
    )


@pytest.mark.parametrize("backend", ["mp", "ray", "external_launcher"])
def test_multiprocess_enginecore_keeps_worker_cpu_superset(target, backend):
    config = _config(
        backend=backend,
        nodes=(0, 0, 1, 1),
        cpus=("0-1", "2-3", "96-97", "98-99"),
        tp=4,
    )
    before = target._get_numactl_enginecore_args(config, 0)
    patch_numa_utils.apply_to_module(target)
    assert target._get_numactl_enginecore_args(config, 0) == before
    assert before == "--cpunodebind=0,1 --membind=0,1"


def test_worker_per_rank_binding_is_unchanged(target):
    original = target._get_numactl_worker_args
    patch_numa_utils.apply_to_module(target)
    assert target._get_numactl_worker_args is original
    config = _config(
        backend="mp",
        nodes=(0, 0, 1, 1),
        cpus=("0-1", "2-3", "96-97", "98-99"),
        tp=4,
    )
    assert target._get_numactl_worker_args(config, 2) == (
        "--physcpubind=96-97 --membind=1"
    )


def test_missing_per_gpu_cpu_list_is_rejected(target):
    patch_numa_utils.apply_to_module(target)
    with pytest.raises(ValueError, match="numa_bind_cpus size"):
        target._get_numactl_enginecore_args(
            _config(nodes=(0, 1), cpus=("0-1",), dp_rank=1), 0
        )


def test_repeated_application_keeps_one_wrapper_and_signature(target):
    signature = inspect.signature(target._get_numactl_enginecore_args)
    assert patch_numa_utils.apply_to_module(target) is True
    wrapped = target._get_numactl_enginecore_args
    assert patch_numa_utils.apply_to_module(target) is False
    assert target._get_numactl_enginecore_args is wrapped
    assert inspect.signature(wrapped) == signature


def test_incompatible_helper_fails_before_target_mutation(target):
    original = target._get_numactl_enginecore_args
    target._get_gpu_index = lambda config: 0
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_numa_utils.apply_to_module(target)
    assert target._get_numactl_enginecore_args is original


def test_wrong_module_is_rejected():
    with pytest.raises(PatchCompatibilityError, match="expected module"):
        patch_numa_utils.apply_to_module(ModuleType("wrong.module"))
