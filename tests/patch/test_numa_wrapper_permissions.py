# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Executable NUMA wrappers without modifying installed vLLM files."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import inspect
import multiprocessing.spawn
from pathlib import Path
import subprocess
from types import FunctionType, ModuleType, SimpleNamespace

import pytest
from vllm.utils import numa_utils
from vllm_hcu.patch.platform.core_fix import _ORDERED_ADAPTERS
from vllm_hcu.patch.platform.core_fix import patch_numa_wrapper
from vllm_hcu.patch.platform.core_fix._common import PatchCompatibilityError


@pytest.fixture
def target():
    module = ModuleType("vllm.utils.numa_utils")
    module.__dict__.update(vars(numa_utils))
    for key in tuple(vars(module)):
        if key.startswith("_vllm_hcu_numa_"):
            delattr(module, key)
    module.envs = SimpleNamespace(VLLM_WORKER_MULTIPROC_METHOD="spawn")
    setter = numa_utils._mp_set_executable.__wrapped__
    module._mp_set_executable = contextmanager(
        FunctionType(
            setter.__code__, vars(module), setter.__name__, setter.__defaults__
        )
    )
    return module


def apply_numa_callbacks(target):
    for adapter in _ORDERED_ADAPTERS:
        if adapter.TARGET_MODULE == target.__name__:
            adapter.apply_to_module(target)


def executable_during_launch(target, source, debug_str="original"):
    with target._mp_set_executable(str(source), debug_str):
        return os.fsdecode(multiprocessing.spawn.get_executable())


@pytest.mark.parametrize("mode", [0o644, 0o444])
def test_nonexecutable_wrapper_runs_without_changing_installation(
    target, tmp_path, monkeypatch, mode
):
    source = tmp_path / "numa_wrapper.sh"
    data = Path(numa_utils.__file__).with_name("numa_wrapper.sh").read_bytes()
    source.write_bytes(data)
    source.chmod(mode)
    chmod = Path.chmod

    def installation_is_readonly(path, permissions, **kwargs):
        if path == source:
            raise PermissionError("read-only installation")
        return chmod(path, permissions, **kwargs)

    monkeypatch.setattr(Path, "chmod", installation_is_readonly)
    target._get_numactl_executable = lambda: (str(source), "original")
    apply_numa_callbacks(target)
    executable = executable_during_launch(target, source)
    env = os.environ.copy()
    env.pop("_VLLM_INTERNAL_NUMACTL_ARGS", None)
    result = subprocess.run(
        [executable], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "_VLLM_INTERNAL_NUMACTL_ARGS is not set" in result.stderr
    staged = Path(executable)
    assert staged != source
    assert staged.read_bytes() == data
    assert staged.stat().st_mode & 0o777 == 0o700
    assert staged.parent.stat().st_mode & 0o777 == 0o700
    assert source.stat().st_mode & 0o777 == mode
    assert source.read_bytes() == data


def test_executable_wrapper_preserves_original_result(target, tmp_path, monkeypatch):
    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o755)
    expected = (str(source), "original debug string")
    target._get_numactl_executable = lambda: expected
    apply_numa_callbacks(target)
    import tempfile

    def forbidden(**kwargs):
        raise AssertionError("A healthy installation must not allocate a wrapper")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", forbidden)
    assert target._get_numactl_executable() == expected
    assert executable_during_launch(target, source, expected[1]) == str(source)


def test_missing_numactl_error_is_preserved(target):
    def missing():
        raise RuntimeError("numactl is required")

    target._get_numactl_executable = missing
    apply_numa_callbacks(target)
    assert target._get_numactl_executable is missing
    with pytest.raises(RuntimeError, match="numactl is required"):
        target._get_numactl_executable()


def test_concurrent_calls_reuse_a_live_private_wrapper(target, tmp_path):
    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o644)
    target._get_numactl_executable = lambda: (str(source), "original")
    apply_numa_callbacks(target)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(
            pool.map(
                lambda _: patch_numa_wrapper._executable_copy(str(source)), range(32)
            )
        )
    assert len(set(paths)) == 1
    assert paths[0] != str(source)
    assert subprocess.run([paths[0]], check=False).returncode == 0


def test_wrapper_adapter_is_idempotent(target):
    signature = inspect.signature(target._mp_set_executable)
    assert patch_numa_wrapper.apply_to_module(target) is True
    wrapped = target._mp_set_executable
    assert patch_numa_wrapper.apply_to_module(target) is False
    assert target._mp_set_executable is wrapped
    assert inspect.signature(wrapped) == signature


def test_incompatible_setter_is_rejected_before_mutation(target):
    target._mp_set_executable = lambda unexpected: unexpected
    original = target._mp_set_executable
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_numa_wrapper.apply_to_module(target)
    assert target._mp_set_executable is original


def test_noexec_staging_fails_clearly_and_removes_partial_copy(
    target, tmp_path, monkeypatch
):
    import tempfile

    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o644)
    target._get_numactl_executable = lambda: (str(source), "original")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "access", lambda *args: False)
    apply_numa_callbacks(target)
    with pytest.raises(RuntimeError, match="set TMPDIR"):
        executable_during_launch(target, source)
    assert list(tmp_path.iterdir()) == [source]


def test_no_binding_fallback_does_not_require_executable_staging(
    target, tmp_path, monkeypatch
):
    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o644)
    target._get_numactl_executable = lambda: (str(source), "original")
    target._get_numactl_worker_args = lambda config, rank, dp_rank: (
        "--physcpubind=999999 --membind=0"
    )
    probes = []

    def probe(args):
        probes.append(args)
        return args == ""

    target._probe_numactl_args = probe
    resolver = numa_utils._resolve_numactl_args
    target._resolve_numactl_args = FunctionType(
        resolver.__code__, vars(target), resolver.__name__, resolver.__defaults__
    )
    configure = numa_utils.configure_subprocess.__wrapped__
    target.configure_subprocess = contextmanager(
        FunctionType(
            configure.__code__, vars(target), configure.__name__, configure.__defaults__
        )
    )

    def noexec(source):
        raise RuntimeError("TMPDIR is noexec")

    monkeypatch.setattr(patch_numa_wrapper, "_executable_copy", noexec)
    apply_numa_callbacks(target)
    config = SimpleNamespace(parallel_config=SimpleNamespace(numa_bind=True))
    with target.configure_subprocess(config, 0):
        pass
    assert probes == [
        "--physcpubind=999999 --membind=0",
        "--physcpubind=999999",
        "",
    ]


@pytest.mark.parametrize("method", ["fork", "forkserver"])
def test_nonspawn_method_does_not_stage_unused_wrapper(
    target, tmp_path, monkeypatch, method
):
    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o644)
    target.envs.VLLM_WORKER_MULTIPROC_METHOD = method

    def noexec(source):
        raise RuntimeError("TMPDIR is noexec")

    monkeypatch.setattr(patch_numa_wrapper, "_executable_copy", noexec)
    apply_numa_callbacks(target)
    original = os.fsdecode(multiprocessing.spawn.get_executable())
    assert executable_during_launch(target, source) == original
