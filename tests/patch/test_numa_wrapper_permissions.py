# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Executable NUMA wrappers without modifying installed vLLM files."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
from types import ModuleType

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
    return module


def apply_numa_callbacks(target):
    for adapter in _ORDERED_ADAPTERS:
        if adapter.TARGET_MODULE == target.__name__:
            adapter.apply_to_module(target)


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
    executable, _ = target._get_numactl_executable()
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


def test_missing_numactl_error_is_preserved(target):
    def missing():
        raise RuntimeError("numactl is required")

    target._get_numactl_executable = missing
    apply_numa_callbacks(target)
    with pytest.raises(RuntimeError, match="numactl is required"):
        target._get_numactl_executable()


def test_concurrent_calls_reuse_a_live_private_wrapper(target, tmp_path):
    source = tmp_path / "wrapper.sh"
    source.write_text("#!/bin/sh\nexit 0\n")
    source.chmod(0o644)
    target._get_numactl_executable = lambda: (str(source), "original")
    apply_numa_callbacks(target)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda _: target._get_numactl_executable()[0], range(32)))
    assert len(set(paths)) == 1
    assert paths[0] != str(source)
    assert subprocess.run([paths[0]], check=False).returncode == 0


def test_wrapper_adapter_is_idempotent(target):
    assert patch_numa_wrapper.apply_to_module(target) is True
    wrapped = target._get_numactl_executable
    assert patch_numa_wrapper.apply_to_module(target) is False
    assert target._get_numactl_executable is wrapped


def test_incompatible_getter_is_rejected_before_mutation(target):
    target._get_numactl_executable = lambda unexpected: unexpected
    original = target._get_numactl_executable
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_numa_wrapper.apply_to_module(target)
    assert target._get_numactl_executable is original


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
        target._get_numactl_executable()
    assert list(tmp_path.iterdir()) == [source]
