# SPDX-License-Identifier: Apache-2.0
"""Exercise admission on CPU and the native hook in a disposable process."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

_SOURCE = (Path(__file__).resolve().parents[2] /
           "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_host_memory.py")
_spec = importlib.util.spec_from_file_location("pcp_host_memory", _SOURCE)
memory = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(memory)


def test_automatic_reuse(monkeypatch):
    helper = Mock()
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(memory, "_arena", lambda: helper)
    assert memory.configure_worker()
    helper.enable.assert_called_once_with(True)


def test_unsupported_runtime(monkeypatch):
    build = Mock()
    monkeypatch.setattr(memory, "_arena", build)
    monkeypatch.setattr(memory, "_supported", lambda: False)
    assert not memory.configure_worker()
    build.assert_not_called()


@pytest.mark.parametrize("pcp, tp, ep, role, length", [
    (1, 1, False, None, 8192),
    (1, 2, True, "kv_consumer", 32768),
    (2, 4, False, None, 65536),
    (4, 2, False, "kv_producer", 131072),
    (8, 1, True, "kv_producer", 262144),
])
def test_model_state_hook(monkeypatch, pcp, tp, ep, role, length):
    # Load just the model state with a CPU stub for Core. No PCP runner,
    # rank, transfer connector or command-line options are required.
    package = "_hy4_test_state"
    cfg = NS(parallel_config=NS(prefill_context_parallel_size=pcp,
                                tensor_parallel_size=tp, enable_expert_parallel=ep),
             kv_transfer_config=NS(kv_role=role) if role else None,
             model_config=NS(max_model_len=length))
    configure = Mock()
    platform = Mock(return_value=True)
    parent = Mock()

    class State:
        def __init__(self, config):
            parent(config)

    for key, module in {
        "vllm.models.deepseek_v41.nvidia.model_state": NS(DeepseekV41ModelState=State),
        package: NS(__path__=[]),
        package + ".pcp_positions": NS(prepare_pcp_positions=Mock()),
        package + ".pcp_runtime": NS(check_stock_worker=Mock()),
        package + ".runtime": NS(is_hcu_platform=platform),
        package + ".pcp_host_memory": NS(configure_worker=configure),
    }.items():
        monkeypatch.setitem(sys.modules, key, module)
    spec = importlib.util.spec_from_file_location(
        package + ".model_state", _SOURCE.with_name("model_state.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HYV4FlashModelState(cfg)
    parent.assert_called_once_with(cfg)
    configure.assert_called_once_with()
    platform.return_value = False
    module.HYV4FlashModelState(cfg)
    configure.assert_called_once_with()


@pytest.mark.parametrize("error", [
    FileNotFoundError(), ImportError(), RuntimeError(),
    subprocess.CalledProcessError(1, "cc"), subprocess.TimeoutExpired("cc", 30),
])
def test_unavailable_helper(monkeypatch, error):
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(memory, "_arena", Mock(side_effect=error))
    assert not memory.configure_worker()


def test_mapped_helper_survives_busy_tempdir(monkeypatch, tmp_path):
    import errno
    import os
    import tempfile

    # Emulate a filesystem that cannot remove the directory while the .so
    # remains mapped. No C compiler or non-local filesystem is required.
    helper = Mock()
    spec = NS(loader=Mock())
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", Mock())
    monkeypatch.setattr(importlib.util, "spec_from_file_location", Mock(return_value=spec))
    monkeypatch.setattr(importlib.util, "module_from_spec", Mock(return_value=helper))
    rmdir = os.rmdir
    attempts = []

    def busy(path, *args, **kwargs):
        if Path(path).parent == tmp_path and Path(path).name.startswith("hy4-pcp-"):
            attempts.append(path)
            raise OSError(errno.ENOTEMPTY, "mapped file")
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", busy)
    memory._arena.cache_clear()
    try:
        assert memory.configure_worker()
        assert attempts
        assert memory._arena() is helper
        spec.loader.exec_module.assert_called_once_with(helper)
        helper.enable.assert_called_once_with(True)
    finally:
        memory._arena.cache_clear()


def test_native_build_failure_still_skips(monkeypatch):
    monkeypatch.setattr(memory, "_supported", lambda: True)
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=OSError("build failed")))
    memory._arena.cache_clear()
    assert not memory.configure_worker()
    assert not memory._arena.cache_info().currsize


def test_reuse_and_release_in_subprocess():
    if (not memory._supported() or not shutil.which("cc")
            or not (Path(sysconfig.get_path("include")) / "Python.h").is_file()):
        pytest.skip("requires Linux CPython 3.12, C compiler and Python headers")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())],
                   timeout=90, check=True)


def _exercise():
    from concurrent.futures import ThreadPoolExecutor
    import os
    cache = memory._arena()
    assert memory._arena() is cache

    def frames(locals_count):
        # Large local arrays induce the interpreter to allocate a new stack chunk.
        fields = ''.join(f'  x{i} = i\n' for i in range(locals_count))
        namespace = {}
        exec('def probe(i, depth):\n if i == -1:\n'+fields+
             ' return probe(i+1, depth-1) if depth else i\n', namespace)
        return namespace['probe']

    small = frames(2150)
    large = frames(4200)
    assert not cache.stats()['enabled']
    for enabled in (False, True, False, True):
        cache.enable(enabled)
        before = cache.stats()
        for i in range(6000):
            assert small(i, 0) == i
        after = cache.stats()
        assert after['slots'] <= 8
        if enabled:
            assert after['alloc32']-before['alloc32'] >= 6000
            assert after['reused']-before['reused'] >= 5999
        else:
            assert after['slots'] == 0 and after['reused'] == before['reused']

    def mixed(offset):
        for i in range(220):
            depth = (i+offset) % 15
            assert small(i, depth) == large(i, depth) == i + depth
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(mixed, range(16)))
    assert cache.stats()['slots'] <= 8
    child = os.fork()
    if child == 0:
        try:
            os._exit(0 if mixed(12) else 1)
        except BaseException:
            os._exit(1)
    assert os.waitpid(child, 0)[1] == 0
    cache.enable(False)
    assert not cache.stats()['enabled'] and cache.stats()['slots'] == 0
    print(cache.stats())


if __name__ == '__main__':
    _exercise()
