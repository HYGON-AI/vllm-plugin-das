# SPDX-License-Identifier: Apache-2.0
from types import ModuleType
from unittest.mock import Mock

import pytest

from hcu_vllm_das import qwen4_new_kernels as kernels


@pytest.mark.parametrize("layout", ["hc_combine", "hc_combine_norm", "missing"])
def test_hc_resolves_module_instead_of_reexported_function(monkeypatch, layout):
    import sys

    root = "boltops.generic.triton"
    for key in ("boltops", "boltops.generic", root):
        package = ModuleType(key)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, key, package)
    package.hc_combine_norm = Mock()
    for name in ("hc_combine", "hc_combine_norm"):
        monkeypatch.delitem(sys.modules, f"{root}.{name}", raising=False)
    expected = None
    if layout != "missing":
        expected = ModuleType(f"{root}.{layout}")
        expected._hc_combine_norm_row_split = Mock()
        monkeypatch.setitem(sys.modules, expected.__name__, expected)
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS", "1")
    load = kernels._load_boltops_hc_combine_norm.__wrapped__
    assert load() is expected
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS", "0")
    assert load() is None


def test_hc_missing_internal_dependency_does_not_try_stale_module(monkeypatch):
    load = Mock(side_effect=ModuleNotFoundError(name="triton"))
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS", "1")
    monkeypatch.setattr(kernels, "import_module", load)
    assert kernels._load_boltops_hc_combine_norm.__wrapped__() is None
    load.assert_called_once()


def test_hc_norm_compile_key_tracks_provider_and_threshold(monkeypatch):
    from types import SimpleNamespace

    from vllm import envs
    from vllm.compilation.caching import aot_compile_hash_factors

    config = SimpleNamespace(compute_hash=lambda: "same-model")
    monkeypatch.setattr(envs, "environment_variables", dict(envs.environment_variables))
    monkeypatch.setattr(envs, "VLLM_USE_MEGA_AOT_ARTIFACT", False)
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS_MIN_ROWS", "320")
    monkeypatch.setattr(kernels, "_load_boltops_hc_combine_norm", lambda: None)
    assert kernels._resolve_hc_norm() is None
    core = aot_compile_hash_factors(config)
    mod = ModuleType("boltops.generic.triton.hc_combine")
    monkeypatch.setattr(kernels, "_load_boltops_hc_combine_norm", lambda: mod)
    assert kernels._resolve_hc_norm() is mod
    fused = aot_compile_hash_factors(config)
    assert core != fused
    monkeypatch.setenv("VLLM_HCU_HC_COMBINE_BOLTOPS_MIN_ROWS", "512")
    assert fused != aot_compile_hash_factors(config)
    envs.environment_variables[kernels._HC_NORM_FACTOR] = lambda: None
    with pytest.raises(RuntimeError, match="another owner"):
        kernels._resolve_hc_norm()
