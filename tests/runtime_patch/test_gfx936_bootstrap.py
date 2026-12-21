# SPDX-License-Identifier: Apache-2.0
"""Process-level contracts shared by standalone and combined fusion packages."""

import sys
from functools import partial
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

import vllm_hcu
from vllm_hcu.patch import import_coordinator, runtime_state


@pytest.mark.parametrize(("master", "feature"), [("0", "1"), ("1", "0")])
def test_disabled_fusions_do_not_import_package(monkeypatch, master, feature):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSIONS", feature)
    monkeypatch.setattr(vllm_hcu.patch, "apply_platform_patches", lambda: None)
    # Even importing the optional package would fail with this sentinel.
    monkeypatch.setitem(sys.modules, "vllm_hcu.gfx936_fusions", None)
    vllm_hcu._apply_platform_preserving_role()


def test_register_installed_features_once(monkeypatch):
    from vllm_hcu import gfx936_fusions as gfx

    registry = runtime_state.PatchRegistry()
    coordinator = import_coordinator.ExactImportCoordinator(registry=registry)
    monkeypatch.setattr(import_coordinator, "IMPORT_COORDINATOR", coordinator)
    monkeypatch.setattr(runtime_state, "run_patch", partial(runtime_state.run_patch, registry=registry))
    monkeypatch.setattr(vllm_hcu.patch, "apply_platform_patches", lambda: None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSIONS", "1")
    monkeypatch.delenv("VLLM_HCU_GFX936_FUSION_AUDIT", raising=False)
    calls = []

    def stub(name):
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None, origin=__file__)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    class Model:
        pass

    stub("vllm.model_executor.models.qwen3_5").Qwen3_5MoeForConditionalGeneration = Model
    stub("vllm_hcu.v1.attention.backends.flash_attn")
    stub("aiter.fused_moe_c")
    stub(f"{gfx.__name__}.aot").install = lambda: calls.append("aot")
    expected = ["aot"]
    root = Path(gfx.__file__).parent
    for provider, method in (
        ("attention.dispatch", "install_hcu_metadata"),
        ("moe.dispatch", "install"),
        ("gdn", "install"),
        ("moe.reduction", "install"),
        ("vision", "install"),
    ):
        if root.joinpath(*provider.split(".")).with_suffix(".py").exists():
            expected.append(provider)
            module = stub(f"{gfx.__name__}.{provider}")
            setattr(module, method, lambda *args, name=provider: calls.append(name))

    try:
        vllm_hcu._apply_platform_preserving_role()
        vllm_hcu._apply_platform_preserving_role()
        Model()
        Model()
        assert sorted(calls) == sorted(expected)
        assert len([r for r in registry.snapshot() if "model_fusions" in r.patch_id]) == 1
    finally:
        coordinator.uninstall()
