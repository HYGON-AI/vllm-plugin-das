# SPDX-License-Identifier: Apache-2.0
"""Run host dispatch against isolated doubles without loading HCU binaries."""

import importlib
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType


def load_provider(monkeypatch, name):
    prefix = "vllm_hcu.gfx936_fusions"
    parent, _, leaf = f"{prefix}.{name}".rpartition(".")
    package = importlib.import_module(parent)
    fullname = f"{parent}.{leaf}"
    # Restore both import caches when a CPU-only test finishes.
    monkeypatch.setitem(sys.modules, fullname, sys.modules.get(fullname))
    monkeypatch.delitem(sys.modules, fullname)
    monkeypatch.setattr(package, leaf, getattr(package, leaf, None), raising=False)
    monkeypatch.delattr(package, leaf)
    # Only substitute Triton while importing a provider. PyTorch must see
    # its own environment when it initializes Dynamo or dispatches meta ops.
    with monkeypatch.context() as imports:
        if importlib.util.find_spec("triton") is None:
            runtime = ModuleType("triton")
            runtime.language = ModuleType("triton.language")
            runtime.language.constexpr = int
            runtime.cdiv = lambda a, b: (a + b - 1) // b
            runtime.next_power_of_2 = lambda x: 1 << (x - 1).bit_length()
            imports.setitem(sys.modules, "triton", runtime)
            imports.setitem(sys.modules, "triton.language", runtime.language)
        return importlib.import_module(fullname)


def stub_fusion_binaries(monkeypatch):
    aot = ModuleType("vllm_hcu.gfx936_fusions.aot")
    aot.__spec__ = ModuleSpec(aot.__name__, loader=None)
    aot.BinaryUnavailable = type("BinaryUnavailable", (RuntimeError,), {})
    aot.binary_kernel = lambda key: lambda fn: fn
    monkeypatch.setitem(sys.modules, aot.__name__, aot)
    return aot
