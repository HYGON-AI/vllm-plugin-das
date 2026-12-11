# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts: selection, Torch fallback, feature gates and wrapper chaining."""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
LOADED = {}


def load(kind):
    if kind not in LOADED:
        path = ROOT / "vllm_hcu/ops" / f"qwen3_vl_{kind}.py"
        assert path.exists(), "optional Qwen3-VL tuned GEMM module is missing"
        spec = importlib.util.spec_from_file_location(f"gemm_test_{kind}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        LOADED[kind] = module
    return LOADED[kind]


@pytest.mark.parametrize("kind", ["down_splitk", "attn_gemm_tuned"])
def test_cpu_fallback_matches_torch_for_contiguous_and_strided_inputs(kind):
    module = load(kind)
    for x in [torch.randn(3, 7), torch.randn(7, 3).t(), torch.randn(2, 3, 7)]:
        weight = torch.randn(7, 11)
        result = (module.down_projection(x, weight) if kind == "down_splitk"
                  else module.projection(x, weight, "attn_o"))
        torch.testing.assert_close(result, x @ weight, rtol=0, atol=0)


def test_down_selects_only_measured_shapes():
    module = load("down_splitk")
    for m in [1, 2, 3, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 784, 6656]:
        assert (module.select_config(m, 4096, 12288) is not None) == (m in {2, 4, 8, 16, 24, 32, 64})
    assert module.select_config(32, 6144, 4096) is None
    assert module.select_config(32, 4096, 4096) is None


@pytest.mark.parametrize("family,n,active", [
    ("attn_o", 4096, {1, 4, 8, 32}), ("attn_qkv", 6144, {1, 2, 4, 32}),
])
def test_attention_selects_only_measured_shapes(family, n, active):
    module = load("attn_gemm_tuned")
    for m in [1, 2, 3, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 784, 6656]:
        assert (module.select_config(m, n, 4096, family) is not None) == (m in active)
    assert module.select_config(32, 24576, 4096, family) is None
    assert module.select_config(32, n, 12288, family) is None
    assert module.select_config(32, n, 4096, "unknown") is None


@pytest.mark.parametrize("kind", ["down_splitk", "attn_gemm_tuned"])
@pytest.mark.parametrize("arch,cus,expected", [("gfx946", 96, True), ("gfx946", 48, False), ("gfx946", 120, False), ("gfx942", 96, False)])
def test_device_policy_rejects_untuned_architectures(kind, arch, cus, expected):
    assert load(kind).supports_device(SimpleNamespace(arch=arch, cu_count=cus)) is expected


def test_projection_prefixes_exclude_vision_lm_head_and_gate_up():
    down = load("down_splitk")
    attention = load("attn_gemm_tuned")
    assert down.eligible_prefix("language_model.model.layers.0.mlp.down_proj")
    assert attention.classify_prefix("language_model.model.layers.35.self_attn.o_proj") == "attn_o"
    assert attention.classify_prefix("language_model.model.layers.0.self_attn.qkv_proj") == "attn_qkv"
    for prefix in ["visual.blocks.0.attn.qkv", "lm_head", "language_model.model.layers.0.mlp.gate_up_proj", "self_attn.o_proj"]:
        assert not down.eligible_prefix(prefix)
        assert attention.classify_prefix(prefix) is None


def test_fake_implementations_preserve_leading_dimensions():
    x, weight = torch.empty(2, 3, 7), torch.empty(7, 11)
    assert load("down_splitk").down_projection_fake(x, weight).shape == (2, 3, 11)
    assert load("attn_gemm_tuned").projection_fake(x, weight, "attn_o").shape == (2, 3, 11)


def mock_envs(monkeypatch, nn_layout, invariant):
    for name in ["vllm_hcu", "vllm_hcu.platforms", "vllm"]:
        parent = ModuleType(name)
        parent.__path__ = []
        monkeypatch.setitem(sys.modules, name, parent)
    henvs = ModuleType("vllm_hcu.platforms.envs")
    henvs.VLLM_USE_NN = nn_layout
    venvs = ModuleType("vllm.envs")
    venvs.VLLM_BATCH_INVARIANT = invariant
    monkeypatch.setitem(sys.modules, henvs.__name__, henvs)
    monkeypatch.setitem(sys.modules, venvs.__name__, venvs)
    sys.modules["vllm_hcu"].platforms = sys.modules["vllm_hcu.platforms"]
    sys.modules["vllm_hcu.platforms"].envs = henvs
    sys.modules["vllm"].envs = venvs


@pytest.mark.parametrize("kind,family,k,n", [("down_splitk", "mlp.down_proj", 12288, 4096), ("attn_gemm_tuned", "self_attn.qkv_proj", 4096, 6144)])
@pytest.mark.parametrize("case", ["selected", "bias", "tn", "batch_invariant", "bolt_backend", "float32", "cpu", "wrong_weight"])
def test_wrapper_preserves_original_fallbacks(monkeypatch, kind, family, k, n, case):
    module = load(kind)
    mock_envs(monkeypatch, case != "tn", case == "batch_invariant")
    calls = []

    class Original:
        _bolt_gemm = object() if case == "bolt_backend" else None

        def apply(self, layer, x, bias=None):
            calls.append((x, bias))
            return "original"

    container = SimpleNamespace(UnquantizedLinearMethod=Original, __name__="test_linear_alias")
    patch = module._patch_linear if kind == "down_splitk" else module.patch_linear
    patch(container)
    first_wrapper = Original.apply
    patch(container)
    assert Original.apply is first_wrapper
    dtype = torch.float32 if case == "float32" else torch.bfloat16
    x = SimpleNamespace(is_cuda=case != "cpu", ndim=2, dtype=dtype)
    shape = (n, k) if case == "wrong_weight" else (k, n)
    layer = SimpleNamespace(prefix="language_model.model.layers.0." + family, weight=SimpleNamespace(shape=shape, dtype=dtype))
    namespace = torch.ops.hcu_qwen3_vl_gemm
    op_name = "down_projection" if kind == "down_splitk" else "attention_projection"
    monkeypatch.setattr(namespace, op_name, lambda *args: "tuned", raising=False)
    bias = torch.zeros(1) if case == "bias" else None
    assert Original().apply(layer, x, bias) == ("tuned" if case == "selected" else "original")
    assert len(calls) == (0 if case == "selected" else 1)


def test_flags_default_off_and_enable_independently(monkeypatch):
    path = ROOT / "vllm_hcu/platforms/envs.py"
    spec = importlib.util.spec_from_file_location("qwen_gemm_env_test", path)
    envs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(envs)
    flags = ["VLLM_HCU_MLP_DOWN_SPLITK", "VLLM_HCU_ATTN_GEMM_TUNED"]
    for flag in flags:
        monkeypatch.delenv(flag, raising=False)
        assert getattr(envs, flag) is False
    monkeypatch.setenv(flags[0], "1")
    assert getattr(envs, flags[0]) is True and getattr(envs, flags[1]) is False
