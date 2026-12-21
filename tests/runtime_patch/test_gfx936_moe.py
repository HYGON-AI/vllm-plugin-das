# SPDX-License-Identifier: Apache-2.0
"""Exercise the AITER import guard and chunk ownership without HCU binaries."""

import hashlib
import importlib
import json
import sys
import weakref
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries
from vllm_hcu.gfx936_fusions import model, moe
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator
from vllm_hcu.patch.runtime_state import PatchRegistry, PatchStatus

# Keep the activation and multiline down-call boundaries of the supported ABI.
_MARLIN = """
def fused_experts_impl_marlin(chunks, down):
    w1, w2 = weights
    expert_map = block_shape = gemm1_alpha = gemm1_limit = None
    config = {"MODE": "prefill"}
    activation, is_gated, use_int8_w4a8 = "silu", True, True
    use_fp8_w8a8 = use_int8_w8a8 = use_fp4_w4a8 = use_int8_w8a16 = False
    use_int4_w4a16 = use_fp4_w4a16 = use_int4_w4a16_base = use_w16a16 = False
    invoke_fused_moe_kernel_marlin = down
    for intermediate_cache1 in chunks:
        curr_a2_scale = None
        if (activation == "silu" and is_gated
                and use_int8_w4a8):
            intermediate_cache2 = moe_c_silu_and_mul(intermediate_cache1)
        else:
            intermediate_cache2 = _apply_activation(intermediate_cache1)

        if use_w16a16:
            raise AssertionError
        invoke_fused_moe_kernel_marlin(intermediate_cache2,
                                curr_a2_scale,
                                is_bottom = True)
"""


@pytest.fixture
def runtime(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    epilogue = load_provider(monkeypatch, "moe.epilogue")
    dispatch = load_provider(monkeypatch, "moe.dispatch")
    reduction = load_provider(monkeypatch, "moe.reduction")
    monkeypatch.delenv("VLLM_HCU_GFX936_MOE_AUDIT", raising=False)
    monkeypatch.delenv("AITER_PTQ_I8_BACKEND", raising=False)
    monkeypatch.delenv("AITER_PTQ_I8_HIP_MAX_ELEMS", raising=False)
    monkeypatch.setattr(dispatch, "is_gfx936", lambda device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return dispatch, epilogue, reduction


@pytest.mark.parametrize("matched", [False, True])
def test_aiter_import_and_model_construction(monkeypatch, tmp_path, caplog, runtime, matched):
    dispatch, _, reduction = runtime
    source = tmp_path / "fused_moe_c.py"
    source.write_text(_MARLIN if matched else "# incompatible implementation\n")
    policy = json.loads(moe._POLICY_PATH.read_text())
    policy["aiter_sha256"] = hashlib.sha256(_MARLIN.encode()).hexdigest()
    monkeypatch.setattr(moe, "_POLICY_PATH", tmp_path / "moe.json")
    moe._POLICY_PATH.write_text(json.dumps(policy))
    package = ModuleType("aiter")
    package.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "aiter", package)
    name = "aiter.fused_moe_c"
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, name)
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    moe._warn_incompatible.cache_clear()
    try:
        coordinator.install()
        coordinator.register_callback("test.bridge", name, dispatch.install)
        module = importlib.import_module(name)
        status = PatchStatus.APPLIED if matched else PatchStatus.SKIPPED
        assert registry.get("test.bridge").status is status
        assert hasattr(module, dispatch._DISPATCH_NAME) == matched

        class Model:
            pass

        target = SimpleNamespace(Qwen3_5MoeForConditionalGeneration=Model)
        runner = SimpleNamespace(MoERunner=object())
        monkeypatch.setitem(sys.modules, "vllm_hcu.model_executor.layers.fused_moe.moe_runner", runner)
        verified, installed = [], []
        monkeypatch.setattr(model.Policy, "verify", lambda self, modules: verified.append(modules))
        monkeypatch.setattr(reduction.Reduction, "install_moe",
                            lambda self, cls, mod: installed.append((cls, mod)))
        model.install(target, [reduction.install])
        Model()
        Model()
        assert verified == ([(target, runner)] if matched else [])
        assert installed == ([(runner.MoERunner, module)] if matched else [])
        assert caplog.text.count("Skipping gfx936 MoE fusions") == int(not matched)
        if not matched:
            assert not hasattr(module, "fused_experts_impl_marlin")
    finally:
        coordinator.uninstall()
        moe._warn_incompatible.cache_clear()


@pytest.mark.parametrize("tokens", [32768, 65536])
def test_chunk_lifetime_and_quantizer_boundary(monkeypatch, tmp_path, runtime, tokens):
    dispatch, epilogue, _ = runtime
    source = tmp_path / "marlin.py"
    source.write_text(_MARLIN)
    scope = {
        "weights": (SimpleNamespace(shape=(256, 1024, 1024)),
                    SimpleNamespace(shape=(256, 2048, 256))),
        "moe_c_silu_and_mul": lambda _: "native",
        dispatch._DISPATCH_NAME: dispatch.Dispatch(json.loads(moe._POLICY_PATH.read_text())),
    }
    exec(compile(_MARLIN, str(source), "exec"), scope)
    run = dispatch.rewrite(scope["fused_experts_impl_marlin"], scope)
    refs, calls = [], []

    class Kernel:
        def __getitem__(self, grid):
            def launch(x, quant, scale, rows, *args, **kwargs):
                # A previous pair must be gone by the next allocation.
                assert all(ref() is None for ref in refs)
                refs.extend((weakref.ref(quant), weakref.ref(scale)))
                calls.append((rows // 8, args[-1]))
            return launch

    monkeypatch.setattr(epilogue, "_swiglu_int8", Kernel())

    def chunk(n):
        return SimpleNamespace(shape=(n, 8, 1024), dtype=torch.bfloat16,
                               device="meta", is_cuda=True, is_contiguous=lambda: True,
                               numel=lambda: n * 8 * 1024)

    def down(quant, scale, is_bottom):
        assert is_bottom
        if scale is None:
            assert quant == "native"
            calls.append("native")
            return
        assert quant is refs[-2]() and scale is refs[-1]()
        assert quant.dtype == torch.int8 and scale.dtype == torch.float32
        rows = calls[-1][0] * 8
        assert quant.shape == (rows, 512) and scale.shape == (rows, 1)

    run([chunk(32768)] * (tokens // 32768), down)
    assert calls == [(32768, True)] * (tokens // 32768)
    assert all(ref() is None for ref in refs)
    calls.clear()
    run([chunk(6103), chunk(6104), chunk(511)], down)
    assert calls == [(6103, False), (6104, True), "native"]
