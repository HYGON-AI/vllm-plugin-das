# SPDX-License-Identifier: Apache-2.0
"""Exercise the AITER import guard and chunk ownership without HCU binaries."""

import hashlib
import importlib
import json
import os
from pathlib import Path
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


@pytest.mark.parametrize("failure", [None, "mkdir", "marker", "routes"])
def test_optional_audit_and_same_process_retry(monkeypatch, tmp_path, runtime, caplog, failure):
    dispatch, _, _ = runtime
    module = ModuleType("aiter.fused_moe_c")
    source = tmp_path / "marlin.py"
    source.write_text(_MARLIN)
    exec(compile(_MARLIN, str(source), "exec"), vars(module))
    original = module.fused_experts_impl_marlin
    policy = json.loads(moe._POLICY_PATH.read_text())
    monkeypatch.setattr(dispatch, "verified_policy", lambda mod: policy)
    folder = tmp_path / "nested" / "audit"
    monkeypatch.setenv("VLLM_HCU_GFX936_MOE_AUDIT", str(folder))
    monkeypatch.delenv("VLLM_HCU_GFX936_AUDIT_AFTER", raising=False)
    marker = folder / f"moe-installed-{os.getpid()}.json"
    routes = folder / f"moe-routes-{os.getpid()}.tsv"
    if failure == "mkdir":
        folder.parent.touch()
    if failure == "routes":
        routes.mkdir(parents=True)
    write_text = Path.write_text

    def write(path, *args, **kwargs):
        if path == marker:
            assert module.fused_experts_impl_marlin is original
            assert not hasattr(module, dispatch._DISPATCH_NAME)
            if failure == "marker":
                raise PermissionError("read-only audit directory")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    calls = []

    def install(target):
        calls.append(target)
        dispatch.install(target)

    coordinator.register_callback("test.audit", module.__name__, install)
    entry = module.fused_experts_impl_marlin
    bridge = getattr(module, dispatch._DISPATCH_NAME)
    assert entry is not original
    for _ in range(2):
        coordinator.register_callback("test.audit", module.__name__, install)
        dispatch.install(module)
        assert module.fused_experts_impl_marlin is entry
        assert getattr(module, dispatch._DISPATCH_NAME) is bridge
        bridge.record(512, "hip", bridge.cells[0][-1], "prefill")
    assert calls == [module]
    assert registry.get("test.audit").status is PatchStatus.APPLIED
    if failure is None:
        assert json.loads(marker.read_text())["cells"] == len(policy["cells"])
        assert len(routes.read_text().splitlines()) == 2
        bridge.stream.close()
    else:
        assert bridge.audit is None
        assert caplog.text.count("Disabling gfx936 MoE audit") == 1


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
    calls.clear()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    run([chunk(6103), chunk(6104)], down)
    assert calls == ["native", "native"]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    run([chunk(6104)], down)
    assert calls[-1] == (6104, True)


@pytest.mark.parametrize("missing", ["aiter", "aiter.fused_moe_c", "inner_dependency"])
def test_optional_reduction_import(monkeypatch, runtime, caplog, missing):
    _, _, reduction = runtime
    real_import = importlib.import_module

    def load(name, *args, **kwargs):
        if name == "aiter.fused_moe_c":
            raise ModuleNotFoundError(name=missing)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(reduction.importlib, "import_module", load)
    monkeypatch.setattr(reduction.Reduction, "install_moe",
                        lambda *args: pytest.fail("modified MoE runner"))

    class Model:
        pass

    target = SimpleNamespace(Qwen3_5MoeForConditionalGeneration=Model)
    model.install(target, [reduction.install])
    moe._warn_incompatible.cache_clear()
    try:
        if missing == "inner_dependency":
            with pytest.raises(ModuleNotFoundError) as exc:
                Model()
            assert exc.value.name == missing
            assert "Skipping gfx936 MoE fusions" not in caplog.text
        else:
            Model()
            Model()
            assert caplog.text.count("Skipping gfx936 MoE fusions") == 1
    finally:
        moe._warn_incompatible.cache_clear()


def test_master_off_does_not_defer_or_fuse_reduction(monkeypatch, runtime):
    _, _, reduction = runtime
    monkeypatch.setitem(globals(), "_gfx936_moe_final_sum", None)
    monkeypatch.setattr(reduction, "eager", lambda x: True)
    calls = []

    def reduce(source, output, scale=1.0):
        calls.append("native")
        return output.fill_(2.)

    def fused(source, shared, scale, cfg):
        calls.append("fused")
        return shared + 2.

    class Runner:
        moe_config = SimpleNamespace(tp_size=1, dp_size=1, ep_size=1, pcp_size=1,
                                     is_sequence_parallel=False)
        routed_scaling_factor = 1.0
        routed_input_transform = routed_output_transform = None
        _ep_fused_combine = False
        shared_experts = object()

        def forward(self, hidden_states):
            fused_output = self.aiter.triton_moe_sum(self.partial, self.out)
            self.after_reduce()
            shared_output = hidden_states
            return shared_output + fused_output

    runner = Runner()
    runner.after_reduce = lambda: None
    runner.aiter = SimpleNamespace(triton_moe_sum=reduce)
    runner.partial = torch.empty(512, 8, 2048, dtype=torch.bfloat16)
    runner.out = torch.empty(512, 2048, dtype=torch.bfloat16)
    policy = SimpleNamespace(config=lambda *args: {"rows": 512}, observe=lambda *args: None)
    monkeypatch.setattr(reduction, "moe_sum_add", fused)
    reduction.Reduction(policy).install_moe(Runner, runner.aiter)
    for master in ("1", "0", "1"):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        assert torch.all(runner.forward(torch.ones_like(runner.out)) == 3)
    assert calls == ["fused", "native", "fused"]
    # The input was already deferred when the master changed. Flush it once.
    runner.out.fill_(float("nan"))
    runner.after_reduce = lambda: monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert torch.all(runner.forward(torch.ones_like(runner.out)) == 3)
    assert calls == ["fused", "native", "fused", "native"]
