# SPDX-License-Identifier: Apache-2.0
"""Exercise the AITER import guard and chunk ownership without HCU binaries."""

import copy
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import weakref
from types import FunctionType, ModuleType, SimpleNamespace

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries
from vllm_hcu.gfx936_fusions import model, moe
from vllm_hcu.model_executor.layers import quantization
from vllm_hcu.model_executor.layers.fused_moe.aiter_moe_dispatch import execute_aiter_moe
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator
from vllm_hcu.patch.runtime_state import PatchRegistry, PatchStatus

# Keep the activation and multiline down-call boundaries of the supported ABI.
_MARLIN = """
def invoke_fused_moe_kernel_marlin(): pass
def moe_kernel_prepare_input(): pass
def per_token_quant_int8(): pass
def _per_token_quant_int8(): pass
_per_token_quant_int8.fn = _per_token_quant_int8

def torch_compile_guard():
    def decorator(loadName):
        def wrapper_custom(x):
            return 'native' if loadName else None
        return wrapper_custom
    return decorator

moe_c_silu_and_mul = torch_compile_guard()("moe_c_silu_and_mul")
dynamic_per_token_scaled_quant = torch_compile_guard()("dynamic_per_token_scaled_quant")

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
    return 3
"""


def _wrap(original, scope):
    if scope == "same_name":
        def triton_moe_sum(*args, fn=original, **kwargs):
            return fn(*args, **kwargs) + 7

        return triton_moe_sum
    if scope == "closure":
        def triton_moe_sum(*args, **kwargs):
            return original(*args, **kwargs) + 7

        return triton_moe_sum
    if scope == "proxy":
        def proxy(*args, fn=original, **kwargs):
            return fn(*args, **kwargs) + 7

        return proxy

    def increment(*args, **kwargs):
        return original(*args, **kwargs) + 7

    # wraps copies the original's module name even for an external decorator.
    namespace = original.__globals__ if scope == "same" else {}
    proxy = FunctionType(increment.__code__, namespace, closure=increment.__closure__)
    return functools.wraps(original)(proxy)


def chunk(n):
    return SimpleNamespace(shape=(n, 8, 1024), dtype=torch.bfloat16,
                           device="meta", is_cuda=True, is_contiguous=lambda: True,
                           numel=lambda: n * 8 * 1024)


@pytest.fixture
def marlin_policy(monkeypatch, tmp_path):
    policy = json.loads(moe._POLICY_PATH.read_text())
    policy["aiter_sha256"] = hashlib.sha256(_MARLIN.encode()).hexdigest()
    monkeypatch.setattr(moe, "_POLICY_PATH", tmp_path / "moe.json")
    moe._POLICY_PATH.write_text(json.dumps(policy))
    return policy


@pytest.fixture
def marlin(tmp_path, marlin_policy):
    module = ModuleType("aiter.fused_moe_c")
    source = tmp_path / "marlin.py"
    source.write_bytes(_MARLIN.encode())
    module.__file__ = str(source)
    exec(compile(_MARLIN, str(source), "exec"), vars(module))
    module.weights = (SimpleNamespace(shape=(256, 1024, 1024)),
                      SimpleNamespace(shape=(256, 2048, 256)))
    return module


@pytest.fixture
def runtime(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    epilogue = load_provider(monkeypatch, "moe.epilogue")
    dispatch = load_provider(monkeypatch, "moe.dispatch")
    reduction = load_provider(monkeypatch, "moe.reduction")
    for name in ("moe_c_silu_and_mul", "dynamic_per_token_scaled_quant"):
        monkeypatch.setattr(torch.ops.aiter, name, SimpleNamespace(op=object()), raising=False)
    monkeypatch.setattr(dispatch, "_native_packet", lambda packet, ns, name: packet is not None)
    monkeypatch.delenv("VLLM_HCU_GFX936_MOE_AUDIT", raising=False)
    monkeypatch.delenv("AITER_PTQ_I8_BACKEND", raising=False)
    monkeypatch.delenv("AITER_PTQ_I8_HIP_MAX_ELEMS", raising=False)
    monkeypatch.setattr(dispatch, "is_gfx936", lambda device: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return dispatch, epilogue, reduction


@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.usefixtures("marlin_policy")
def test_aiter_import_and_model_construction(monkeypatch, tmp_path, caplog, runtime, matched):
    dispatch, _, reduction = runtime
    source = tmp_path / "fused_moe_c.py"
    source.write_bytes(_MARLIN.encode() if matched else b"# incompatible implementation\n")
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
def test_optional_audit_and_same_process_retry(
    monkeypatch, tmp_path, runtime, caplog, failure, marlin, marlin_policy
):
    dispatch, _, _ = runtime
    module = marlin
    original = module.fused_experts_impl_marlin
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
        assert json.loads(marker.read_text())["cells"] == len(marlin_policy["cells"])
        assert len(routes.read_text().splitlines()) == 2
        bridge.stream.close()
    else:
        assert bridge.audit is None
        assert caplog.text.count("Disabling gfx936 MoE audit") == 1


@pytest.mark.parametrize("scope", [None, "same", "external"])
def test_marlin_preserves_preinstalled_wrapper(monkeypatch, runtime, marlin, scope):
    dispatch, _, _ = runtime
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setitem(sys.modules, marlin.__name__, marlin)
    monkeypatch.setattr(dispatch, "fuse", lambda *args: ("fused", 1))
    if scope:
        marlin.fused_experts_impl_marlin = _wrap(marlin.fused_experts_impl_marlin, scope)
    entry = marlin.fused_experts_impl_marlin
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    coordinator.register_callback("test.bridge", marlin.__name__, dispatch.install)
    routes = []
    result = marlin.fused_experts_impl_marlin(
        [chunk(512), chunk(1024)], lambda q, scale, is_bottom: routes.append(q)
    )
    assert result == (10 if scope else 3)
    assert routes == ["native" if scope else "fused"] * 2
    if scope:
        assert registry.get("test.bridge").status is PatchStatus.SKIPPED
        assert marlin.fused_experts_impl_marlin is entry
        assert not hasattr(entry, dispatch._DISPATCH_NAME)
        assert not hasattr(marlin, dispatch._DISPATCH_NAME)
        assert dispatch._DISPATCH_NAME not in entry.__globals__
    else:
        assert registry.get("test.bridge").status is PatchStatus.APPLIED


@pytest.mark.parametrize("name", [
    "moe_c_silu_and_mul", "moe_kernel_prepare_input", "per_token_quant_int8",
    "invoke_fused_moe_kernel_marlin", "dynamic_per_token_scaled_quant",
    "_per_token_quant_int8",
])
def test_marlin_preserves_custom_activation_and_quantizer(monkeypatch, marlin, runtime, name):
    dispatch, _, _ = runtime
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(dispatch, "fuse", lambda *args: ("fused", 1))
    original = getattr(marlin, name)

    @functools.wraps(original, updated=())
    def custom(*args):
        return original(*args) + "+7"

    with monkeypatch.context() as changes:
        changes.setattr(marlin, name, custom)
        with pytest.raises(dispatch.OptionalPatchUnavailable):
            dispatch.install(marlin)
        assert not hasattr(marlin, dispatch._DISPATCH_NAME)
    dispatch.install(marlin)

    def routes():
        result = []
        marlin.fused_experts_impl_marlin(
            [chunk(n) for n in (511, 512, 1024, 6104)],
            lambda q, scale, is_bottom: result.append(q))
        return result

    with monkeypatch.context() as changes:
        changes.setattr(marlin, name, custom)
        assert routes() == ["native+7" if name == "moe_c_silu_and_mul" else "native"] * 4
    with monkeypatch.context() as changes:
        changes.setattr(original, "__code__", original.__code__.replace())
        assert routes() == ["native"] * 4
    assert routes() == ["native", "fused", "fused", "fused"]


@pytest.mark.parametrize("tokens", [32768, 65536])
def test_chunk_lifetime_and_quantizer_boundary(monkeypatch, marlin, marlin_policy, runtime, tokens):
    dispatch, epilogue, _ = runtime
    setattr(marlin, dispatch._DISPATCH_NAME, dispatch.Dispatch(marlin_policy, marlin))
    run = dispatch.rewrite(marlin.fused_experts_impl_marlin, vars(marlin))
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


def _unpack(result):
    return result


@pytest.fixture
def reduction_case(monkeypatch, runtime, marlin, tmp_path):
    _, _, reduction = runtime
    monkeypatch.delenv("VLLM_HCU_GFX936_FUSION_AUDIT", raising=False)
    monkeypatch.setitem(globals(), "_gfx936_moe_final_sum", None)
    monkeypatch.setattr(reduction, "eager", lambda x: True)
    calls = []

    def triton_moe_sum(source, output, scale=1.0, calls=calls):
        calls.append("native")
        return output.fill_(2.)

    def fused(source, shared, scale, cfg):
        calls.append("fused")
        return shared + 2.

    # Use the actual dispatch helper and exercise each result consumer.
    adapter = ModuleType("test_runtime")
    adapter.execute_aiter_moe = execute_aiter_moe
    exec("""
def apply_aiter_w4a8_moe(layer, x):
    return execute_aiter_moe(None, hidden_states=x, w1=layer.partial, w2=layer.out,
                             topk_weights=None, topk_ids=None)
""", vars(adapter))
    monkeypatch.setattr(quantization, "compressed_tensors_moe_runtime", adapter, raising=False)
    guard = ModuleType("aiter.jit.utils.torch_guard")
    guard.torch = torch
    exec("""
def torch_compile_guard():
    def decorator(fn):
        def wrapper_custom(*args):
            return torch.ops.aiter.moe_c_fused_experts(*args)
        return wrapper_custom
    return decorator
""", vars(guard))
    marlin.torch_compile_guard = guard.torch_compile_guard
    monkeypatch.setitem(sys.modules, "aiter.fused_moe_c", marlin)
    exec("""
def outplace_fused_experts(partial, out):
    return triton_moe_sum(partial, out)

@torch_compile_guard()
def moe_c_fused_experts(partial, out):
    return outplace_fused_experts(partial, out)
""", vars(marlin))
    expert_op = torch._ops.OpOverloadPacket(
        "aiter::moe_c_fused_experts", "moe_c_fused_experts",
        lambda *args: marlin.outplace_fused_experts(*args), [])
    monkeypatch.setattr(torch.ops.aiter, "moe_c_fused_experts", expert_op, raising=False)

    class Experts:
        def forward_modular(self, layer, x):
            return quantization.compressed_tensors_moe_runtime.apply_aiter_w4a8_moe(layer, x)

    monkeypatch.setitem(globals(), "RoutedExperts", Experts)

    class Quant:
        def apply(self, layer, hidden_states):
            return hidden_states, layer.routed_experts.forward_modular(layer, hidden_states)

        _vllm_hcu_slimquant_moe_apply = apply
        _vllm_hcu_slimquant_moe_apply_code = apply.__code__

    class Runner:
        moe_config = SimpleNamespace(tp_size=1, dp_size=1, ep_size=1, pcp_size=1,
                                     is_sequence_parallel=False)
        routed_scaling_factor = 1.0
        routed_input_transform = routed_output_transform = None
        _ep_fused_combine = False
        shared_experts = object()

        def _apply_quant_method(self, hidden_states):
            return self._quant_method.apply(self, hidden_states)

        def _forward_impl(self, hidden_states):
            outputs = self._apply_quant_method(hidden_states)
            self.after_reduce()
            return outputs

        def forward(self, hidden_states):
            result = self._forward_entry(self, hidden_states)
            shared_output, fused_output = _unpack(result)
            return shared_output + fused_output

    def _moe_forward_shared(layer, hidden_states):
        layer.before_reduce()
        return layer._forward_impl(hidden_states)

    monkeypatch.setitem(globals(), "_moe_forward_shared", _moe_forward_shared)
    shared_entry = torch._ops.OpOverloadPacket(
        "vllm::moe_forward_shared", "moe_forward_shared", _moe_forward_shared, [])
    monkeypatch.setattr(torch.ops.vllm, "moe_forward_shared", shared_entry, raising=False)
    # The two CPU stand-ins call Python directly, without the Torch dispatcher.
    # Trust only their original payloads, never a subsequently wrapped packet.
    originals = {"vllm": shared_entry.op, "aiter": expert_op.op}
    monkeypatch.setattr(reduction, "_native_packet",
                        lambda packet, ns, name: getattr(packet, "op", None) is originals[ns])
    runner = Runner()
    runner.routed_experts = Experts()
    runner._quant_method = Quant()
    runner._forward_entry = shared_entry
    runner.before_reduce = lambda: None
    runner.after_reduce = lambda: None
    runner.aiter = marlin
    # AITER re-exports this function from its Triton module.
    marlin.triton_moe_sum = FunctionType(
        triton_moe_sum.__code__,
        {"__name__": "aiter.ops.triton.fused_moe", "__builtins__": __builtins__},
        argdefs=triton_moe_sum.__defaults__,
    )
    runner.partial = torch.empty(1024, 8, 2048, dtype=torch.bfloat16)
    runner.out = torch.empty(1024, 2048, dtype=torch.bfloat16)
    policy = model.Policy("moe_reduction", model._Audit())
    # Use the real dispatcher's dynamic lookup, with just the expert math stubbed.
    public = ModuleType("aiter.moe")
    public.__file__ = str(tmp_path / "moe.py")
    public.marlin = marlin
    source = b"def aiter_moe(w1, w2, **kwargs):\n    return marlin.moe_c_fused_experts(w1, w2)\n"
    Path(public.__file__).write_bytes(source)
    exec(compile(source, public.__file__, "exec"), vars(public))
    monkeypatch.setitem(sys.modules, "aiter.moe", public)
    policy.data["aiter_moe_sha256"] = hashlib.sha256(source).hexdigest()
    monkeypatch.setattr(reduction, "moe_sum_add", fused)
    return runner, calls, reduction.Reduction(policy)


@pytest.mark.parametrize("stage", ["pre", "late", "during"])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("key", [
    "_unpack", "forward_modular", "apply_aiter_w4a8_moe", "execute_aiter_moe",
    "moe_c_fused_experts", "outplace_fused_experts", "expert_op", "expert_impl",
])
def test_intermediate_postprocessing(monkeypatch, reduction_case, stage, inplace, key):
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if key == "_unpack":
        owner = sys.modules[__name__]
    elif key == "forward_modular":
        owner = type(runner.routed_experts)
    elif key in ("apply_aiter_w4a8_moe", "execute_aiter_moe"):
        owner = quantization.compressed_tensors_moe_runtime
    elif key == "expert_op":
        owner, key = torch.ops.aiter, "moe_c_fused_experts"
    elif key == "expert_impl":
        owner, key = torch.ops.aiter.moe_c_fused_experts, "_op"
    else:
        owner = runner.aiter
    original = getattr(owner, key)

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        out = result[1] if key == "_unpack" else result
        assert torch.all(out == 2)
        out = out.add_(7) if inplace else out + 7
        return (result[0], out) if key == "_unpack" else out

    if key != "_op":
        functools.update_wrapper(wrapped, original)

    x = torch.ones_like(runner.out)
    runner.out.fill_(float("nan"))
    with monkeypatch.context() as changes:
        def wrap():
            changes.setattr(owner, key, wrapped)

        if stage == "pre":
            wrap()
        hooks.install_moe(type(runner), runner.aiter)
        if stage == "during":
            changes.setattr(runner, "before_reduce", wrap)
        elif stage == "late":
            wrap()
        partial, out = runner.partial, runner.out
        for rows in (1024, 512):
            runner.partial, runner.out = partial[:rows], out[:rows].fill_(float("nan"))
            assert torch.all(runner.forward(x[:rows]) == 10)
        runner.partial, runner.out = partial, out
    if stage == "pre":
        hooks.install_moe(type(runner), runner.aiter)
    assert torch.all(runner.forward(x) == 3)
    assert calls == ["native", "native", "fused"]


def test_packet_payload_must_be_native():
    op = torch.ops.aten.sin.op
    packet = torch._ops.OpOverloadPacket("aten::sin", "sin", op, [])
    assert moe._native_packet(packet, "aten", "sin")
    packet._op = functools.wraps(op)(lambda x: op(x) + 7)
    assert not moe._native_packet(packet, "aten", "sin")
    packet._op = torch.ops.aten.cos.op
    assert not moe._native_packet(packet, "aten", "sin")


def test_operator_modes_observe_completed_reduction(monkeypatch, reduction_case):
    from torch.utils._python_dispatch import TorchDispatchMode

    class TraceOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    class TraceFunctions(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    hooks.install_moe(type(runner), runner.aiter)
    x = torch.ones_like(runner.out)
    for mode in (TraceOps(), TraceFunctions()):
        with mode:
            assert torch.all(runner.forward(x) == 3)
    assert torch.all(runner.forward(x) == 3)
    assert calls == ["native", "native", "fused"]


@pytest.mark.parametrize("change", ["missing", "unreadable", "modified", "proxy"])
def test_unverified_public_entry_leaves_reduction_unmodified(monkeypatch, reduction_case, change):
    runner, _, hooks = reduction_case
    public = sys.modules["aiter.moe"]
    if change == "missing":
        monkeypatch.setitem(sys.modules, "aiter.moe", None)
    elif change == "unreadable":
        Path(public.__file__).unlink()
    elif change == "modified":
        Path(public.__file__).write_bytes(b"# unsupported version")
    else:
        # A source rewrite can preserve both the filename and module globals.
        public.invoke = public.aiter_moe
        proxy = "def aiter_moe(**kw): return invoke(**kw) + 7"
        exec(compile(proxy, public.__file__, "exec"), vars(public))
    forward, reducer = type(runner).forward, runner.aiter.triton_moe_sum
    hooks.install_moe(type(runner), runner.aiter)
    assert type(runner).forward is forward
    assert runner.aiter.triton_moe_sum is reducer
    assert globals()["_gfx936_moe_final_sum"] is None


@pytest.mark.parametrize("stage", [
    "pre", "late", "during", "temporary", "module", "code", "temporary_code",
])
@pytest.mark.parametrize("inplace", [False, True])
def test_public_aiter_postprocessing(monkeypatch, reduction_case, stage, inplace):
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    public = sys.modules["aiter.moe"]
    original = public.aiter_moe
    forward, reducer = type(runner).forward, runner.aiter.triton_moe_sum
    observed = []

    @functools.wraps(original)
    def postprocess(**kwargs):
        with monkeypatch.context() as delegate:
            if stage == "temporary":
                delegate.setattr(public, "aiter_moe", original)
            elif stage == "temporary_code":
                delegate.setattr(public.aiter_moe, "__code__", original.__code__)
            output = original(**kwargs)
        observed.append(output[0, 0].item())
        return output.add_(7) if inplace else output + 7

    partial, out = runner.partial, runner.out
    with monkeypatch.context() as changes:
        def wrap():
            changes.setattr(public, "aiter_moe", postprocess)

        if stage == "pre":
            wrap()
        hooks.install_moe(type(runner), runner.aiter)
        if stage == "pre":
            assert type(runner).forward is forward
            assert runner.aiter.triton_moe_sum is reducer
        elif stage in ("during", "temporary"):
            changes.setattr(runner, "before_reduce", wrap)
        elif stage == "module":
            changes.setitem(sys.modules, "aiter.moe", SimpleNamespace(aiter_moe=postprocess))
        elif stage in ("code", "temporary_code"):
            # Keep the same function object, but change its implementation.
            public.postprocess = postprocess
            exec("def proxy(**kw): return postprocess(**kw)", vars(public))
            original = FunctionType(original.__code__, vars(public))

            def replace_code():
                changes.setattr(public.aiter_moe, "__code__", public.proxy.__code__)

            if stage == "temporary_code":
                changes.setattr(runner, "before_reduce", replace_code)
            else:
                replace_code()
        else:
            wrap()
        for rows in (1024, 512):
            runner.partial, runner.out = partial[:rows], out[:rows].fill_(float("nan"))
            assert torch.all(runner.forward(torch.ones_like(runner.out)) == 10)
        assert calls == ["native", "native"]
        assert observed == [2., 2.]

    runner.partial, runner.out = partial, out.fill_(float("nan"))
    if stage == "pre":
        hooks.install_moe(type(runner), runner.aiter)
    assert torch.all(runner.forward(torch.ones_like(out)) == 3)
    assert calls == ["native", "native", "fused"]


@pytest.mark.parametrize("target,scope", [
    (name, scope)
    for name in ("forward", "triton_moe_sum", "fused_experts_impl_marlin")
    for scope in ("same", "external")
] + [("triton_moe_sum", "closure"), ("triton_moe_sum", "same_name"),
     ("forward", "proxy"), (None, None)])
def test_reduction_preserves_preinstalled_wrapper(monkeypatch, reduction_case, target, scope):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    runner, calls, hooks = reduction_case
    if target:
        owner = type(runner) if target == "forward" else runner.aiter
        setattr(owner, target, _wrap(getattr(owner, target), scope))
    forward = type(runner).forward
    reducer = runner.aiter.triton_moe_sum
    hooks.install_moe(type(runner), runner.aiter)
    for rows in (1024, 512):
        runner.partial, runner.out = runner.partial[:rows], runner.out[:rows]
        result = runner.forward(torch.ones_like(runner.out))
        assert torch.all(result == (10 if target in ("forward", "triton_moe_sum") else 3))
    if not target:
        assert calls == ["fused", "native"]
        return
    assert calls == ["native", "native"]
    assert type(runner).forward is forward
    assert runner.aiter.triton_moe_sum is reducer
    assert globals()["_gfx936_moe_final_sum"] is None
    assert forward.__globals__.get("_gfx936_moe_final_sum") is None


@pytest.mark.parametrize("target", ["triton_moe_sum", "fused_experts_impl_marlin"])
@pytest.mark.parametrize("during_forward", [False, True])
def test_late_aiter_wrapper_disables_deferral_until_removed(
    monkeypatch, runtime, reduction_case, target, during_forward
):
    dispatch, _, _ = runtime
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    dispatch.install(runner.aiter)
    hooks.install_moe(type(runner), runner.aiter)
    x = torch.ones_like(runner.out)
    assert torch.all(runner.forward(x) == 3)
    with monkeypatch.context() as changes:
        def wrap():
            changes.setattr(runner.aiter, target, _wrap(getattr(runner.aiter, target), "external"))

        if during_forward:
            changes.setattr(runner, "before_reduce", wrap)
        else:
            wrap()
        # A wrapper can read the reduction output before the shared add.
        runner.out.fill_(float("nan"))
        changes.setattr(runner, "after_reduce", lambda: calls.append(runner.out[0, 0].item()))
        assert torch.all(runner.forward(x) == (10 if target == "triton_moe_sum" else 3))
    assert torch.all(runner.forward(x) == 3)
    assert calls == ["fused", "native", 2., "fused"]


@pytest.mark.parametrize("target,owner", [
    ("_forward_entry", "instance"), ("_forward_impl", "instance"),
    ("_forward_impl", "class"), ("_forward_impl", "late_class"),
    ("_op", "packet"),
    ("apply", "instance"), ("apply", "late_class"),
])
def test_wrapped_shared_entry_reads_completed_output(monkeypatch, reduction_case, target, owner):
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    obj = runner._quant_method if target == "apply" else runner
    if owner == "packet":
        obj = runner._forward_entry
    elif owner != "instance":
        obj = type(obj)
    original = getattr(obj, target)

    def wrapped(*args):
        shared, routed = original(*args)
        return shared, routed + 7

    if owner != "packet":
        functools.update_wrapper(wrapped, original)

    if owner == "late_class":
        hooks.install_moe(type(runner), runner.aiter)
        setattr(obj, target, wrapped)
    else:
        setattr(obj, target, wrapped)
        hooks.install_moe(type(runner), runner.aiter)
    for rows in (1024, 512):
        runner.partial, runner.out = runner.partial[:rows], runner.out[:rows]
        runner.out.fill_(float("nan"))
        assert torch.all(runner.forward(torch.ones_like(runner.out)) == 10)
    assert calls == ["native", "native"]


@pytest.mark.parametrize("target,stage", [
    ("_moe_forward_shared", "pre"), ("_moe_forward_shared", "late"),
    ("_forward_impl", "pre"),
    ("_forward_impl", "late"), ("_forward_impl", "during"),
    ("_apply_quant_method", "during"),
    ("apply", "pre"), ("apply", "late"), ("apply", "during"),
])
@pytest.mark.parametrize("inplace", [False, True])
def test_moe_consumer_code_replacement(monkeypatch, reduction_case, target, stage, inplace):
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    owner = type(runner._quant_method if target == "apply" else runner)
    fn = runner._forward_entry.op if target == "_moe_forward_shared" else getattr(owner, target)
    owner.original = FunctionType(fn.__code__, fn.__globals__)
    owner.inplace = inplace

    def postprocess(self, *args):
        shared, routed = self.original(*args)
        assert torch.all(routed == 2)
        return shared, routed.add_(7) if self.inplace else routed + 7

    partial, out = runner.partial, runner.out
    with monkeypatch.context() as changes:
        def replace_code():
            # Keep both code names as well as the function object.
            names = {"co_name": target}
            if hasattr(fn.__code__, "co_qualname"):
                names["co_qualname"] = fn.__code__.co_qualname
            changes.setattr(fn, "__code__", postprocess.__code__.replace(**names))

        if stage == "pre":
            replace_code()
        hooks.install_moe(type(runner), runner.aiter)
        if stage == "during":
            changes.setattr(runner, "before_reduce", replace_code)
        elif stage == "late":
            replace_code()
        for rows in (1024, 512):
            runner.partial, runner.out = partial[:rows], out[:rows].fill_(float("nan"))
            assert torch.all(runner.forward(torch.ones_like(runner.out)) == 10)

    runner.partial, runner.out = partial, out.fill_(float("nan"))
    if stage == "pre" and target != "apply":
        hooks.install_moe(type(runner), runner.aiter)
    assert torch.all(runner.forward(torch.ones_like(out)) == 3)
    assert calls == ["native", "native", "fused"]


def test_nested_native_runner_cannot_defer_into_parent(monkeypatch, reduction_case):
    runner, calls, hooks = reduction_case
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    hooks.install_moe(type(runner), runner.aiter)
    x = torch.ones_like(runner.out)
    nested = copy.copy(runner)
    nested.routed_scaling_factor = 0.5
    nested.out = torch.full_like(x, float("nan"))
    results = []
    runner.before_reduce = lambda: results.append(nested.forward(x))
    assert torch.all(runner.forward(x) == 3)
    assert torch.all(results[0] == 3)
    assert calls == ["native", "fused"]


def test_master_off_does_not_defer_or_fuse_reduction(monkeypatch, reduction_case):
    runner, calls, hooks = reduction_case
    hooks.install_moe(type(runner), runner.aiter)
    for master in ("1", "0", "1"):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
        assert torch.all(runner.forward(torch.ones_like(runner.out)) == 3)
    assert calls == ["fused", "native", "fused"]
    # The input was already deferred when the master changed. Flush it once.
    runner.out.fill_(float("nan"))
    runner.after_reduce = lambda: monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert torch.all(runner.forward(torch.ones_like(runner.out)) == 3)
    assert calls == ["fused", "native", "fused", "native"]
