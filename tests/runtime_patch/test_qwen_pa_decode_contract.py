"""CPU/Torch regressions for PA integration, never executing native code.

The complete Python implementation and adapters are loaded from this checkout.
Only the optional vLLM imports, device identity and kernel boundary are replaced.
These tests prove wrapper/loader behavior, not numerical validity of the GPU FA.
"""
from __future__ import annotations

from contextlib import nullcontext
import functools
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from types import BuiltinFunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
PA = ROOT / "vllm_hcu/ops/qwen_pa_decode.py"


def _module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    parent, _, attr = name.rpartition(".")
    if parent in sys.modules:
        monkeypatch.setattr(sys.modules[parent], attr, module, raising=False)
    return module


def _load_subject(monkeypatch):
    """Isolate imports without replacing the code or its shared master policy."""
    for name, directory in [
        ("vllm_hcu", ROOT / "vllm_hcu"),
        ("vllm_hcu.ops", ROOT / "vllm_hcu/ops"),
        ("vllm_hcu.platforms", ROOT / "vllm_hcu/platforms"),
        ("vllm_hcu.patch", ROOT / "vllm_hcu/patch"),
        ("vllm_hcu.patch.worker", ROOT / "vllm_hcu/patch/worker"),
        ("vllm_hcu.patch.worker.op_opt", ROOT / "vllm_hcu/patch/worker/op_opt"),
    ]:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        monkeypatch.setitem(sys.modules, name, package)
    _module(monkeypatch, "vllm_hcu.platforms.envs", ROOT / "vllm_hcu/platforms/envs.py")
    logger = ModuleType("vllm.logger")
    log = SimpleNamespace(**{name: (lambda *a, **k: None) for name in
        ["info", "info_once", "warning", "warning_once", "error", "exception", "debug"]})
    logger.init_logger = lambda *a, **k: log
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.logger", logger)
    subject = _module(monkeypatch, "vllm_hcu.ops.qwen_pa_decode", PA)
    common = ROOT / "vllm_hcu/patch/worker/op_opt/_common.py"
    _module(monkeypatch, "vllm_hcu.patch.worker.op_opt._common", common)
    adapters = []
    for stem in ("patch_qwen_pa_decode_backend", "patch_qwen_pa_decode_interface",
                 "patch_qwen_pa_decode_route"):
        adapters.append(_module(monkeypatch, "vllm_hcu.patch.worker.op_opt." + stem,
                                common.with_name(stem + ".py")))
    return subject, adapters


@pytest.fixture
def subject(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE", "1")
    monkeypatch.delenv("VLLM_HCU_QWEN_PA_DECODE_MANIFEST", raising=False)
    monkeypatch.delenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_AFTER", raising=False)
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE", "0")
    return _load_subject(monkeypatch)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("master,feature,enabled", [
    (None, None, False), ("1", "0", False), ("0", "1", False), (None, "1", True),
])
def test_all_callbacks_honor_master_and_keep_pa_opt_in(subject, monkeypatch, index,
                                                      master, feature, enabled):
    runtime, adapters = subject
    for name, value in [("VLLM_HCU_USE_CUSTOM_OPS", master),
                        ("VLLM_HCU_QWEN_PA_DECODE", feature)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    calls = []
    installer = ["install_backend", "install_interface", "install_standalone_route"][index]
    monkeypatch.setattr(runtime, installer, lambda *a: calls.append(a))
    adapter = adapters[index]
    target = ModuleType(adapter.TARGET_MODULE)
    before = dict(vars(target))
    assert runtime.enabled() is enabled
    assert adapter.apply_to_module(target) is enabled
    if enabled:
        assert not adapter.apply_to_module(target)
        assert calls == ([()] if installer == "install_interface" else [(target,)])
    else:
        assert not calls
        assert vars(target) == before


@pytest.mark.parametrize("index", [0, 1, 2])
def test_master_off_does_not_leave_installation_marker(subject, monkeypatch, index):
    runtime, adapters = subject
    adapter = adapters[index]
    target = ModuleType(adapter.TARGET_MODULE)
    calls = []
    name = ["install_backend", "install_interface", "install_standalone_route"][index]
    monkeypatch.setattr(runtime, name, lambda *a: calls.append(a))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not adapter.apply_to_module(target)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert adapter.apply_to_module(target)
    assert len(calls) == 1


def test_registration_never_loads_the_extension(subject, monkeypatch):
    runtime, _ = subject
    loads = []

    def forbidden_load():
        loads.append(True)
        pytest.fail("Registration must not load a candidate before device qualification")

    monkeypatch.setattr(runtime, "extension", forbidden_load)
    native = ModuleType("flash_attn_2_cuda")
    native.paged_attention = _cpu_native(lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "flash_attn_2_cuda", native)
    backend = SimpleNamespace(FlashAttentionImpl=type("Impl", (), {"forward": lambda *a: None}))
    route = _cpu_route(monkeypatch, lambda arguments: arguments["out"])
    runtime.install_backend(backend)
    runtime.install_interface()
    runtime.install_standalone_route(route)
    assert native.paged_attention._qwen36_decode512
    assert route._run_stride_aware_paged_attention._qwen36_standalone_pa512
    assert not loads


def _cpu_native(reference):
    # Model a builtin extension entry while exercising the real owner check.
    return Mock(spec=BuiltinFunctionType, __name__="paged_attention",
                __qualname__="paged_attention", side_effect=reference)


def _cpu_route(monkeypatch, reference):
    def _run_stride_aware_paged_attention(arguments, _reference=reference):
        return _reference(arguments)

    route = sys.modules[__name__]
    monkeypatch.setattr(route, "_run_stride_aware_paged_attention",
                        _run_stride_aware_paged_attention, raising=False)
    return route


@pytest.mark.parametrize("commit,library", [
    ("eb616c4b452c360dd63cc0e9f702ea8ae36bbf65",
     "c626f4596b3af9c342bd824ffacebe5cbfb74a93ab64b509fe0767d14d3ff4cc"),
    ("f68c1a8dd163701a729d4c4adaeb2d552b7c5b6b",
     "4735927f575674dcef6b20b8778f6c6c4a0258289abc4ecc43e9c7f26f4b2815"),
])
@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("standalone", [False, True])
def test_known_fp16_probability_builds_retain_each_original(subject, monkeypatch,
                                                           tmp_path, commit, library, capturing, standalone):
    runtime, _ = subject
    manifest = tmp_path / "old_precision.json"
    manifest.write_text(json.dumps(dict(fa_commit=commit,library_sha256=library,
                                        library="must_not_read.so",function="forward_precise_fp32_partial")))
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_MANIFEST",str(manifest))
    with pytest.raises(runtime.PAUnavailable,match="precision entry"):
        runtime.qualified_proof()
    monkeypatch.setattr(runtime,"_device_key",lambda device:torch.device("cuda",0))
    monkeypatch.setattr(runtime, "supported_device", lambda device: True)
    monkeypatch.setattr(runtime, "_native_supported", lambda args: True)
    monkeypatch.setattr(runtime, "_standalone_route_supported", lambda arguments: True)
    monkeypatch.setattr(torch.cuda,"device",lambda *a,**k:nullcontext())
    monkeypatch.setattr(torch.cuda,"current_stream",lambda *a,**k:SimpleNamespace(cuda_stream=17))
    monkeypatch.setattr(torch.cuda,"is_current_stream_capturing",lambda:capturing)
    monkeypatch.setattr(runtime.importlib.util,"spec_from_file_location",lambda *a,**k:pytest.fail("Unqualified legacy library must not be loaded"))
    selected=[]
    arguments=_inputs(output_rank=3 if standalone else 4)
    def original(*args):
        value=args[0] if not standalone else args[0]['out']
        selected.append(value);value.fill_(.0603975)
        return value if standalone else None
    if standalone:
        parameters=dict(q=arguments[1][:,0],out=arguments[0])
        route = _cpu_route(monkeypatch, original)
        runtime.install_standalone_route(route)
        assert route._run_stride_aware_paged_attention(parameters) is arguments[0]
    else:
        native=ModuleType("flash_attn_2_cuda");native.paged_attention=_cpu_native(original)
        monkeypatch.setitem(sys.modules,"flash_attn_2_cuda",native)
        runtime.install_interface();assert native.paged_attention(*arguments) is None
    assert len(selected)==1 and not runtime._workspaces
    assert not runtime._standalone_precision_qualified(arguments[1].device)


def test_unprepared_precision_refusal_never_reads_a_library(subject, monkeypatch):
    runtime, _ = subject
    monkeypatch.setattr(runtime,"qualified_proof",lambda:pytest.fail("No hash/load in prepared precision lookup"))
    assert not runtime._standalone_precision_qualified(torch.device("cuda",0))


@pytest.fixture
def device_protocol(monkeypatch):
    return _module(monkeypatch, "pa_device_protocol",
                   Path(__file__).with_name("test_qwen_pa_decode_device.py"))


def test_core_equivalence_protocol_records_math_error_without_relaxing_pa_gate(device_protocol):
    device = device_protocol
    arguments = _inputs(lengths=(2,))
    arguments[1].zero_()
    values = torch.zeros(arguments[3].shape, dtype=torch.bfloat16)
    values[:, :, 0] = 1
    values[:, :, 1] = -1
    arguments[3].view(torch.uint8).copy_(values.to(torch.float8_e5m2).view(torch.uint8))
    pages = SimpleNamespace(batch=1,host_lengths=[2],q=arguments[1],k=arguments[2],v=arguments[3],table=arguments[5])
    core = torch.full((1,16,256), .01, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        device.Pages.oracle(pages, core, core.clone())  # PA default numeric gate is unchanged.
    records = device.Pages.oracle(pages, core, core.clone(), require_candidate_numeric=False)
    assert records[0]["original_Core_bitwise_equal"]
    assert not records[0]["independent_numeric_gate_required"]
    assert records[0]["source"] == "retained_Core"
    assert len(records[0]["fp64_diagnostics"]) == 16
    assert all(not item["pointwise_fp64"] for item in records[0]["fp64_diagnostics"])
    with pytest.raises(AssertionError, match="differs from its saved original"):
        device.Pages.oracle(pages, core, torch.zeros_like(core), require_candidate_numeric=False)
    with pytest.raises(AssertionError, match="differs from its saved original"):
        device.Pages.oracle(pages, torch.zeros_like(core), -torch.zeros_like(core),
                            require_candidate_numeric=False)  # Float equality would miss signed-zero changes.


@pytest.mark.parametrize("mode", ["unapproved_identity", "approved_identity_wrong_bytes"])
def test_invalid_extension_identity_is_rejected_before_any_loader(subject, monkeypatch, tmp_path, mode):
    runtime, _ = subject
    library = tmp_path / "not_a_native_library.so"
    library.write_bytes(b"Deliberately not executable; refusal input only.")
    approved = mode == "approved_identity_wrong_bytes"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "fa_commit": "96fe836ccb72a2ffe725b749ec274a0acef1b42c" if approved else "unapproved",
        "library_sha256": "6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac",
        "function": "forward_precise_bf16_residual",
        "library": library.name,
    }))
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_MANIFEST", str(manifest))
    attempts = []

    def loader_trap(*a, **k):
        attempts.append(True)
        raise AssertionError("No loader may receive rejected bytes")

    monkeypatch.setattr(runtime.importlib.util, "spec_from_file_location", loader_trap)
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        runtime.qualified_proof()
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        runtime.extension()
    assert not attempts


@pytest.mark.parametrize("optimization", ["-O", "-OO"])
def test_identity_rejection_is_unchanged_by_python_optimization(tmp_path, optimization):
    library = tmp_path / "refusal_only.so"
    library.write_bytes(b"Never load these bytes.")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "fa_commit": "f68c1a8dd163701a729d4c4adaeb2d552b7c5b6b",
        "library_sha256": "4735927f575674dcef6b20b8778f6c6c4a0258289abc4ecc43e9c7f26f4b2815",
        "library": library.name,
    }))
    program = r"""
import os, runpy, sys
import pytest
namespace = runpy.run_path(sys.argv[1])
with pytest.MonkeyPatch.context() as patch:
    runtime, _ = namespace['_load_subject'](patch)
    patch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    patch.setenv('VLLM_HCU_QWEN_PA_DECODE', '1')
    patch.setenv('VLLM_HCU_QWEN_PA_DECODE_MANIFEST', sys.argv[2])
    calls = []
    def trap(*a, **k):
        calls.append(1)
        raise RuntimeError('Loader was reached')
    patch.setattr(runtime.importlib.util, 'spec_from_file_location', trap)
    try:
        runtime.qualified_proof()
    except (RuntimeError, ValueError, KeyError) as error:
        if calls:
            raise SystemExit('Rejected bytes reached a loader')
        print('explicit_identity_rejection', type(error).__name__)
    else:
        raise SystemExit('Missing explicit identity rejection')
"""
    result = subprocess.run(
        [sys.executable, optimization, "-B", "-c", program, str(Path(__file__).resolve()), str(manifest)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90,
    )
    # Preserve the success marker without exposing child logs in a failure report.
    status = result.returncode
    rejected = b"explicit_identity_rejection " in result.stdout
    del result
    assert status == 0 and rejected, f"PA identity rejection check failed under {optimization}"


def _inputs(lengths=(7, 10), output_rank=4, output=True):
    batch = len(lengths)
    upper = max(1, max(lengths))
    columns = (upper + 63) // 64
    query = torch.full((batch, 2, 16, 256), 2., dtype=torch.bfloat16)[:, :1]
    storage = torch.empty((max(1, columns), 2, 2, 64, 256), dtype=torch.float8_e5m2)
    storage.view(torch.uint8).zero_()
    key, value = storage[:, 0], storage[:, 1]
    table = torch.zeros((batch, columns), dtype=torch.int32)
    lens = torch.tensor(lengths, dtype=torch.int32)
    shape = (batch, 1, 16, 256) if output_rank == 4 else (batch, 16, 256)
    out = torch.full(shape, 9., dtype=torch.bfloat16) if output else None
    return [out, query, key, value, .0625, table, lens, None, "", None, None, None,
            upper, None, 1, -1, -1, True]


@pytest.mark.parametrize("batch", [1, 2, 64])
@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("decorated", [False, True])
def test_pa_keeps_preinstalled_proxy(subject, monkeypatch, batch, standalone, decorated):
    runtime, _ = subject
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True))
    monkeypatch.setattr(runtime, "supported_device", lambda device: True)
    monkeypatch.setattr(runtime, "_candidate_resources", lambda device: pytest.fail("bypassed proxy"))
    monkeypatch.setattr(runtime, "_unit_scales", runtime.contextvars.ContextVar("unit", default=True))
    args = _inputs((10,) * batch, output_rank=3)
    out, q, k, v, _, table, lengths = args[:7]
    if standalone:
        target = ModuleType("vllm_hcu.v1.attention.backends.fa_utils")
        name = "_run_stride_aware_paged_attention"
        params = dict(q=q[:, 0], k=k, v=v, out=out, block_table=table, seqused_k=lengths,
                      max_seqlen_k=args[12], max_seqlen_q=1, layout="bhsd", causal=True,
                      cu_seqlens_q=torch.arange(batch + 1, dtype=torch.int32))
        assert runtime._standalone_route_supported(params)
        arguments = (params,)
    else:
        target = ModuleType("flash_attn_2_cuda")
        monkeypatch.setitem(sys.modules, target.__name__, target)
        name = "paged_attention"
        assert runtime._native_supported(tuple(args))
        arguments = args

    def original(*inputs):
        result = inputs[0]["out"] if standalone else inputs[0]
        result.fill_(2)
        return result if standalone else None

    def proxy(*inputs):
        result = original(*inputs)
        out.add_(7)
        return result

    if decorated:
        functools.update_wrapper(proxy, original)
    setattr(target, name, proxy)
    if standalone:
        runtime.install_standalone_route(target)
    else:
        runtime.install_interface()
    assert getattr(target, name) is proxy
    out.zero_()
    assert getattr(target, name)(*arguments) is (out if standalone else None)
    assert torch.all(out == 9)


@pytest.fixture
def calls(subject, monkeypatch):
    """Exercise the real wrappers with CPU buffers and a non-native operator."""
    runtime, _ = subject
    state = SimpleNamespace(reference=[], candidate=[], mode="good", reference_mode="good",
                            captures=False, raw_native_calls=0,
                            real_resources=runtime._candidate_resources,
                            real_proof=runtime.qualified_proof)
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.captures)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=17))
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    monkeypatch.setattr(runtime, "_native_supported", lambda arguments: True)
    monkeypatch.setattr(runtime, "_standalone_route_supported", lambda arguments: True)
    # These isolated buffer/audit tests model a future numerically qualified
    # operator; the real approved-library refusal is checked independently.
    monkeypatch.setattr(runtime, "_standalone_precision_qualified", lambda device: True)
    monkeypatch.setattr(runtime, "capture_failure", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "qualified_proof", lambda: ({
        "fa_commit": "96fe836ccb72a2ffe725b749ec274a0acef1b42c",
        "library_sha256": "6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac",
        "function": "forward_precise_bf16_residual",
    }, PA))

    def write(out, lengths, mode, values=2.):
        view = out.reshape(len(lengths), 16, 256)
        for row, length in enumerate(lengths.tolist()):
            if length > 0 and mode != "noop" and (mode != "partial" or row == 0):
                value = values[row] if isinstance(values, torch.Tensor) else values
                view[row].copy_(torch.broadcast_to(torch.as_tensor(value, dtype=out.dtype), (16, 256)))

    def reference(*arguments):
        out, *rest = arguments
        state.reference.append(dict(out=out, initial_nan=bool(torch.isnan(out).all())))
        write(out, arguments[6], state.reference_mode)

    def forward(out, query, key, value, table, lengths, upper, partition, workspace):
        assert partition == 512
        state.candidate.append(dict(out=out, initial_nan=bool(torch.isnan(out).all()),
                                    q=query.clone(), workspace=workspace))
        write(out, lengths, state.mode)
        return out

    native = ModuleType("flash_attn_2_cuda")
    native.paged_attention = _cpu_native(reference)
    monkeypatch.setitem(sys.modules, "flash_attn_2_cuda", native)
    operator = SimpleNamespace(forward=forward,fa_commit="96fe836ccb72a2ffe725b749ec274a0acef1b42c",
                               library_sha256="6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac",
                               entry="forward_precise_bf16_residual",arch="gfx936")
    workspace = torch.empty(1, dtype=torch.uint8)
    monkeypatch.setattr(runtime, "_candidate_resources", lambda device: (operator, workspace))
    token = runtime._unit_scales.set(True)
    yield runtime, native, state, operator, workspace, write
    runtime._unit_scales.reset(token)


@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("mode", ["noop", "partial", "good"])
def test_audit_poison_is_independent_of_reference_and_detects_missing_writes(calls, rank, mode):
    runtime, native, state, _, _, _ = calls
    state.mode = mode
    arguments = _inputs(output_rank=rank)
    caller = arguments[0]
    runtime.install_interface()
    if mode == "good":
        assert native.paged_attention(*arguments) is None
        assert torch.equal(caller, torch.full_like(caller, 2))
    else:
        with pytest.raises((RuntimeError, AssertionError)):
            native.paged_attention(*arguments)
        assert torch.equal(caller, torch.full_like(caller, 9)), "Failed audit must not publish reference/partial output"
    assert len(state.reference) == len(state.candidate) == 1
    reference, candidate = state.reference[0], state.candidate[0]
    assert reference["initial_nan"] and candidate["initial_nan"]
    assert len({caller.untyped_storage().data_ptr(), reference["out"].untyped_storage().data_ptr(),
                candidate["out"].untyped_storage().data_ptr()}) == 3
    assert reference["out"].ndim == rank, "Preserve original native output ABI"


@pytest.mark.parametrize("mode", ["noop", "partial"])
def test_reference_missing_writes_are_rejected_as_well(calls, mode):
    runtime, native, state, _, _, _ = calls
    state.reference_mode = mode
    arguments = _inputs()
    runtime.install_interface()
    with pytest.raises((RuntimeError, AssertionError)):
        native.paged_attention(*arguments)
    assert torch.equal(arguments[0], torch.full_like(arguments[0], 9))


def test_capture_executes_candidate_without_audit_cpu_readback(calls, monkeypatch):
    runtime, native, state, _, _, _ = calls
    state.captures = True
    monkeypatch.setattr(runtime, "_audit_outputs", lambda *a, **k: pytest.fail("No audit inside capture"))
    runtime.install_interface()
    arguments = _inputs()
    native.paged_attention(*arguments)
    assert not state.reference
    assert len(state.candidate) == 1
    assert torch.equal(arguments[0], torch.full_like(arguments[0], 2))


def test_unprepared_candidate_keeps_original_callable_available(calls, monkeypatch):
    runtime, native, state, _, _, _ = calls
    monkeypatch.setattr(runtime, "_candidate_resources", lambda device: None)
    runtime.install_interface()
    arguments = _inputs()
    native.paged_attention(*arguments)
    assert len(state.reference) == 1 and not state.candidate
    assert torch.equal(arguments[0], torch.full_like(arguments[0], 2))


@pytest.mark.parametrize("supported", [False, True])
def test_unsupported_device_or_missing_manifest_uses_real_preparation_fallback(calls, monkeypatch, supported):
    runtime, native, state, _, _, _ = calls
    monkeypatch.setattr(runtime, "_candidate_resources", state.real_resources)
    monkeypatch.setattr(runtime, "qualified_proof", state.real_proof)
    monkeypatch.setattr(runtime, "supported_device", lambda device: supported)
    monkeypatch.setattr(runtime,"_device_key",lambda device:torch.device("cuda",0))
    attempts = []
    original_loader = runtime.extension

    def extension():
        attempts.append(True)
        return original_loader()

    monkeypatch.setattr(runtime, "extension", extension)
    monkeypatch.setattr(runtime.importlib.util, "spec_from_file_location",
                        lambda *a, **k: pytest.fail("Missing manifest must never reach a loader"))
    runtime.install_interface()
    arguments = _inputs()
    for _ in range(2):
        assert native.paged_attention(*arguments) is None
    assert len(state.reference) == 2 and not state.candidate
    assert len(attempts) == (1 if supported else 0), "Unavailable preparation must be cached"
    assert torch.equal(arguments[0], torch.full_like(arguments[0], 2))


def test_unprepared_capture_falls_back_without_loading_or_allocating(calls, monkeypatch):
    runtime, native, state, _, _, _ = calls
    monkeypatch.setattr(runtime, "_candidate_resources", state.real_resources)
    state.captures = True
    monkeypatch.setattr(runtime, "prepare_for_stream", lambda device: pytest.fail("No prepare inside capture"))
    runtime.install_interface()
    native.paged_attention(*_inputs())
    assert len(state.reference) == 1 and not state.candidate
    assert not runtime._workspaces and not runtime._prepared_operators


def test_execution_failure_is_not_retried_through_reference(calls, monkeypatch):
    runtime, native, state, operator, _, _ = calls
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT", "0")

    def failure(*a, **k):
        raise RuntimeError("Synthetic candidate launch failure")

    operator.forward = failure
    runtime.install_interface()
    with pytest.raises(RuntimeError, match="Synthetic candidate launch failure"):
        native.paged_attention(*_inputs())
    assert not state.reference, "A launch failure must not be hidden by fallback recomputation"


def test_prepare_owns_stable_separate_stream_workspaces_and_never_allocates_in_capture(subject, monkeypatch):
    runtime, _ = subject
    device = torch.device("cuda", 0)
    state = SimpleNamespace(stream=11, capture=False, loads=0, allocations=0)
    monkeypatch.setattr(runtime, "supported_device", lambda candidate: True)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=state.stream))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capture)
    monkeypatch.setattr(runtime, "_workspace_bytes", 128)  # No native kernel; test allocation ownership only.
    operator = SimpleNamespace(forward_precise_bf16_residual=lambda *a: None)
    monkeypatch.setattr(runtime,"_device_arch",lambda device:"gfx936")
    monkeypatch.setattr(runtime,"qualified_proof",lambda:({"fa_commit":"96fe836ccb72a2ffe725b749ec274a0acef1b42c",
        "library_sha256":"6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac",
        "function":"forward_precise_bf16_residual"},PA))

    def loader():
        state.loads += 1
        return operator

    empty = torch.empty

    def allocate(*a, **k):
        state.allocations += 1
        assert not state.capture
        k["device"] = "cpu"
        return empty(*a, **k)

    monkeypatch.setattr(runtime, "extension", loader)
    monkeypatch.setattr(torch, "empty", allocate)
    assert runtime.prepare_for_stream(device)
    first = runtime._workspaces[(device, 11)]
    assert runtime.prepare_for_stream(device)
    assert runtime._workspaces[(device, 11)] is first
    state.stream = 22
    assert runtime.prepare_for_stream(device)
    second = runtime._workspaces[(device, 22)]
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    assert state.loads == 1 and state.allocations == 2
    state.capture = True
    assert runtime.prepare_for_stream(device)
    state.stream = 33
    assert not runtime.prepare_for_stream(device)
    assert state.loads == 1 and state.allocations == 2


def test_multiple_worker_or_overlapping_owner_disables_graph_candidate(subject):
    runtime, _ = subject
    device = torch.device("cuda", 0)
    runtime.configure_worker(device, allow_graphs=True)
    assert runtime.graph_preparation_allowed(device)
    runtime.configure_worker(device, allow_graphs=True)
    assert not runtime.graph_preparation_allowed(device)
    other = torch.device("cuda", 1)
    runtime.configure_worker(other, allow_graphs=False)
    assert not runtime.graph_preparation_allowed(other)


def test_profile_workspace_release_syncs_and_preserves_production_owners(subject, monkeypatch):
    runtime, _ = subject
    device, other = torch.device("cuda", 0), torch.device("cuda", 1)
    first, temporary, unrelated = [torch.empty(8, dtype=torch.uint8) for _ in range(3)]
    runtime._workspaces.update({(device, 11): first, (device, 22): temporary, (other, 33): unrelated})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: synced.append((d, (device, 22) in runtime._workspaces)))
    keep = runtime.snapshot_prepared_streams(other)
    assert keep == frozenset({33})
    runtime.release_profile_workspaces(device, frozenset({11}))
    assert synced == [(device, True)], "GPU completion boundary must precede dropping a workspace owner"
    assert runtime._workspaces == {(device, 11): first, (other, 33): unrelated}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError):
        runtime.release_profile_workspaces(device, frozenset())
    assert len(synced) == 1 and runtime._workspaces[(device, 11)] is first


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize("tail", [False, True])
def test_device_case_releases_temporary_stream_on_early_failure(
    calls, device_protocol, monkeypatch, tmp_path, standalone, tail,
):
    pa, native, *_ = calls
    device = torch.device("cuda", 0)
    pa._workspaces[device, 11] = object()
    failure = RuntimeError("before graph creation")
    synced, samples = [], []

    def fail(*args):
        pa._workspaces[device, 22] = object()
        raise failure

    def synchronize(owner):
        synced.append((owner, pa.snapshot_prepared_streams(owner)))

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(pa, "_native_supported", fail)
    monkeypatch.setattr(pa, "_standalone_route_supported", fail)
    pages = SimpleNamespace(
        batch=1, initial=[512], rank=3 if standalone else 4, interleaved=standalone,
        pool=64, large=False, std=.0625, k=torch.empty(1), out=torch.empty(1),
        q_storage=SimpleNamespace(zero_=fail), arguments=lambda scales: {},
        native_args=lambda: (), failure_sample=samples.append,
    )
    monkeypatch.setattr(device_protocol, "Pages", lambda *args: pages)
    runtime = dict(pa=pa, device=device, output=tmp_path, launches=[],
                   native=native, raw=native.paged_attention, fallback=lambda args: None,
                   fa_utils=SimpleNamespace(_run_stride_aware_paged_attention=None))
    with pytest.raises(RuntimeError) as caught:
        if tail:
            device_protocol.exercise_tail(runtime, monkeypatch, standalone)
        else:
            device_protocol.exercise(runtime, pages, "early", standalone)
    assert caught.value is failure
    assert synced == [(device, {11, 22})]
    assert pa.snapshot_prepared_streams(device) == {11}
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert not report["qualified"]
    if not tail:
        assert str(failure) in report["failure"]
        assert samples == [tmp_path / "early_failed_sample.pt"]


@pytest.mark.parametrize("case", ["valid", "table_batch", "length_batch", "scale", "descale",
                                  "alias", "strides", "table_noncontiguous", "upper",
                                  "q_stride_i32", "kv_stride_i32", "table_columns_i32", "scale_tensor"])
def test_real_native_guard_rejects_unsupported_metadata_before_execution(subject, monkeypatch, case):
    runtime, _ = subject
    arguments = _inputs(lengths=(7, 513))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(runtime, "supported_device", lambda device: True)
    token = runtime._unit_scales.set(True)
    try:
        assert runtime._native_supported(tuple(arguments)), "Control fixture must satisfy the real guard"
        if case == "table_batch":
            arguments[5] = arguments[5][:1]
        elif case == "length_batch":
            arguments[6] = arguments[6][:1]
        elif case == "scale":
            arguments[4] = .125
        elif case == "descale":
            arguments[10] = torch.ones(1)
        elif case == "alias":
            arguments[1] = arguments[1].contiguous()
            arguments[0] = arguments[1]
        elif case == "strides":
            arguments[3] = arguments[3].contiguous()
        elif case == "table_noncontiguous":
            arguments[5] = torch.zeros((2, arguments[5].shape[1]+1), dtype=torch.int32)[:, :-1]
        elif case == "upper":
            arguments[12] = 40961
        elif case in ("q_stride_i32","kv_stride_i32"):
            class WideStride(torch.Tensor):
                def stride(self,dim=None):
                    values=list(super().stride());values[0]=2**31
                    return tuple(values) if dim is None else values[dim]
            if case == "q_stride_i32":arguments[1]=arguments[1].as_subclass(WideStride)
            else:arguments[2],arguments[3]=arguments[2].as_subclass(WideStride),arguments[3].as_subclass(WideStride)
        elif case == "table_columns_i32":
            class WideColumns(torch.Tensor):
                @property
                def shape(self):return (2,2**31)
            arguments[5]=arguments[5].as_subclass(WideColumns)
        elif case == "scale_tensor":
            arguments[4]=torch.tensor(.0625)
        assert runtime._native_supported(tuple(arguments)) is (case == "valid")
    finally:
        runtime._unit_scales.reset(token)


def test_fp64_adjudication_uses_original_scales_and_preserves_raw_fp8_evidence(subject, monkeypatch, tmp_path):
    runtime, _ = subject
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_ORACLE", "1")
    monkeypatch.setenv("VLLM_HCU_QWEN_PA_DECODE_AUDIT_CAPTURE", str(tmp_path))
    arguments = _inputs(lengths=(2,))
    arguments[1].zero_()
    arguments[1][..., 0] = 1
    key = torch.zeros(arguments[2].shape, dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    key[:, :, 1, 0] = 16
    value[:, :, 1, :] = 2
    arguments[2].view(torch.uint8).copy_(key.to(torch.float8_e5m2).view(torch.uint8))
    arguments[3].view(torch.uint8).copy_(value.to(torch.float8_e5m2).view(torch.uint8))
    arguments[10] = torch.tensor([.5], dtype=torch.float32)
    arguments[11] = torch.tensor([.5], dtype=torch.float32)
    truth = 1 / (1 + math.exp(-.5))
    expected = torch.zeros_like(arguments[0])
    candidate = torch.full_like(expected, truth)
    assert runtime.adjudicate_fp64(tuple(arguments), expected, candidate)
    verdict = json.loads((tmp_path / "oracle_decisions.jsonl").read_text())
    assert verdict["passed"] and len(verdict["heads"]) == 16
    for head in verdict["heads"]:
        assert head["passed"] and head["candidate_l2"] < head["native_l2"]
        evidence = torch.load(tmp_path / head["evidence"], weights_only=True)
        assert torch.allclose(evidence["fp64"], torch.full((256,), truth, dtype=torch.float64), atol=1e-12, rtol=0)
        raw_key = evidence["key_e5m2_bytes"].view(torch.float8_e5m2).float()
        raw_value = evidence["value_e5m2_bytes"].view(torch.float8_e5m2).float()
        assert raw_key[1, 0] == 16 and torch.equal(raw_value[1], torch.full((256,), 2.))
        assert evidence["descales"]["k"].item() == evidence["descales"]["v"].item() == .5


@pytest.mark.parametrize("alias", [None, "k_descale", "v_descale"])
def test_real_standalone_guard_rejects_output_overlapping_descale(subject, monkeypatch, alias):
    runtime, _ = subject
    arguments = _inputs(output_rank=3)

    class CudaIdentityQuery(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    query = arguments[1].squeeze(1).as_subclass(CudaIdentityQuery)
    assert query.device.type == "cpu", "Only identity is substituted; no accelerator data exists"
    parameters = dict(q=query, k=arguments[2], v=arguments[3], out=arguments[0],
                      block_table=arguments[5], seqused_k=arguments[6], max_seqlen_k=arguments[12],
                      max_seqlen_q=1, layout="bhsd", causal=True,
                      k_descale=torch.ones(1), v_descale=torch.ones(1))
    monkeypatch.setattr(runtime, "supported_device", lambda device: True)
    token = runtime._unit_scales.set(True)
    bindings = runtime._unit_scale_tensors.set((parameters["k_descale"],parameters["v_descale"]))
    try:
        assert runtime._standalone_route_supported(parameters), "Independent scalar control must be admitted"
        if alias:
            parameters[alias] = parameters["out"].flatten()[:1]
        assert runtime._standalone_route_supported(parameters) is (alias is None)
    finally:
        runtime._unit_scale_tensors.reset(bindings)
        runtime._unit_scales.reset(token)


@pytest.mark.parametrize("supplied_output", [False, True])
@pytest.mark.parametrize("lengths", [(0, 7, 513), (0, 0)])
def test_standalone_audits_saved_stride_aware_unit_scale_and_zero_contract(
    calls, monkeypatch, supplied_output, lengths,
):
    runtime, native, state, operator, _, write = calls
    arguments = _inputs(lengths=lengths, output_rank=3, output=supplied_output)
    query = arguments[1].squeeze(1)
    key_scale, value_scale = torch.tensor([1.]), torch.tensor([1.])
    parameters = dict(q=query, k=arguments[2], v=arguments[3], out=arguments[0],
                      block_table=arguments[5], seqused_k=arguments[6], max_seqlen_k=arguments[12],
                      cu_seqlens_q=torch.arange(len(lengths)+1, dtype=torch.int32),
                      max_seqlen_q=1, layout="bhsd", causal=True, k_descale=key_scale,
                      v_descale=value_scale, q_descale=None)
    saved = []

    def forbidden_raw_native(*a, **k):
        state.raw_native_calls += 1
        pytest.fail("Stride-aware standalone reference must not call raw native")

    native.paged_attention = forbidden_raw_native

    def fallback(original):
        assert original["q"] is query
        assert original["k_descale"] is key_scale and original["v_descale"] is value_scale
        output = original["out"]
        saved.append(dict(out=output, initial_nan=bool(torch.isnan(output).all())))
        values = (query[..., :1].float()*key_scale+1)*value_scale
        write(output, original["seqused_k"], "good", values.to(output.dtype))
        output.masked_fill_(original["seqused_k"][:, None, None] == 0, 0)
        return output

    def forward(out, q, k, v, table, lens, upper, partition, workspace):
        state.candidate.append(dict(out=out, initial_nan=bool(torch.isnan(out).all()), q=q.clone()))
        write(out, lens, "good", q[:, 0, :, :1]+1)
        return out

    operator.forward = forward
    route = _cpu_route(monkeypatch, fallback)
    runtime.install_standalone_route(route)
    produced = route._run_stride_aware_paged_attention(parameters)
    if supplied_output:
        assert produced is parameters["out"]
    assert produced.shape == query.shape
    assert torch.equal(produced, torch.tensor([0 if n == 0 else 3 for n in lengths],
                                             dtype=produced.dtype)[:, None, None].expand_as(produced))
    assert len(saved) == len(state.candidate) == 1 and not state.raw_native_calls
    assert saved[0]["initial_nan"] and state.candidate[0]["initial_nan"]
    assert saved[0]["out"].untyped_storage().data_ptr() != state.candidate[0]["out"].untyped_storage().data_ptr()


def test_precision_mapping_prepares_only_new_entry_and_capture_reuses_it(subject, monkeypatch):
    runtime, _ = subject
    device = torch.device('cuda', 0)
    state = SimpleNamespace(capture=False)
    monkeypatch.setattr(torch.cuda, 'device', lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: state.capture)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda *a, **k: SimpleNamespace(cuda_stream=7))
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda *a: SimpleNamespace(gcnArchName='gfx936'))
    calls = []
    def precise(*args):calls.append('new')
    def obsolete(*args):pytest.fail('An approved new SO must never select its legacy FP16-P entry')
    module = SimpleNamespace(forward_precise_bf16_residual=precise,forward_precise_fp32_partial=obsolete)
    monkeypatch.setattr(runtime, 'extension', lambda: module)
    monkeypatch.setattr(runtime, 'qualified_proof', lambda: ({
        'fa_commit':'96fe836ccb72a2ffe725b749ec274a0acef1b42c',
        'library_sha256':'6cfed0f531788ac118221708702176260dda4587349fdf12207d2696985d3dac',
        'function':'forward_precise_bf16_residual'},PA))
    assert runtime.prepare_for_device(device)
    record = runtime._prepared_operators[device]
    assert record.forward is precise and record.entry == 'forward_precise_bf16_residual'
    record.forward()
    assert calls == ['new']
    runtime._workspaces[(device,7)] = torch.empty(8,dtype=torch.uint8)
    state.capture = True
    def forbidden(*args, **kwargs):pytest.fail('Capture must not load, hash or query cold device properties')
    monkeypatch.setattr(runtime, 'extension', forbidden)
    monkeypatch.setattr(runtime, 'qualified_proof', forbidden)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    assert runtime.supported_device(device) and runtime.prepare_for_device(device)
    assert runtime._standalone_precision_qualified(device)
    assert runtime._candidate_resources(device)[0] is record
    unknown = torch.device('cuda',1)
    assert not runtime.supported_device(unknown)
    assert not runtime.prepare_for_device(unknown)
    assert runtime._candidate_resources(unknown) is None
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS','0')
    assert runtime._candidate_resources(device) is None


@pytest.mark.parametrize('host_value', [True, None, torch.tensor(1.), 1.])
def test_backend_unit_scope_requires_host_number_and_restores_tensor_binding(subject, host_value):
    runtime, _ = subject
    before = runtime._unit_scales.get(),runtime._unit_scale_tensors.get()
    key,value = torch.ones(1),torch.ones(1)
    observed = []
    def original(self,layer):
        observed.append((runtime._unit_scales.get(),runtime._unit_scale_tensors.get()))
        raise RuntimeError('Original backend exception identity')
    backend = SimpleNamespace(FlashAttentionImpl=type('Impl',(),{'forward':original}))
    runtime.install_backend(backend)
    layer=SimpleNamespace(_k_scale_float=host_value,_v_scale_float=1.,_k_scale=key,_v_scale=value)
    with pytest.raises(RuntimeError,match='Original backend exception identity'):
        backend.FlashAttentionImpl().forward(layer)
    expected = type(host_value) in (int,float) and host_value == 1.
    assert observed[0][0] is expected
    assert observed[0][1] == ((key,value) if expected else (None,None))
    assert (runtime._unit_scales.get(),runtime._unit_scale_tensors.get()) == before


def test_backend_preserves_keyword_only_layer(subject):
    runtime, _ = subject

    def original(self, *, layer, gain):
        assert runtime._unit_scales.get()
        return gain

    backend = SimpleNamespace(FlashAttentionImpl=type("Impl", (), {"forward": original}))
    runtime.install_backend(backend)
    layer = SimpleNamespace(_k_scale_float=1., _v_scale_float=1.)
    assert backend.FlashAttentionImpl().forward(layer=layer, gain=7) == 7
    assert not runtime._unit_scales.get()


@pytest.mark.parametrize('batch,stride,table_numel,expected', [
    (1,4096,1,True), (64,8192,64*640,True), (1,2**31-1,1,True),
    (2,2**31-1-4095,2,True),       # final Q element exactly INT_MAX
    (2,2**31-1-4094,2,False),      # one element beyond the proven bound
    (3,2**30,3,False),            # valid single stride, overflowing row product
    (2,4096,2**31-1,True),
    (2,4096,2**31,False),         # conservative native table numel contract
    (3,8192,3*2**30,False),       # valid single columns, overflowing table rows
    (1,4096,0,False),
])
def test_int32_ABI_row_product_boundaries_without_large_allocations(subject,batch,stride,table_numel,expected):
    runtime,_=subject
    query=SimpleNamespace(shape=(batch,16,256),stride=lambda dim:stride)
    table=SimpleNamespace(numel=lambda:table_numel)
    assert runtime._abi_int32_indices_supported(query,table) is expected


def test_both_real_entries_consult_shared_int32_index_guard(subject,monkeypatch):
    runtime,_=subject
    args=_inputs(output_rank=3)
    parameters=dict(q=args[1][:,0],k=args[2],v=args[3],out=args[0],block_table=args[5],
                    seqused_k=args[6],max_seqlen_k=args[12],max_seqlen_q=1,layout='bhsd',causal=True)
    monkeypatch.setattr(torch.Tensor,'is_cuda',property(lambda tensor:True))
    monkeypatch.setattr(runtime,'supported_device',lambda device:True)
    token=runtime._unit_scales.set(True)
    try:
        assert runtime._native_supported(tuple(args)) and runtime._standalone_route_supported(parameters)
        calls=[]
        monkeypatch.setattr(runtime,'_abi_int32_indices_supported',lambda q,t:(calls.append((q,t)) or False))
        assert not runtime._native_supported(tuple(args))
        assert not runtime._standalone_route_supported(parameters)
        assert len(calls)==2
    finally:runtime._unit_scales.reset(token)


def test_guard_keeps_high_KV_byte_span_metadata_without_allocating_it(subject,monkeypatch):
    """CPU descriptors only; no large backing and no numerical GPU claim."""
    runtime,_=subject
    args=_inputs(output_rank=3)
    class LargeCacheDescriptor(torch.Tensor):
        @property
        def shape(self):return torch.Size((32769,2,64,256))
        def stride(self,dim=None):
            values=(65536,16384,256,1)
            return values if dim is None else values[dim]
        def numel(self):return 32769*2*64*256
        def data_ptr(self):return self.descriptor_pointer
    args[2]=args[2].as_subclass(LargeCacheDescriptor);args[2].descriptor_pointer=2**48
    args[3]=args[3].as_subclass(LargeCacheDescriptor);args[3].descriptor_pointer=2**49
    args[5][0,0]=32768
    assert int(args[5][0,0])*args[2].stride(0)==2**31
    assert (1+sum((n-1)*s for n,s in zip(args[2].shape,args[2].stride())))>2**31
    parameters=dict(q=args[1][:,0],k=args[2],v=args[3],out=args[0],block_table=args[5],
                    seqused_k=args[6],max_seqlen_k=args[12],max_seqlen_q=1,layout='bhsd',causal=True)
    monkeypatch.setattr(torch.Tensor,'is_cuda',property(lambda tensor:True))
    monkeypatch.setattr(runtime,'supported_device',lambda device:True)
    token=runtime._unit_scales.set(True)
    try:
        assert runtime._native_supported(tuple(args))
        assert runtime._standalone_route_supported(parameters)
    finally:runtime._unit_scales.reset(token)
