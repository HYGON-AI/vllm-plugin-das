# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the standalone Qwen4 PLE execution path."""

import builtins
import importlib
import importlib.util
import logging
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def runtime():
    source = Path(__file__).resolve().parents[2] / "adapter_extension/src"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        ops = importlib.import_module("hcu_vllm_das.qwen4.ple_ngram")
        diagnostics = importlib.import_module("hcu_vllm_das.qwen4._diagnostics")
        return {**vars(ops), "_BACKEND": diagnostics._BACKEND}


def _run(runtime, monkeypatch, *, pinned, fail=None):
    names = (runtime["_IDS"], runtime["_PINNED" if pinned else "_EMBEDDING"])
    calls = []

    def operator(name):
        def invoke(*args):
            calls.append(name)
            if fail is not None:
                fail(name)
            args[-2].fill_(1)

        return invoke

    ops = SimpleNamespace(**{name: operator(name) for name in names})
    monkeypatch.setattr(torch.ops, "vllm", ops)
    embedding = SimpleNamespace(
        supports_prefetch=pinned,
        params_dtype=torch.float32,
        embedding_method=SimpleNamespace(lookup_dtype=lambda _: torch.float16),
    )
    layer = SimpleNamespace(
        ngram_embedding=embedding, layer_name="test", ngram_heads=2,
        embedding_dim=4, use_sequence_parallel=False,
    )
    output = runtime["forward"](layer, torch.arange(3), None, None)
    assert calls == list(names)
    assert output.shape == (3, 4)
    assert output.dtype == (torch.float16 if pinned else torch.float32)
    assert torch.all(output == 1)


@pytest.mark.parametrize("pinned", [False, True])
def test_ngram_dispatch(runtime, monkeypatch, pinned):
    _run(runtime, monkeypatch, pinned=pinned)


@pytest.mark.parametrize("op", ["_IDS", "_PINNED", "_EMBEDDING"])
@pytest.mark.parametrize("include_name", [False, True])
def test_ngram_traceback(runtime, monkeypatch, op, include_name):
    def fail(name):
        if name == runtime[op]:
            raise RuntimeError(name if include_name else "kernel unavailable")

    with pytest.raises(RuntimeError) as caught:
        _run(runtime, monkeypatch, pinned=op == "_PINNED", fail=fail)
    output = "".join(traceback.format_exception(caught.value))
    assert runtime["_BACKEND"].search(output) is None
    assert ("<backend>" if include_name else "kernel unavailable") in output


def test_ngram_preserves_oom(runtime, monkeypatch):
    def fail(name):
        raise torch.OutOfMemoryError(name)

    with pytest.raises(torch.OutOfMemoryError, match="<backend>"):
        _run(runtime, monkeypatch, pinned=False, fail=fail)


@pytest.mark.parametrize("op", ["_IDS", "_EMBEDDING", "_PINNED"])
@pytest.mark.parametrize("include_name", [False, True])
def test_compiled_failure_after_warmup(runtime, monkeypatch, op, include_name):
    name = runtime[op]
    fail = False

    def kernel(*args):
        if fail:
            raise RuntimeError(name if include_name else "kernel unavailable")
        args[-2].fill_(3)

    monkeypatch.setattr(torch.ops.vllm, name, kernel, raising=False)
    call = torch.compile(runtime["_call_op"], backend="eager", fullgraph=True)
    ids = torch.arange(3)
    output = torch.zeros(3)
    inputs = (ids, ids, ids) if op == "_IDS" else (ids,)
    call(name, *inputs, output, "test")
    assert torch.all(output == 3)
    fail = True
    with pytest.raises(RuntimeError) as caught:
        call(name, *inputs, output, "test")
    rendered = "".join(traceback.format_exception(caught.value))
    assert runtime["_BACKEND"].search(rendered) is None
    assert ("<backend>" if include_name else "kernel unavailable") in rendered


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
def test_nested_failures(runtime, monkeypatch):
    group = builtins.ExceptionGroup
    sibling = ValueError("invalid input")

    def fail(name):
        raise group("outer", [group("inner", [RuntimeError(name)]), sibling])

    with pytest.raises(group) as caught:
        _run(runtime, monkeypatch, pinned=False, fail=fail)
    assert caught.value.exceptions[1] is sibling
    rendered = "".join(traceback.format_exception(caught.value))
    assert "<backend>" in rendered
    assert runtime["_BACKEND"].search(rendered) is None


def test_clean_chain_is_preserved(runtime, monkeypatch):
    cause = ValueError("invalid input")
    failure = IndexError("out of bounds")

    def fail(name):
        raise failure from cause

    with pytest.raises(IndexError) as caught:
        _run(runtime, monkeypatch, pinned=False, fail=fail)
    assert caught.value is failure
    assert caught.value.__cause__ is cause


@pytest.mark.parametrize("compiled", [False, True])
def test_neutral_error_in_named_kernel(runtime, monkeypatch, compiled):
    name = runtime["_EMBEDDING"]
    fail = False

    def kernel(ids, output, layer):
        if fail:
            raise RuntimeError("kernel unavailable")
        output.fill_(2)

    kernel.__code__ = kernel.__code__.replace(co_name=name)
    monkeypatch.setattr(torch.ops.vllm, name, kernel, raising=False)
    call = runtime["_call_op"]
    if compiled:
        call = torch.compile(call, backend="eager", fullgraph=True)
    ids, output = torch.arange(3), torch.zeros(3)
    call(name, ids, output, "test")
    assert torch.all(output == 2)
    fail = True
    with pytest.raises(RuntimeError, match="kernel unavailable") as caught:
        call(name, ids, output, "test")
    assert name not in "".join(traceback.format_exception(caught.value))


def test_diagnostics_match_standalone_package():
    # These packages ship independently, including in images without the plugin.
    root = Path(__file__).resolve().parents[2]
    plugin = root / "vllm_hcu/patch/_diagnostics.py"
    adapter = root / "adapter_extension/src/hcu_vllm_das/qwen4/_diagnostics.py"
    assert plugin.read_text(encoding="utf-8") == adapter.read_text(encoding="utf-8")


def test_structured_operator_errors(runtime, monkeypatch):
    name = runtime["_IDS"]
    path = f"/plugins/{name}.so"
    for error in (
        FileNotFoundError(2, "not found", path),
        KeyError(name),
        ModuleNotFoundError(name, name=name, path=path),
    ):
        def fail(op, failure=error):
            raise failure

        with pytest.raises(type(error)) as caught:
            _run(runtime, monkeypatch, pinned=False, fail=fail)
        clean = caught.value
        assert name not in "".join(traceback.format_exception(clean))
        if isinstance(clean, OSError):
            assert clean.errno == 2
            assert clean.filename == runtime["_BACKEND"].sub("<backend>", path)
        elif isinstance(clean, KeyError):
            assert clean.args == (runtime["_BACKEND"].sub("<backend>", name),)
        else:
            assert (clean.name, clean.path) == (name, path)


def test_missing_backend_during_model_import(runtime, monkeypatch):
    # Load the real adapter entry point without a vLLM or hardware dependency.
    package = runtime["__package__"]
    parent = sys.modules[package]
    monkeypatch.setattr(parent, "ple", SimpleNamespace(from_quant_config=None), raising=False)
    for key in ("vllm", "vllm.models", "vllm.models.qwen4_exp",
                "vllm.models.qwen4_exp.common", "vllm.platforms"):
        module = ModuleType(key)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, key, module)
    common = sys.modules["vllm.models.qwen4_exp.common"]
    common.ngram_embedding = SimpleNamespace(Qwen4ExpPLEEmbeddingMethod=SimpleNamespace())
    sys.modules["vllm.platforms"].current_platform = SimpleNamespace(is_rocm=lambda: True)
    backend = runtime["_IDS"].removeprefix("qwen4_exp_").split("_")[0]
    target = f"vllm.models.qwen4_exp.{backend}"
    monkeypatch.delitem(sys.modules, target, raising=False)
    path = Path(runtime["__file__"]).with_name("model.py")
    spec = importlib.util.spec_from_file_location(f"{package}._test_model", path)
    for _ in range(2):
        with pytest.raises(ModuleNotFoundError) as caught:
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        assert caught.value.name == target
        rendered = "".join(traceback.format_exception(caught.value))
        assert "<backend>" in rendered
        assert runtime["_BACKEND"].search(rendered) is None


def test_ple_constructor_diagnostics(runtime):
    name = runtime["_EMBEDDING"]
    calls = []

    def init(self, *, size):
        calls.append(size)
        if size < 2:
            raise ValueError("ngram_size must be >= 2")
        if size > 32:
            raise torch.OutOfMemoryError(name)
        self.size = size

    init.__code__ = init.__code__.replace(co_filename=f"/models/{name}.py")
    embedding = type("Embedding", (), {"__init__": runtime["guard_ple_init"](init)})
    assert embedding(size=4).size == 4
    for size, kind in ((1, ValueError), (64, torch.OutOfMemoryError)):
        with pytest.raises(kind) as caught:
            embedding(size=size)
        rendered = "".join(traceback.format_exception(caught.value))
        assert runtime["_BACKEND"].search(rendered) is None
        assert ("ngram_size" if size == 1 else "<backend>") in rendered
    assert calls == [4, 1, 64]


def test_missing_pinned_operator_suggestion(runtime, monkeypatch):
    name = runtime["_PINNED"]
    namespace = SimpleNamespace(**{runtime["_EMBEDDING"]: object()})
    monkeypatch.setattr(torch.ops, "vllm", namespace)
    with pytest.raises(AttributeError) as caught:
        runtime["_call_op"](name, torch.arange(3), torch.zeros(3), "test")
    output = "".join(traceback.format_exception(caught.value))
    assert caught.value.obj is None
    assert "<backend>" in output
    assert runtime["_BACKEND"].search(output) is None


def test_ple_init_log_metadata(runtime, monkeypatch, caplog):
    module = ModuleType("vllm.logger")
    module.init_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm.logger", module)
    weight = SimpleNamespace(dtype="bf16", device="cpu", is_pinned=lambda: False)
    with caplog.at_level(logging.INFO, logger="hcu_vllm_das.qwen4.ple_ngram"):
        runtime["log_ple_init"]("test_layer", None, None, weight)
    record = next(
        r for r in caplog.records if "Initialized PLE embedding test_layer" in r.getMessage()
    )
    line = logging.Formatter("%(name)s %(filename)s:%(lineno)d %(message)s").format(record)
    assert "ple_ngram.py" in line
    assert "weight_dtype=bf16" in line
    assert runtime["_BACKEND"].search(line) is None


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_lookahead_consumes_pending_ids_once(runtime, monkeypatch, sequence_parallel):
    ids = torch.arange(6).view(3, 2)
    mlp = torch.zeros(3, 4)
    output = torch.ones(3, 4, dtype=torch.float16)
    calls = []

    def finish(pending, previous, name, width, dtype):
        assert pending is ids and previous is mlp
        calls.append((name, width, dtype))
        return output

    monkeypatch.setattr(torch.ops, "vllm", SimpleNamespace(hcu_ple_finish=finish))
    layer = SimpleNamespace(
        _lookahead=True, _pending_ids=ids, _previous_mlp=mlp,
        ngram_embedding=SimpleNamespace(
            embedding_method=SimpleNamespace(lookup_dtype=lambda _: torch.float16),
        ),
        layer_name="test", embedding_dim=4, use_sequence_parallel=sequence_parallel,
        _sp_shard_embeddings=lambda x: x[:1],
    )
    result = runtime["forward"](layer, torch.arange(3), None, None)
    assert torch.equal(result, output[:1] if sequence_parallel else output)
    assert layer._pending_ids is None and layer._previous_mlp is None
    with pytest.raises(RuntimeError, match="lookahead"):
        runtime["forward"](layer, torch.arange(3), None, None)
    assert calls == [("test", 4, torch.float16)]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_lookahead_diagnostics_after_warmup(runtime, monkeypatch, compiled, overlap):
    package = runtime["__package__"]
    backend = runtime["_IDS"].split("_")[2]
    calls = []

    def lookup(total_tokens):
        calls.append(total_tokens)
        if len(calls) == 2:
            raise OSError(f"lib{backend}hip64.so: undefined symbol: hipMemCreate")
        return torch.full((total_tokens, 4), float(len(calls)))

    table = SimpleNamespace(
        finalize_prefetch=lookup, sync_lookup=lambda ids: lookup(ids.shape[0]).view(-1, 2, 2),
        embedding_method=SimpleNamespace(lookup_dtype=lambda _: torch.float32),
    )
    layer = SimpleNamespace(
        _lookahead=True, layer_name="test", embedding_dim=4, use_sequence_parallel=False,
        ngram_embedding=table,
    )
    ctx = SimpleNamespace(
        cudagraph_runtime_mode="full" if overlap else "piecewise",
        no_compile_layers={"test": SimpleNamespace(ple_embedding=layer)},
    )
    with monkeypatch.context() as patch:
        def stub(name, **attrs):
            patch.setitem(sys.modules, name, SimpleNamespace(**attrs))

        stub("vllm.config", CUDAGraphMode=SimpleNamespace(PIECEWISE="piecewise"))
        stub("vllm.distributed", get_etp_group=None)
        stub("vllm.forward_context", get_forward_context=lambda: ctx)
        stub("vllm.logger", init_logger=lambda _: None)
        stub(f"vllm.models.qwen4_exp.{backend}", ple_layer=None)
        stub("vllm.utils.torch_utils", direct_register_custom_op=lambda *a, **kw: None)
        stub("hcu_vllm_das.environment", ple_prefetch_enabled=None)
        stub(f"{package}.ple_{backend}", HcuQwen4NGramEmbedding=None)
        path = Path(runtime["__file__"]).with_name("ple_prefetch.py")
        spec = importlib.util.spec_from_file_location(f"{package}._test_prefetch", path)
        prefetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prefetch)

    name = f"hcu_test::finish_{compiled}_{overlap}"
    op = torch.library.custom_op(name, mutates_args=())(prefetch._finish)
    op.register_fake(prefetch._finish_fake)
    monkeypatch.setattr(torch.ops.vllm, "hcu_ple_finish", op, raising=False)
    forward = runtime["forward"]
    if compiled:
        forward = torch.compile(forward, backend="aot_eager", fullgraph=True)

    def run():
        layer._pending_ids = torch.ones(3, 2, dtype=torch.long)
        layer._previous_mlp = torch.zeros(3, 4)
        return forward(layer, torch.arange(3), None, None)

    assert torch.equal(run(), torch.ones(3, 4))
    assert layer._pending_ids is None and layer._previous_mlp is None
    with pytest.raises(OSError) as caught:
        run()
    rendered = "".join(traceback.format_exception(caught.value))
    assert "hipMemCreate" in rendered and "<backend>" in rendered
    assert runtime["_BACKEND"].search(rendered) is None
    # A failed compiled graph may not commit Python mutations. The preceding
    # decoder supplies fresh IDs and MLP output before the next invocation.
    if not compiled:
        assert layer._pending_ids is None and layer._previous_mlp is None
    assert torch.equal(run(), torch.full((3, 4), 3.0))
    assert calls == [3, 3, 3]
    assert layer._pending_ids is None and layer._previous_mlp is None
