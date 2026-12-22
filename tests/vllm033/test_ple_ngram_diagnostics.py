# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the standalone Qwen4 PLE execution path."""

import builtins
import importlib
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def runtime():
    source = Path(__file__).resolve().parents[2] / "adapter_extension/src"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(source))
        return vars(importlib.import_module("hcu_vllm_das.qwen4.ple_ngram"))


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
