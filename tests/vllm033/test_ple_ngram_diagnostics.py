# SPDX-License-Identifier: Apache-2.0
"""CPU coverage for the standalone Qwen4 PLE execution path."""

import runpy
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def runtime():
    source = Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/qwen4"
    return runpy.run_path(str(source / "ple_ngram.py"))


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
