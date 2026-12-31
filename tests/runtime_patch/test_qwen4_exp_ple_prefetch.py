# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU-side contract tests for Qwen4Exp PLE prefetch orchestration."""

import ast
import importlib
import inspect
import os
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import vllm
from vllm.config import set_current_vllm_config

from tests.fixtures.qwen4_ple import load_ple_layer_contract

from vllm_hcu.patch.worker.core_fix import patch_qwen4_exp_ple_int8 as int8_patch
from vllm_hcu.patch.worker.core_fix import (
    patch_qwen4_exp_ple_cudagraph as graph_patch,
)
from vllm_hcu.patch.worker.core_fix import (
    patch_qwen4_exp_ple_prefetch as model_patch,
)
from vllm_hcu.platforms import envs as hcu_envs


TARGET_VLLM_ROOT = Path(
    os.environ.get(
        "VLLM_SOURCE_ROOT",
        Path(vllm.__file__).resolve().parents[1],
    )
).resolve()


@pytest.fixture(scope="module")
def ple_layer():
    return load_ple_layer_contract()


def _capable_method():
    return SimpleNamespace(
        supports_prefetch=True,
        prefetch_output_dtype=lambda layer: torch.bfloat16,
        prefetch_lookup_into=lambda layer, ids, output: None,
        finalize_prefetched=lambda layer, rows: rows,
    )


def test_prefetch_environment_is_lazy_and_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_PLE_PREFETCH_STREAM", raising=False)
    assert hcu_envs.VLLM_HCU_PLE_PREFETCH_STREAM is False
    assert hcu_envs.is_set("VLLM_HCU_PLE_PREFETCH_STREAM") is False
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    assert hcu_envs.VLLM_HCU_PLE_PREFETCH_STREAM is True
    assert hcu_envs.is_set("VLLM_HCU_PLE_PREFETCH_STREAM") is True


def test_prefetch_respects_custom_ops_master_gate(monkeypatch, ple_layer):
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")

    assert hcu_envs.VLLM_HCU_PLE_PREFETCH_STREAM is False
    assert ple_layer._prefetch_method_enabled(_capable_method()) is False
    assert model_patch._requested() is False
    assert graph_patch._requested() is False
    assert int8_patch._should_prefetch_ple() is False

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    assert hcu_envs.VLLM_HCU_PLE_PREFETCH_STREAM is True
    assert ple_layer._prefetch_method_enabled(_capable_method()) is True
    assert model_patch._requested() is True
    assert graph_patch._requested() is True
    assert int8_patch._should_prefetch_ple() is True


def test_prefetch_gate_is_int8_uva_only(monkeypatch, ple_layer):
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "1")

    assert ple_layer._prefetch_method_enabled(_capable_method()) is True
    assert ple_layer._prefetch_method_enabled(SimpleNamespace()) is False
    assert int8_patch.HcuQwen4ExpPLEInt8EmbeddingMethod.supports_prefetch is False
    assert int8_patch.HcuQwen4ExpPLEInt8UVAEmbeddingMethod.supports_prefetch is True

    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "0")
    assert ple_layer._prefetch_method_enabled(_capable_method()) is False
    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "1")
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "0")
    assert ple_layer._prefetch_method_enabled(_capable_method()) is False


def test_prefetch_gate_honors_explicit_engram_offload(monkeypatch, ple_layer):
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "1")
    disabled = SimpleNamespace(
        engram_config=SimpleNamespace(cpu_offload=False)
    )
    with set_current_vllm_config(disabled):
        assert ple_layer._prefetch_method_enabled(_capable_method()) is False

    monkeypatch.setenv("VLLM_HCU_PLE_CPU_OFFLOAD", "0")
    enabled = SimpleNamespace(
        engram_config=SimpleNamespace(cpu_offload=True)
    )
    with set_current_vllm_config(enabled):
        assert ple_layer._prefetch_method_enabled(_capable_method()) is True


def test_incomplete_claimed_capability_fails_fast(ple_layer):
    method = SimpleNamespace(
        supports_prefetch=True,
        prefetch_output_dtype=lambda layer: torch.bfloat16,
    )
    with pytest.raises(RuntimeError, match="prefetch_lookup_into"):
        ple_layer._prefetch_output_dtype(method, SimpleNamespace())


def test_fused_ngram_removes_padded_request_workspace(monkeypatch, ple_layer):
    class Embedding(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            del args, kwargs
            self.quant_method = _capable_method()
            self.params_dtype = torch.bfloat16
            self.etp_data_parallel_size = 4

    monkeypatch.setattr(ple_layer, "PLEVocabParallelEmbedding", Embedding)
    monkeypatch.setattr(ple_layer, "_prefetch_method_enabled", lambda method: True)
    monkeypatch.setattr(
        ple_layer,
        "_prefetch_output_dtype",
        lambda method, layer: torch.bfloat16,
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    config = SimpleNamespace(
        ngram_size=2,
        heads_per_ngram=1,
        eos_token_id=2,
        vocab_size=32,
        split_ngram_parts=4,
        seed=1234,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=8,
    )

    owner = ple_layer.Qwen4ExpNGramEmbedding(
        config,
        embedding_dim=4,
        ple_dense_layer_id=0,
        max_total_tokens=8,
        max_num_reqs=2,
        prefix="model.layers.1.ple.ple_embedding",
        layer_name="model.layers.1.ple",
    )

    assert owner._hcu_prefetch_ids_buffer.shape == (32, 1)
    assert owner._hcu_prefetch_rows_buffer.shape == (32, 4)
    assert not hasattr(owner, "positions_buffer")
    assert not hasattr(owner, "padded_buffer")


def test_uva_lookup_into_buffer_matches_embedding():
    weight = torch.tensor([[1, -2, 3], [-4, 5, -6]], dtype=torch.int8)
    scale = torch.tensor([[0.5], [0.25]], dtype=torch.bfloat16)
    ids = torch.tensor([[1, 0]], dtype=torch.long)
    output = torch.empty((1, 2, 3), dtype=torch.bfloat16)
    layer = SimpleNamespace(params_dtype=torch.bfloat16, tp_size=1)
    method = int8_patch.HcuQwen4ExpPLEInt8UVAEmbeddingMethod()
    method._uva_view = lambda unused: (weight, scale)

    method.prefetch_lookup_into(layer, ids, output)
    expected = torch.nn.functional.embedding(ids, weight).to(torch.bfloat16)
    expected *= torch.nn.functional.embedding(ids, scale)

    assert torch.equal(output, expected)
    assert method.finalize_prefetched(layer, output.flatten(-2)) is not None


def test_uva_finalize_reduces_over_etp_group(monkeypatch):
    calls = []

    def all_reduce(rows):
        calls.append(rows.clone())
        return rows + 7

    rows = torch.arange(12).reshape(2, 6)
    group = SimpleNamespace(all_reduce=all_reduce)
    layer = SimpleNamespace(tp_size=4, parallel_group=group)
    method = int8_patch.HcuQwen4ExpPLEInt8UVAEmbeddingMethod()
    monkeypatch.setattr(
        int8_patch,
        "tensor_model_parallel_all_reduce",
        lambda unused: pytest.fail("cross-DP PLE must reduce over ETP, not TP"),
    )
    result = method.finalize_prefetched(layer, rows)

    assert len(calls) == 1
    assert torch.equal(calls[0], rows)
    assert torch.equal(result, rows + 7)


def test_uva_post_process_invalidates_view_from_previous_storage():
    method = int8_patch.HcuQwen4ExpPLEInt8UVAEmbeddingMethod()
    layer = SimpleNamespace(
        weight=torch.empty((2, 3), dtype=torch.int8),
        weight_scale=torch.empty((2, 1), dtype=torch.bfloat16),
        _hcu_uva_views=(object(), object()),
    )

    method.process_weights_after_loading(layer)

    assert layer._hcu_uva_views is None
    assert method.is_prefetch_prepared(layer) is False


def test_prefetch_ids_survive_graph_break_with_etp_padding(
    monkeypatch, ple_layer
):
    events = []

    class Stream:
        def wait_event(self, event):
            events.append(("side-wait", event))

    class Event:
        def record(self, side):
            events.append(("record", side))

    class Main:
        def record_event(self, event):
            events.append(("fork-record", event))

        def wait_event(self, event):
            events.append(("main-wait", event))

    side = Stream()
    event = Event()
    main = Main()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", lambda unused: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    persistent_ids = []

    class Method:
        def prefetch_lookup_into(self, layer, ids, output):
            persistent_ids.append(ids)
            events.append(("lookup", ids.clone()))
            output.copy_(ids.unsqueeze(-1).expand_as(output))

        def finalize_prefetched(self, layer, rows):
            events.append(("finalize", rows.shape))
            return rows.clone()

    ngram_ids = torch.tensor([[3, 4], [5, 6]], dtype=torch.long)
    gathered_ids = torch.tensor(
        [[1, 2], [0, 0], [3, 4], [5, 6]], dtype=torch.long
    )
    shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=10,
        num_org_vocab_padding=0,
        added_vocab_start_index=10,
        added_vocab_end_index=10,
    )

    def select_embeddings(rows, local_num_tokens, slot_offset):
        events.append(("select", local_num_tokens, slot_offset))
        return rows.narrow(0, slot_offset, local_num_tokens)

    embedding = SimpleNamespace(
        tp_size=2,
        etp_data_parallel_size=2,
        quant_method=Method(),
        shard_indices=shard_indices,
        _get_dp_gather_slot=lambda local_num_tokens: (2, 2),
        _gather_dp_ids=lambda ids, slot_size: gathered_ids,
        _select_embeddings=select_embeddings,
    )
    owner = SimpleNamespace(
        _hcu_prefetch_enabled=True,
        _hcu_prefetch_pending=False,
        _hcu_prefetch_prepared=True,
        _hcu_prefetch_stream=side,
        _hcu_prefetch_event=event,
        _hcu_prefetch_fork_event=Event(),
        _hcu_prefetch_ids_buffer=torch.empty((4, 2), dtype=torch.long),
        _hcu_prefetch_rows_buffer=torch.empty((4, 6), dtype=torch.long),
        max_total_tokens=4,
        ngram_heads=2,
        head_dim=3,
        layer_name="model.layers.1.ple",
        ngram_embedding=embedding,
        prepare_prefetch=lambda: None,
    )

    def compute_ngram_ids(input_ids, query_start_loc, ngram_context, output=None):
        del input_ids, query_start_loc, ngram_context
        assert output.shape == (2, 2)
        assert output.untyped_storage().data_ptr() == (
            owner._hcu_prefetch_ids_buffer.untyped_storage().data_ptr()
        )
        output.copy_(ngram_ids)
        return output

    owner.compute_ngram_ids = compute_ngram_ids

    started = ple_layer.Qwen4ExpNGramEmbedding._start_prefetch_impl(
        owner,
        torch.tensor([10, 11]),
        torch.tensor([0, 2]),
        torch.zeros((1, 2), dtype=torch.long),
    )
    assert started is True
    assert owner._hcu_prefetch_pending is True
    assert torch.equal(owner._hcu_prefetch_ids_buffer[:4], gathered_ids)
    assert len(persistent_ids) == 1
    assert persistent_ids[0].shape == (4, 2)
    assert persistent_ids[0].untyped_storage().data_ptr() == (
        owner._hcu_prefetch_ids_buffer.untyped_storage().data_ptr()
    )
    with pytest.raises(RuntimeError, match="duplicate"):
        ple_layer.Qwen4ExpNGramEmbedding._start_prefetch_impl(
            owner,
            torch.tensor([10, 11]),
            torch.tensor([0, 2]),
            torch.zeros((1, 2), dtype=torch.long),
        )

    result = ple_layer.Qwen4ExpNGramEmbedding._consume_prefetched_impl(owner, 2)
    assert result.shape == (2, 6)
    assert owner._hcu_prefetch_pending is False
    assert [item[0] for item in events] == [
        "fork-record",
        "side-wait",
        "lookup",
        "record",
        "main-wait",
        "finalize",
        "select",
    ]
    assert events[-2] == ("finalize", torch.Size([4, 6]))
    assert events[-1] == ("select", 2, 2)
    with pytest.raises(RuntimeError, match="miss"):
        ple_layer.Qwen4ExpNGramEmbedding._consume_prefetched_impl(owner, 2)


def test_fused_ngram_handles_empty_dp_slot(monkeypatch, ple_layer):
    events = []

    class Stream:
        def wait_event(self, event):
            events.append(("side-wait", event))

    class Event:
        def record(self, side):
            events.append(("record", side))

    class Main:
        def record_event(self, event):
            events.append(("fork-record", event))

        def wait_event(self, event):
            events.append(("main-wait", event))

    class Method:
        def prefetch_lookup_into(self, layer, ids, output):
            del layer
            events.append(("lookup", ids.clone()))
            output.copy_(ids.unsqueeze(-1).expand_as(output))

        def finalize_prefetched(self, layer, rows):
            del layer
            return rows

    side = Stream()
    event = Event()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Main())
    monkeypatch.setattr(torch.cuda, "stream", lambda unused: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    token_counts = [0, 3, 1, 2]
    slot_size = max(token_counts)
    gathered_ids = torch.arange(12, dtype=torch.long).reshape(12, 1)
    selected = []
    embedding = SimpleNamespace(
        tp_size=1,
        etp_data_parallel_size=4,
        quant_method=Method(),
        _get_dp_gather_slot=lambda local_num_tokens: (slot_size, 0),
        _gather_dp_ids=lambda ids, requested_slot: (
            events.append(("gather", tuple(ids.shape), requested_slot))
            or gathered_ids
        ),
        _select_embeddings=lambda rows, local_num_tokens, slot_offset: (
            selected.append((local_num_tokens, slot_offset))
            or rows.narrow(0, slot_offset, local_num_tokens)
        ),
    )
    owner = SimpleNamespace(
        _hcu_prefetch_enabled=True,
        _hcu_prefetch_pending=False,
        _hcu_prefetch_prepared=True,
        _hcu_prefetch_stream=side,
        _hcu_prefetch_event=event,
        _hcu_prefetch_fork_event=Event(),
        _hcu_prefetch_ids_buffer=torch.empty((12, 1), dtype=torch.long),
        _hcu_prefetch_rows_buffer=torch.empty((12, 2), dtype=torch.long),
        max_total_tokens=3,
        ngram_heads=1,
        head_dim=2,
        layer_name="model.layers.1.ple",
        ngram_embedding=embedding,
        prepare_prefetch=lambda: None,
    )

    def compute_ngram_ids(input_ids, query_start_loc, ngram_context, output=None):
        del input_ids, query_start_loc, ngram_context
        events.append(("compute", tuple(output.shape)))
        assert output.untyped_storage().data_ptr() == (
            owner._hcu_prefetch_ids_buffer.untyped_storage().data_ptr()
        )
        return output

    owner.compute_ngram_ids = compute_ngram_ids
    started = ple_layer.Qwen4ExpNGramEmbedding._start_prefetch_impl(
        owner,
        torch.empty(0, dtype=torch.int32),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([[2, 2]], dtype=torch.int32),
    )
    result = ple_layer.Qwen4ExpNGramEmbedding._consume_prefetched_impl(owner, 0)

    assert started is True
    assert result.shape == (0, 2)
    assert selected == [(0, 0)]
    assert ("compute", (0, 1)) in events
    assert ("gather", (0, 1), 3) in events
    assert torch.equal(owner._hcu_prefetch_ids_buffer, gathered_ids)


def test_graph_capture_boundary_joins_pending_prefetches_only_for_capture(
    monkeypatch,
):
    calls = []

    class Mode:
        NONE = "none"

    class Wrapper:
        def __init__(self):
            self.runtime_mode = "piecewise"
            self.concrete_cudagraph_entries = {}
            self.runnable = lambda: "runnable-output"

        def __call__(self, *args, **kwargs):
            del args, kwargs
            calls.append("call")
            return "output"

    module = ModuleType(graph_patch.TARGET_MODULE)
    module.CUDAGraphWrapper = Wrapper
    module.CUDAGraphMode = Mode
    module.is_forward_context_available = lambda: True
    context = SimpleNamespace(
        cudagraph_runtime_mode="piecewise",
        batch_descriptor="batch",
    )
    module.get_forward_context = lambda: context
    original = Wrapper.__call__
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setattr(
        graph_patch,
        "_will_capture",
        lambda cudagraph_module, wrapper: (
            wrapper.concrete_cudagraph_entries.get("batch") is None
        ),
    )
    monkeypatch.setattr(
        model_patch,
        "join_pending_prefetches",
        lambda: calls.append("join"),
    )
    monkeypatch.setattr(graph_patch, "_validate_call", lambda call: None)

    assert graph_patch.apply_to_module(module) is True
    wrapper = Wrapper()
    assert wrapper() == "output"
    assert calls == ["join", "call"]

    wrapper.concrete_cudagraph_entries["batch"] = SimpleNamespace(
        cudagraph=object()
    )
    assert wrapper() == "output"
    assert calls == ["join", "call", "call"]


def test_graph_capture_proxy_joins_after_runnable_before_capture_exit(monkeypatch):
    calls = []

    class Mode:
        NONE = "none"

    class Wrapper:
        def __init__(self):
            self.runtime_mode = "piecewise"
            self.concrete_cudagraph_entries = {}
            self.runnable = lambda: calls.append("runnable") or "output"

        def __call__(self, *args, **kwargs):
            del args, kwargs
            calls.append("call")
            self.runnable()
            return "graph-output"

    module = ModuleType(graph_patch.TARGET_MODULE)
    module.CUDAGraphWrapper = Wrapper
    module.CUDAGraphMode = Mode
    module.is_forward_context_available = lambda: True
    module.get_forward_context = lambda: SimpleNamespace(
        cudagraph_runtime_mode="piecewise",
        batch_descriptor="batch",
    )
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setattr(graph_patch, "_validate_call", lambda call: None)
    monkeypatch.setattr(model_patch, "join_pending_prefetches", lambda: calls.append("join"))

    assert graph_patch.apply_to_module(module) is True
    wrapper = Wrapper()
    assert wrapper() == "graph-output"
    assert calls == ["join", "call", "runnable", "join"]
    assert wrapper.runnable() == "output"
    assert calls == ["join", "call", "runnable", "join", "runnable"]


def test_join_pending_prefetches_waits_only_live_pending_owners(monkeypatch):
    calls = []

    class Main:
        def wait_event(self, event):
            calls.append(event)

    class Owner:
        pass

    pending = Owner()
    pending.layer_name = "model.layers.1.ple"
    pending._hcu_prefetch_pending = True
    pending._hcu_prefetch_event = "pending-event"
    complete = Owner()
    complete.layer_name = "model.layers.2.ple"
    complete._hcu_prefetch_pending = False
    complete._hcu_prefetch_event = "complete-event"
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Main())
    monkeypatch.setattr(model_patch, "_PREFETCH_OWNERS", {pending, complete})

    model_patch.join_pending_prefetches()

    assert calls == ["pending-event"]


def test_layer_fires_successor_before_consuming_current(ple_layer):
    calls = []
    successor = SimpleNamespace(
        _start_prefetch_impl=lambda *args: calls.append("successor-fire")
    )
    owner = SimpleNamespace(
        _hcu_prefetch_successor=successor,
        _hcu_prefetch_enabled=True,
        _consume_prefetched_impl=lambda num_tokens: (
            calls.append("current-consume") or torch.zeros((num_tokens, 4))
        ),
    )
    result = ple_layer.Qwen4ExpNGramEmbedding.forward(
        owner,
        torch.tensor([1, 2]),
        torch.tensor([0, 2]),
        torch.zeros((1, 2), dtype=torch.long),
    )
    assert result.shape == (2, 4)
    assert calls == ["successor-fire", "current-consume"]


def _ngram(name: str, calls: list[str]):
    class NGram:
        pass

    ngram = NGram()
    ngram.name = name
    ngram._hcu_prefetch_enabled = True
    ngram._hcu_prefetch_ids_buffer = torch.empty(0)
    ngram._hcu_prefetch_rows_buffer = torch.empty(0)
    ngram._start_prefetch_impl = lambda *args: None
    ngram.prepare_prefetch = lambda: calls.append(f"prepare:{name}")
    ngram._hcu_prefetch_successor = None
    return ngram


def _target_model_method(name: str) -> ast.FunctionDef:
    source = (TARGET_VLLM_ROOT / model_patch.TARGET_MODULE.replace(".", "/")).with_suffix(".py")
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    model_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4ExpModel"
    )
    return next(
        node
        for node in model_class.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def test_model_patch_contract_matches_target_vllm_source():
    init = _target_model_method("__init__")
    assert [argument.arg for argument in init.args.args] == ["self"]
    assert [argument.arg for argument in init.args.kwonlyargs] == [
        "vllm_config",
        "prefix",
    ]
    assert init.args.vararg is None
    assert init.args.kwarg is None
    assert init.args.kw_defaults[0] is None
    assert isinstance(init.args.kw_defaults[1], ast.Constant)
    assert init.args.kw_defaults[1].value == ""

    forward = _target_model_method("forward")
    assert [argument.arg for argument in forward.args.args] == [
        "self",
        "input_ids",
        "positions",
        "intermediate_tensors",
        "inputs_embeds",
        "query_start_loc",
        "ngram_context",
        "deepstack_input_embeds",
    ]
    assert forward.args.vararg is None
    assert forward.args.kwarg is None
    assert len(forward.args.defaults) == 5
    assert all(
        isinstance(default, ast.Constant) and default.value is None
        for default in forward.args.defaults
    )


def test_model_callback_binds_isolated_chains_and_fires_first(monkeypatch):
    calls = []

    class Model:
        def __init__(self, *, vllm_config, prefix=""):
            del vllm_config, prefix
            self.start_layer = 0
            self.end_layer = 3
            first = _ngram("first", calls)
            second = _ngram("second", calls)
            self.layers = [
                SimpleNamespace(ple=SimpleNamespace(ple_embedding=first)),
                SimpleNamespace(ple=None),
                SimpleNamespace(ple=SimpleNamespace(ple_embedding=second)),
            ]

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ):
            del (
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
            calls.append("forward")
            return "output"

        def load_weights(self, weights):
            calls.append("load")
            return set(weights)

    class CausalModel:
        def __init__(self, model):
            self.model = model

    class ConditionalModel:
        def __init__(self, model):
            self.language_model = CausalModel(model)

    module = ModuleType(model_patch.TARGET_MODULE)
    module.Qwen4ExpModel = Model
    module.Qwen4ExpForCausalLM = CausalModel
    module.Qwen4ExpForConditionalGeneration = ConditionalModel
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setattr(model_patch, "_ensure_custom_op_registered", lambda: None)
    monkeypatch.setattr(
        model_patch,
        "_run_prefetch_custom_op",
        lambda input_ids, query_start_loc, ngram_context, ngram: calls.append(
            f"fire:{ngram.name}"
        ),
    )

    init_signature = inspect.signature(Model.__init__)
    assert model_patch.apply_to_module(module) is True
    assert model_patch.apply_to_module(module) is False
    assert inspect.signature(Model.__init__) == init_signature
    first_model = Model(vllm_config=object())
    second_model = Model(vllm_config=object())

    first_chain = first_model._vllm_hcu_local_ple_chain
    second_chain = second_model._vllm_hcu_local_ple_chain
    assert first_chain[0]._hcu_prefetch_successor is first_chain[1]
    assert second_chain[0]._hcu_prefetch_successor is second_chain[1]
    assert first_chain[0] is not second_chain[0]

    result = first_model.forward(
        torch.tensor([1]),
        torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1]),
        ngram_context=torch.zeros((1, 2), dtype=torch.long),
    )
    assert result == "output"
    assert calls[-2:] == ["fire:first", "forward"]

    CausalModel(first_model).process_weights_after_loading()
    assert calls[-2:] == ["prepare:first", "prepare:second"]
    ConditionalModel(second_model).process_weights_after_loading()
    assert calls[-2:] == ["prepare:first", "prepare:second"]


def test_model_callback_accepts_torch_compile_wrapped_init(monkeypatch):
    class Model:
        def raw_init(self, *, vllm_config, prefix=""):
            del vllm_config, prefix
            self.start_layer = 0
            self.end_layer = 0
            self.layers = []

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ):
            del (
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

    def compile_init(
        self,
        *args,
        vllm_config=None,
        prefix="",
        **kwargs,
    ):
        Model.raw_init(
            self,
            *args,
            vllm_config=vllm_config,
            prefix=prefix,
            **kwargs,
        )

    Model.__init__ = compile_init
    module = ModuleType(model_patch.TARGET_MODULE)
    module.Qwen4ExpModel = Model
    module.Qwen4ExpForCausalLM = type("CausalModel", (), {})
    module.Qwen4ExpForConditionalGeneration = type("ConditionalModel", (), {})
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setattr(model_patch, "_ensure_custom_op_registered", lambda: None)

    init_signature = inspect.signature(Model.__init__)
    assert model_patch.apply_to_module(module) is True
    assert model_patch.apply_to_module(module) is False
    assert inspect.signature(Model.__init__) == init_signature

    model = Model(vllm_config=object())
    assert model._vllm_hcu_local_ple_chain == ()
    assert model._vllm_hcu_first_local_ple is None


def test_model_callback_validates_before_custom_op_registration(monkeypatch):
    registrations = []

    class Model:
        def __init__(self, vllm_config, prefix=""):
            del vllm_config, prefix

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ):
            del (
                self,
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )

    module = ModuleType(model_patch.TARGET_MODULE)
    module.Qwen4ExpModel = Model
    module.Qwen4ExpForCausalLM = type("CausalModel", (), {})
    module.Qwen4ExpForConditionalGeneration = type("ConditionalModel", (), {})
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setattr(
        model_patch,
        "_ensure_custom_op_registered",
        lambda: registrations.append("registered"),
    )

    with pytest.raises(
        model_patch.PatchCompatibilityError, match="incompatible signature"
    ):
        model_patch.apply_to_module(module)

    assert registrations == []
    assert not hasattr(module, model_patch._MODULE_MARKER)


def test_model_callback_is_noop_when_prefetch_is_disabled(monkeypatch):
    class Model:
        def __init__(self, *, vllm_config, prefix=""):
            pass

        def forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=None,
            inputs_embeds=None,
            query_start_loc=None,
            ngram_context=None,
            deepstack_input_embeds=None,
        ):
            pass

        def load_weights(self, weights):
            pass

    module = ModuleType(model_patch.TARGET_MODULE)
    module.Qwen4ExpModel = Model
    monkeypatch.delenv("VLLM_HCU_PLE_PREFETCH_STREAM", raising=False)
    original = Model.forward

    assert model_patch.apply_to_module(module) is False
    assert Model.forward is original
