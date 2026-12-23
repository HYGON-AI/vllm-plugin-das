# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import inspect
import traceback
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.utils import WeightsMapper

from tests.fixtures.qwen4_ple import load_ple_layer_contract

from vllm_hcu.patch.worker.core_fix import patch_qwen4_exp_fused_ple as patch
from vllm_hcu.patch.worker.core_fix._common import PatchCompatibilityError


def _target_module() -> tuple[ModuleType, type, type]:
    class Qwen4ExpPLELayer:
        pass

    Qwen4ExpPLELayer.__module__ = "vllm_hcu.models.qwen4_exp.ple_layer"

    class Qwen4ExpDecoderLayer:
        def forward(
            self,
            hidden_states,
            prev_block_output,
            prev_injection,
            positions,
            *,
            input_ids,
            query_start_loc,
            ngram_context,
        ):
            del (
                prev_block_output,
                prev_injection,
                positions,
                input_ids,
                query_start_loc,
                ngram_context,
            )
            return hidden_states + 100, hidden_states, hidden_states

    class Qwen4ExpModel:
        hf_to_vllm_mapper = WeightsMapper()

    class Qwen4ExpForCausalLM:
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    class Qwen4ExpForConditionalGeneration:
        packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    class Qwen4ExpMTP:
        def forward(self, hidden_states):
            return hidden_states

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen4ExpPLELayer = Qwen4ExpPLELayer
    module.Qwen4ExpDecoderLayer = Qwen4ExpDecoderLayer
    module.Qwen4ExpModel = Qwen4ExpModel
    module.Qwen4ExpForCausalLM = Qwen4ExpForCausalLM
    module.Qwen4ExpForConditionalGeneration = Qwen4ExpForConditionalGeneration
    module.Qwen4ExpMTP = Qwen4ExpMTP
    return module, Qwen4ExpDecoderLayer, Qwen4ExpMTP


def test_fused_ple_uses_one_replicated_kv_projection() -> None:
    ple_layer = load_ple_layer_contract()
    source = inspect.getsource(ple_layer.Qwen4ExpPLELayer.__init__)

    assert "self.kv_proj = MergedColumnParallelLinear(" in source
    assert "disable_tp=True" in source
    assert "self.key_proj =" not in source
    assert "self.value_proj =" not in source


def test_key_and_value_checkpoint_weights_map_to_kv_shards() -> None:
    module, _, _ = _target_module()
    assert patch.apply_to_module(module) is True
    mapper = module.Qwen4ExpModel.hf_to_vllm_mapper

    assert mapper._map_name_with_shard("model.layers.2.ple.key_proj.weight") == (
        "model.layers.2.ple.kv_proj.weight",
        0,
    )
    assert mapper._map_name_with_shard("model.layers.2.ple.value_proj.weight") == (
        "model.layers.2.ple.kv_proj.weight",
        1,
    )


def test_quantization_excludes_match_original_projection_names() -> None:
    module, _, _ = _target_module()
    patch.apply_to_module(module)

    expected = ["key_proj", "value_proj"]
    assert module.Qwen4ExpForCausalLM.packed_modules_mapping["kv_proj"] == expected
    assert (
        module.Qwen4ExpForConditionalGeneration.packed_modules_mapping["kv_proj"]
        == expected
    )


class _HyperConnection:
    def combine(self, hidden_states, block_output, injection):
        return hidden_states + block_output + injection

    def mix(self, hidden_states):
        return hidden_states, hidden_states, torch.zeros_like(hidden_states)

    def combine_and_mix(self, hidden_states, block_output, injection):
        del block_output
        return hidden_states, hidden_states, injection


class _PLE:
    def __init__(self):
        self.inputs = []

    def __call__(self, hidden_states, input_ids, query_start_loc, ngram_context):
        self.inputs.append(
            (hidden_states.clone(), input_ids, query_start_loc, ngram_context)
        )
        return hidden_states + 3


def test_decoder_adds_residual_exactly_once() -> None:
    module, decoder_cls, _ = _target_module()
    patch.apply_to_module(module)
    decoder = decoder_cls()
    decoder.ple = _PLE()
    decoder.attn_hyper_connection = _HyperConnection()
    decoder.mlp_hyper_connection = _HyperConnection()
    decoder.layer_type = "full_attention"
    decoder.self_attn = lambda **kwargs: kwargs["hidden_states"]
    decoder.mlp = lambda hidden_states: hidden_states
    hidden_states = torch.full((2, 4), 2.0)

    materialized, _, _ = decoder.forward(
        hidden_states,
        None,
        None,
        torch.arange(2),
        input_ids=torch.tensor([1, 2]),
        query_start_loc=torch.tensor([0, 2]),
        ngram_context=torch.tensor([[3, 4]]),
    )

    assert torch.equal(materialized, torch.full_like(hidden_states, 5.0))
    assert torch.equal(decoder.ple.inputs[0][0], hidden_states)


def test_fused_ple_does_not_wrap_mtp_forward() -> None:
    module, _, mtp_cls = _target_module()
    original = mtp_cls.forward

    assert patch.apply_to_module(module) is True
    assert patch.apply_to_module(module) is False
    assert mtp_cls.forward is original


def test_fused_ple_patch_fails_closed_on_signature_drift() -> None:
    module, decoder_cls, _ = _target_module()

    def drifted_forward(
        self,
        hidden_states,
        prev_block_output,
        prev_injection,
        positions,
        *,
        input_ids,
        query_start_loc,
    ):
        del self, prev_block_output, prev_injection, positions
        del input_ids, query_start_loc
        return hidden_states, hidden_states, hidden_states

    decoder_cls.forward = drifted_forward
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch.apply_to_module(module)


@pytest.mark.parametrize("include_name", [False, True])
def test_ngram_operator_failure_display(monkeypatch, include_name):
    mirror = load_ple_layer_contract()

    def fail(*args):
        detail = mirror._NGRAM_OP if include_name else "kernel unavailable"
        raise RuntimeError(detail)

    monkeypatch.setattr(mirror.torch.ops.vllm, mirror._NGRAM_OP, fail, raising=False)
    with pytest.raises(RuntimeError) as caught:
        mirror._run_ngram_embedding(None, None, "test")
    output = "".join(traceback.format_exception(caught.value))
    assert mirror._NGRAM_OP not in output
    assert ("<backend>" if include_name else "kernel unavailable") in output


@pytest.mark.parametrize("include_name", [False, True])
def test_fused_ngram_operator_failure_display(monkeypatch, include_name):
    from vllm_hcu.patch.worker.core_fix import patch_qwen4_exp_ple_conv as conv

    def fail(*args):
        raise RuntimeError(conv._NGRAM_OP if include_name else "kernel unavailable")

    ops = SimpleNamespace(vllm=SimpleNamespace(**{conv._NGRAM_OP: fail}))
    monkeypatch.setattr(conv, "torch", SimpleNamespace(ops=ops))
    ngram = SimpleNamespace(compute_ngram_ids=lambda *args: None)
    with pytest.raises(RuntimeError) as caught:
        conv._run_fused_ngram_forward(ngram, torch.zeros(1), None, None, None, "test")
    output = "".join(traceback.format_exception(caught.value))
    assert conv._NGRAM_OP not in output
    assert ("<backend>" if include_name else "kernel unavailable") in output


@pytest.mark.parametrize("stage", ["lookup", "start", "consume", "ids"])
def test_fused_ngram_missing_operator_suggestion(monkeypatch, stage):
    import sys

    from vllm_hcu.patch.worker.core_fix import patch_qwen4_exp_ple_conv as conv

    class Layer:
        def _short_conv(self, inputs, residual, outer_residual):
            raise AssertionError("unexpected convolution")

    class Embedding:
        embedding_dim = 4
        layer_name = "test"
        ngram_embedding = SimpleNamespace(params_dtype=torch.float32)

        def compute_ngram_ids(self, *args):
            return torch.zeros(1, dtype=torch.long)

        def forward(self, input_ids, query_start_loc, ngram_context):
            raise AssertionError("worker patch was not installed")

    ple = ModuleType(conv.TARGET_MODULE)
    ple.Qwen4ExpPLELayer = Layer
    ple.Qwen4ExpNGramEmbedding = Embedding
    embedding = Embedding()
    context = SimpleNamespace(no_compile_layers={"test": SimpleNamespace(ple_embedding=embedding)})
    monkeypatch.setitem(
        sys.modules, "vllm.forward_context", SimpleNamespace(get_forward_context=lambda: context)
    )
    namespace = SimpleNamespace()
    setattr(namespace, conv._NGRAM_OP + "_pinned", object())
    monkeypatch.setattr(torch.ops, "vllm", namespace)
    monkeypatch.setattr(conv, "custom_ops_enabled", lambda: True)
    monkeypatch.setattr(conv, "_NGRAM_OP_REGISTERED", False)

    def register(*, op_name, op_func, mutates_args):
        setattr(namespace, op_name, op_func)

    monkeypatch.setattr(conv, "direct_register_custom_op", register)
    assert conv.apply_to_module(ple)

    def fail(*args):
        raise OverflowError(f"{conv._NGRAM_OP} capacity exceeded")

    if stage == "start":
        embedding._hcu_prefetch_successor = SimpleNamespace(_start_prefetch_impl=fail)
    elif stage == "consume":
        embedding._hcu_prefetch_enabled = True
        embedding._consume_prefetched_impl = fail
    elif stage == "ids":
        embedding.compute_ngram_ids = fail
    if stage != "lookup":
        with pytest.raises(OverflowError, match="capacity exceeded") as failure:
            embedding.forward(torch.zeros(1), None, None)
        rendered = "".join(traceback.format_exception(failure.value))
        assert conv._NGRAM_OP not in rendered
        assert "<backend>" in rendered
        return

    with pytest.raises(AttributeError) as caught:
        embedding.forward(torch.zeros(1), None, None)
    output = "".join(traceback.format_exception(caught.value))
    assert caught.value.obj is None
    assert "<backend>" in output
    assert conv._NGRAM_OP not in output


def test_compiled_embedding_failure(monkeypatch):
    mirror = load_ple_layer_contract()
    failure = None

    def kernel(ids, output, layer):
        if failure:
            raise RuntimeError(failure)
        output.fill_(2)

    # The CPU fixture suppresses production registrations. Use a local schema
    # with the same mutable output and the real dispatch function.
    library = torch.library.Library("hcu_ple_test", "FRAGMENT")
    library.define("embed(Tensor ids, Tensor(a!) output, str layer) -> ()")
    library.impl("embed", mirror._dispatch_ngram_embedding, "CPU")
    library.impl("embed", lambda *args: None, "Meta")
    monkeypatch.setattr(
        torch.ops.vllm, "hcu_ple_embedding", torch.ops.hcu_ple_test.embed, raising=False
    )
    monkeypatch.setattr(torch.ops.vllm, mirror._NGRAM_OP, kernel, raising=False)
    call = torch.compile(mirror._run_ngram_embedding, backend="eager", fullgraph=True)
    ids = torch.arange(3)
    output = torch.zeros(3)
    call(ids, output, "test")
    assert torch.all(output == 2)
    for failure, expected in (
        ("kernel unavailable", "kernel unavailable"),
        (mirror._NGRAM_OP, "<backend>"),
    ):
        with pytest.raises(RuntimeError) as caught:
            call(ids, output, "test")
        rendered = "".join(traceback.format_exception(caught.value))
        assert mirror._NGRAM_OP not in rendered
        assert expected in rendered
