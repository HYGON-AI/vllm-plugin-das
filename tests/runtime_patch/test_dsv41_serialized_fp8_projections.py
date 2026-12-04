"""Exercise serialized projection selection and real parameter loading on CPU."""

import json
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import v41_fp8_projections as projections


def test_checkpoint_index_selects_only_serialized_scale_keys(tmp_path):
    assert projections._checkpoint_keys(str(tmp_path)) == frozenset()
    indexed = tmp_path / "indexed"
    indexed.mkdir()
    keys = {"layers.0.attn.wo_a.weight": "shard.safetensors",
            "layers.0.attn.wo_a.weight_scale_inv": "shard.safetensors",
            "head.weight_scale_inv": "shard.safetensors"}
    (indexed / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": keys})
    )
    assert projections._checkpoint_keys(str(indexed)) == frozenset(keys)
    assert projections.projection_keys(SimpleNamespace(
        quant_config=object(), model_config=SimpleNamespace(model=str(indexed))
    )) == frozenset()


def test_weight_and_scale_loaders_accept_checkpoint_dtypes_and_reject_casts(monkeypatch):
    import vllm.model_executor.parameter as parameters

    # Parameter construction needs TP identity; storage and loaders remain real.
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.empty((1, 1)))
    loaded = []

    def copy_weight(parameter, checkpoint, *args, **kwargs):
        loaded.append((parameter.dtype, tuple(checkpoint.shape)))
        parameter.data.copy_(checkpoint)

    method = projections.ChannelFP8ProjectionMethod()
    method.create_weights(layer, 3, [5], 3, 5, torch.bfloat16,
                          weight_loader=copy_weight)
    assert layer.weight.shape == (5, 3)
    assert layer.weight.dtype == torch.float8_e4m3fn
    assert layer.weight_scale_inv.shape == (5, 1)
    assert layer.weight_scale_inv.dtype == torch.float32
    weight = torch.arange(15, dtype=torch.float32).reshape(5, 3).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 6, dtype=torch.float32).reshape(5, 1)
    layer.weight.weight_loader(layer.weight, weight)
    layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale)
    assert torch.equal(layer.weight.view(torch.uint8), weight.view(torch.uint8))
    assert torch.equal(layer.weight_scale_inv, scale)
    with pytest.raises(ValueError, match="expected"):
        layer.weight.weight_loader(layer.weight, weight.to(torch.bfloat16))
    with pytest.raises(ValueError, match="expected"):
        layer.weight_scale_inv.weight_loader(layer.weight_scale_inv, scale.to(torch.bfloat16))
    assert len(loaded) == 2


def test_vocab_head_without_serialized_scale_keeps_existing_method():
    original = object()
    head = SimpleNamespace(quant_method=original)
    assert not projections.bind_vocab_head(head, frozenset(), "head")
    assert head.quant_method is original


@pytest.mark.parametrize("tp_size, vocab_size", [(2, 128), (1, 127)])
def test_serialized_vocab_head_retains_native_partition_metadata(monkeypatch, tp_size, vocab_size):
    import vllm.model_executor.parameter as parameters
    import vllm.model_executor.layers.vocab_parallel_embedding as vocab

    for module in (parameters, vocab):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    head = vocab.ParallelLMHead(vocab_size, 3, params_dtype=torch.bfloat16)
    assert projections.bind_vocab_head(head, {"head.weight_scale_inv"}, "head")
    assert head.weight.shape == (head.num_embeddings_per_partition, 3)
    assert head.weight_scale_inv.shape == (head.num_embeddings_per_partition, 1)
    assert head.weight.tp_size == head.weight_scale_inv.tp_size == tp_size


def test_projection_fake_shape_preserves_batch_and_output_dtype():
    inputs = torch.empty((8, 7, 16), dtype=torch.bfloat16)
    weights = torch.empty((8, 32, 16), dtype=torch.float8_e4m3fn)
    scales = torch.empty((8, 32, 1), dtype=torch.float32)
    output = projections._fp8_projection_shape(inputs, weights, scales)
    assert output.shape == (8, 7, 32)
    assert output.dtype == torch.bfloat16
    assert output.device == inputs.device
