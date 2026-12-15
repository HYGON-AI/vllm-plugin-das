"""Native CPU TP loaders and logits handling; quantization/GEMM are doubles.

These checks qualify parameter/dataflow contracts, not HCU kernel execution.
The vocabulary axis includes the real 129280 rows; input width is reduced.
"""
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.linear as linear
import vllm.model_executor.layers.logits_processor as logits
import vllm.model_executor.layers.vocab_parallel_embedding as vocab
import vllm.model_executor.parameter as parameters
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.device import DeviceConfig
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
from vllm.model_executor.models.utils import AutoWeightsLoader

from hcu_vllm_das.quantization import v41_fp8_projections as projections


def _group(monkeypatch, tp, rank):
    for module in (parameters, vocab, linear):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp)


def _weights(rows, width):
    weight = ((torch.arange(rows * width).reshape(rows, width) % 9) - 4)
    scale = (2. ** ((torch.arange(rows) % 4).float() - 1)).reshape(rows, 1)
    return weight.to(torch.float8_e4m3fn), scale


@pytest.fixture(autouse=True)
def cpu_projection_math(monkeypatch):
    def quantize(x):
        # Test inputs are exactly representable; this isolates shard/group
        # ordering from the separately owned GPU quantizer's rounding.
        return x.to(torch.float8_e4m3fn), torch.ones((*x.shape[:-1], 1), dtype=torch.float32)

    def gemm(a, b, output):
        output.copy_((a[0].float() * a[1]) @ (b[0].float() * b[1]).transpose(-1, -2))

    deepgemm = ModuleType("deepgemm")
    deepgemm.fp8_gemm = gemm
    lightop = ModuleType("lightop")
    quant = ModuleType("lightop.quant")
    quant.per_token_quant_fp8 = quantize
    lightop.quant = quant
    for name, module in (("deepgemm", deepgemm), ("lightop", lightop), ("lightop.quant", quant)):
        monkeypatch.setitem(sys.modules, name, module)
    assert not torch.cuda.is_initialized()
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig("cpu"))):
        yield
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("tp, size", [(1, 129280), (2, 129280), (4, 129280), (8, 129280),
                                     (1, 127), (2, 127), (4, 127)])
def test_native_head_shards_and_padding_match_full_logits(monkeypatch, tp, size):
    width = 32
    weight, scale = _weights(size, width)
    x = ((torch.arange(3 * width).reshape(3, width) % 5) - 2).to(torch.bfloat16)
    expected = (x.float() @ (weight.float() * scale).T).to(x.dtype)
    local_logits = []
    for rank in range(tp):
        _group(monkeypatch, tp, rank)
        head = vocab.ParallelLMHead(size, width, params_dtype=torch.bfloat16)
        assert projections.bind_vocab_head(head, {"head.weight_scale_inv"}, "head")
        root = torch.nn.Module()
        root.lm_head = head
        assert AutoWeightsLoader(root).load_weights([
            ("lm_head.weight", weight), ("lm_head.weight_scale_inv", scale)]) == {
                "lm_head.weight", "lm_head.weight_scale_inv"}
        start, valid = head.shard_indices.org_vocab_start_index, head.num_org_embeddings_per_partition
        assert torch.equal(head.weight[:valid].view(torch.uint8),
                           weight[start:start + valid].view(torch.uint8))
        assert torch.equal(head.weight_scale_inv[:valid], scale[start:start + valid])
        assert bool((head.weight[valid:].float() == 0).all())
        assert bool((head.weight_scale_inv[valid:] == 0).all())
        for parameter in (head.weight, head.weight_scale_inv):
            assert (parameter.tp_rank, parameter.tp_size) == (rank, tp)
        local_logits.append(head.quant_method.apply(head, x))

    collective_calls = []

    def gather(local, *args, **kwargs):
        # Replace communication only. Core _get_logits/_gather_logits still
        # choose whether to gather and remove padding after the collective.
        assert local.shape == local_logits[-1].shape
        collective_calls.append(local.shape)
        return torch.cat(local_logits, -1)

    monkeypatch.setattr(logits, "tensor_model_parallel_gather", gather)
    monkeypatch.setattr(logits, "tensor_model_parallel_all_gather", gather)
    processor = logits.LogitsProcessor(size)
    actual = processor._get_logits(x, head, None)
    assert torch.equal(actual, expected)
    assert len(collective_calls) == (1 if tp > 1 else 0)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_native_wo_a_column_shards_preserve_group_projection(monkeypatch, tp):
    groups, heads, dim, rank = 8, 16, 4, 4
    width = heads * dim // groups
    weight, scale = _weights(groups * rank, width)
    x = ((torch.arange(3 * heads * dim).reshape(3, heads, dim) % 7) - 3).to(torch.bfloat16)
    expected = (x.reshape(3, groups, width).transpose(0, 1).float() @
                (weight.float() * scale).reshape(groups, rank, width).transpose(1, 2))
    outputs = []
    for index in range(tp):
        _group(monkeypatch, tp, index)
        wo_a = linear.ColumnParallelLinear(width, groups * rank, bias=False,
            params_dtype=torch.bfloat16, return_bias=False)
        attention = SimpleNamespace(wo_a=wo_a, n_local_groups=groups // tp,
            n_local_heads=heads // tp, head_dim=dim, o_lora_rank=rank,
            _wo_b_after_wo_a=lambda z: z)
        projections.bind_wo_a([SimpleNamespace(attn=attention)],
                             {"layers.0.attn.wo_a.weight_scale_inv"}, "layers")
        wo_a.weight.weight_loader(wo_a.weight, weight)
        wo_a.weight_scale_inv.weight_loader(wo_a.weight_scale_inv, scale)
        local = x[:, index * (heads // tp):(index + 1) * (heads // tp)]
        outputs.append(attention._o_proj(local, None))
    expected = expected.transpose(0, 1).reshape(3, groups * rank).to(x.dtype)
    assert torch.equal(torch.cat(outputs, -1), expected)


def test_markov_head_remains_replicated_under_target_tp(monkeypatch):
    _group(monkeypatch, 2, 1)
    markov = DSparkMarkovHead(128, 128, 32, prefix="markov")
    head = markov.markov_w2
    assert projections.bind_vocab_head(head, {"mtp.2.markov_head.head.weight_scale_inv"},
                                       "mtp.2.markov_head.head")
    weight, scale = _weights(128, 32)
    head.weight.weight_loader(head.weight, weight)
    head.weight_scale_inv.weight_loader(head.weight_scale_inv, scale)
    assert torch.equal(head.weight.view(torch.uint8), weight.view(torch.uint8))
    assert torch.equal(head.weight_scale_inv, scale)
    assert head.tp_size == head.weight.tp_size == head.weight_scale_inv.tp_size == 1
