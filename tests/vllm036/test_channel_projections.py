# SPDX-License-Identifier: Apache-2.0
"""Check the target and draft streams independently of filesystem shard order."""
import pytest
import torch

from hcu_vllm_das.quantization.channel_projections import dense_channel_projections


def convert(items, draft=False):
    return list(dense_channel_projections(items, draft=draft, dtype=torch.bfloat16))


@pytest.mark.parametrize("draft,projection,head", [
    (False, "layers.3.attn.wo_a", "head"),
    (True, "mtp.0.attn.wo_a", "mtp.2.markov_head.head"),
])
@pytest.mark.parametrize("suffix", ["weight_scale_inv", "weight_scale", "scale"])
def test_interleaved_scales_and_mixed_projection_storage(draft, projection, head, suffix):
    value = torch.arange(-6, 6).reshape(4, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([0.25, 2., 1.5, 0.5])
    dense = torch.ones(3, 4, dtype=torch.bfloat16)
    dense_key = ("mtp.1" if draft else "layers.4") + ".attn.wo_a.weight"
    other = "head.weight" if draft else "mtp.2.markov_head.head.weight"
    result = dict(convert(iter([
        (projection + "." + suffix, scale[:, None]),
        (head + ".weight", value),
        (dense_key, dense),
        (other, value),
        ("layers.3.attn.wq_a.weight", value),
        (projection + ".weight", value),
        (head + "." + suffix, scale.flip(0)),
    ]), draft))
    assert len(result) == 5
    assert result[dense_key] is dense
    assert result[other] is result["layers.3.attn.wq_a.weight"] is value
    for name, factor in ((projection, scale), (head, scale.flip(0))):
        output = result[name + ".weight"]
        expected = (value.float() * factor[:, None]).bfloat16()
        assert output.dtype == expected.dtype and torch.equal(output, expected)


def test_projection_conversion_spans_chunks_without_mutating_storage():
    value = torch.ones(4097, 3).to(torch.float8_e4m3fn)
    scale = torch.arange(1, 4098, dtype=torch.float32)
    result, = convert([("head.weight", value), ("head.weight_scale_inv", scale)])
    assert result[0] == "head.weight"
    assert torch.equal(result[1], scale[:, None].expand(-1, 3).bfloat16())
    assert torch.all(value.float() == 1)


def test_partial_pairs_cannot_leak_into_another_load():
    weight = ("head.weight", torch.ones(2, 3).to(torch.float8_e4m3fn))
    scale = ("head.weight_scale_inv", torch.ones(2, 1))
    for half in (weight, scale):
        with pytest.raises(ValueError, match="Incomplete"):
            convert([half])
        with pytest.raises(ValueError, match="duplicate"):
            convert([half, half])
    with pytest.raises(ValueError, match="duplicate"):
        convert([weight, scale, scale])
    with pytest.raises(ValueError, match="unexpected scale"):
        convert([scale, ("head.weight", torch.ones(2, 3, dtype=torch.bfloat16))])
    assert len(convert([weight, scale])) == 1


@pytest.mark.parametrize("invalid", [torch.ones(1), torch.ones(2, 2),
                                     torch.ones(2, dtype=torch.bfloat16)])
def test_reject_non_channel_scale(invalid):
    value = torch.ones(2, 3).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="one FP32 scale per row"):
        convert([("head.weight", value), ("head.weight_scale_inv", invalid)])


@pytest.mark.parametrize("draft", [False, True])
def test_projection_conversion_precedes_core_mapping_only_on_channel_route(monkeypatch, draft):
    if draft:
        from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM as model
        head = "mtp.0.markov_head.head"
    else:
        from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM as model
        head = "head"

    obj = model.__new__(model)
    torch.nn.Module.__init__(obj)
    monkeypatch.setattr(model.__bases__[0], "load_weights", lambda self, weights: weights)
    value = torch.ones(2, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5], [2.]])
    raw = [(head + ".weight_scale_inv", scale), (head + ".weight", value)]
    assert obj.load_weights(raw) is raw
    obj._hcu_channel_projection_dtype = torch.bfloat16
    result, = obj.load_weights(iter(raw))
    assert result[0] == head + ".weight"
    assert torch.equal(result[1], scale.expand(-1, 3).bfloat16())
