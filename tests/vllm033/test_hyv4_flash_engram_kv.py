# SPDX-License-Identifier: Apache-2.0
"""Check the packed and TP-sharded Engram projection on CPU."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from hcu_vllm_das.models.hy_v4_flash.engram import EngramKVProjection


@pytest.mark.parametrize("rows", [1, 7, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cuts", [(0, 48), (0, 16, 48), (0, 16, 32, 48)])
def test_projection_shards(rows, dtype, cuts):
    rng = torch.Generator().manual_seed(111)
    x = torch.randn(rows, 48, generator=rng, dtype=dtype)
    weights = torch.randn(5, 32, 48, generator=rng, dtype=dtype)
    bias = torch.randn(5, 32, generator=rng, dtype=dtype)
    partials, original = [], []
    for rank, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        layer = EngramKVProjection(32, 4, 48, lo, hi, rank).to(dtype)
        for i in (4, 1, 3, 0, 2):
            layer.load_part("bias", bias[i], i)
            layer.load_part("weight", weights[i], i)
        xx = x[:, lo:hi].contiguous()
        partials.append(layer(xx))
        old = [
            F.linear(xx, w[:, lo:hi].contiguous(), b if rank == 0 else torch.zeros_like(b))
            for w, b in zip(weights, bias)
        ]
        original.append(torch.cat(old, -1))
        torch.testing.assert_close(partials[-1], original[-1])
    torch.testing.assert_close(sum(partials), sum(original))
    for i, part in enumerate(sum(partials).split(32, dim=-1)):
        torch.testing.assert_close(part, sum(original)[:, i*32 : (i+1)*32])


def test_bad_projection():
    layer = EngramKVProjection(32, 4, 48, 16, 48, 1)
    with pytest.raises(ValueError):
        layer.load_part("weight", torch.ones(32, 48), 5)
    with pytest.raises(ValueError):
        layer.load_part("weight", torch.ones(32, 32), 1)
    with pytest.raises(ValueError):
        layer.load_part("bias", torch.ones(31), 4)


@pytest.mark.parametrize("prefix", ["layers.1.engram.", "layers.0.engram_layer."])
@pytest.mark.parametrize("rank,lo,hi", [(0, 0, 4), (1, 4, 11)])
def test_legacy_checkpoint_shards(prefix, rank, lo, hi):
    from hcu_vllm_das.models.hy_v4_flash.model import (
        HYV4FlashForCausalLM,
        HYV4FlashModel,
    )

    class ProjectionModel(torch.nn.Module):
        _record_part = HYV4FlashModel._record_part
        load_weights = HYV4FlashModel.load_weights
        verify_loaded_parts = HYV4FlashModel.verify_loaded_parts

    model = ProjectionModel()
    model.config = SimpleNamespace(engram_layer_ids=[1], num_hidden_layers=1,
                                   num_nextn_predict_layers=0)
    model.engram_hash = object()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    engram = model.layers[0].engram_layer = torch.nn.Module()
    engram.hc_mult = 4
    engram.multi_head_embedding = SimpleNamespace(fp8=False)
    proj = engram.kv_proj = EngramKVProjection(8, 4, 11, lo, hi, rank).float()
    target = "layers.0.engram_layer."
    # Only projection weights are under test. The frozen tables arrived earlier.
    model.loaded_parts = {target + suffix: {None} for suffix in (
        "lookup_table", "multi_head_embedding.embedding.weight",
    )}
    owner = SimpleNamespace(config=model.config, _seen_weights=set())
    weight = torch.arange(5 * 8 * 11).reshape(5, 8, 11).float()
    bias = torch.arange(5 * 8).reshape(5, 8).float()
    rows = []
    for i in (4, 1, 3, 0, 2):
        name = "model." + prefix + ("value_proj" if i == 4 else f"key_projs.{i}")
        rows.extend([(name + ".bias", bias[i]), (name + ".weight", weight[i])])
    mapped = [(name.removeprefix("model."), value) for name, value in
              HYV4FlashForCausalLM._target_weights(owner, rows)]
    assert model.load_weights(mapped[:-1]) == {
        target + "kv_proj.weight", target + "kv_proj.bias",
    }
    with pytest.raises(ValueError, match="Incomplete Flash checkpoint shards"):
        model.verify_loaded_parts()
    model.load_weights(mapped[-1:])
    model.verify_loaded_parts()
    torch.testing.assert_close(proj.weight, weight[:, :, lo:hi].flatten(0, 1))
    torch.testing.assert_close(proj.bias, bias.flatten() * (rank == 0))
    with pytest.raises(ValueError, match="Duplicate Flash checkpoint weight or shard"):
        model.load_weights(mapped[:1])
