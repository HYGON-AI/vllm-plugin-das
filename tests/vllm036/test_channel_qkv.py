# SPDX-License-Identifier: Apache-2.0
"""Channel FP8 must never get stuck in the block-scale pending map."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.models import mimo_v2, mimo_v2_mtp

from hcu_vllm_das.quantization import channel_qkv


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("scale_first", [False, True])
@pytest.mark.parametrize("tp,rank", [(1, 0), (2, 1), (4, 3), (8, 6)])
def test_real_core_qkv(monkeypatch, draft, scale_first, tp, rank):
    module = mimo_v2_mtp if draft else mimo_v2
    base = module.MiMoV2MTP if draft else module.MiMoV2Model
    monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(mimo_v2, "is_pp_missing_parameter", lambda *_: False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    class Model(base):
        def get_expert_mapping(self):
            return []

    channel_qkv._bind(Model)
    model = Model.__new__(Model)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        attention_projection_layout="fused_qkv", num_key_value_heads=2,
    )
    path = ("model.mtp." if draft else "") + "layers.0.self_attn"
    attn = model
    for key in path.split("."):
        attn.add_module(key, nn.Module())
        attn = getattr(attn, key)
    attn.total_num_heads, attn.total_num_kv_heads = 8, 4
    attn.head_dim, attn.v_head_dim = 2, 1
    proj = attn.qkv_proj = QKVParallelLinear.__new__(QKVParallelLinear)
    nn.Module.__init__(proj)
    proj.loaded_shard_ids = {}
    proj.tp_rank, proj.tp_size = rank, tp
    proj.head_size, proj.v_head_size = 2, 1
    proj.num_heads, proj.num_kv_heads = 8 // tp, max(1, 4 // tp)
    proj.num_kv_head_replicas = max(1, tp // 4)
    expected = torch.arange(28).view(2, 14).split([8, 4, 2], dim=1)
    indices = []
    for part, size in zip(expected, (tp, min(tp, 4), min(tp, 4))):
        indices.extend(part.flatten().chunk(size)[rank * size // tp].tolist())
    fields = ["weight", "weight_scale"]
    for field, cols in zip(fields, [3, 1]):
        dtype = torch.float8_e4m3fn if cols == 3 else torch.float32
        param = nn.Parameter(torch.zeros(len(indices), cols, dtype=dtype), False)
        setattr(proj, field, param)
        param.weight_loader = proj.weight_loader
        param.output_dim = 0
    for field in reversed(fields) if scale_first else fields:
        name = f"{path}.qkv_proj.{field}"
        p = getattr(proj, field)
        data = torch.arange(28).view(-1, 1).expand(28, p.size(1)).to(p.dtype)
        assert model.load_weights([(name, data)]) == {name}
        torch.testing.assert_close(p.float(), data.float()[indices])
    assert not getattr(model, "_pending_fp8_qkv_proj", {})
    assert not getattr(model, "_pending_qkv_proj", {})


def test_channel_guard_and_shape(monkeypatch):
    key = "attn.qkv_proj.weight"
    weight = torch.zeros(12, 2, dtype=torch.float8_e4m3fn)
    proj = SimpleNamespace(weight=weight)
    attn = SimpleNamespace(qkv_proj=proj, total_num_heads=4, total_num_kv_heads=2,
                           head_dim=2, v_head_dim=1)
    model = SimpleNamespace(get_submodule=lambda _: attn)
    original = [(key, weight), (key + "_scale_inv", torch.ones(2, 2))]
    assert list(channel_qkv._projections(model, original, 2)) == original
    proj.weight_scale = torch.ones(12, 1)
    with pytest.raises(ValueError, match="Invalid channel"):
        list(channel_qkv._projections(model, original, 2))
    with pytest.raises(ValueError, match="chunk count"):
        list(channel_qkv._projections(model, original, 3))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(channel_qkv, "_bind", lambda *_: pytest.fail("bound"))
    channel_qkv.install()
