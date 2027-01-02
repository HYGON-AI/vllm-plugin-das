# SPDX-License-Identifier: Apache-2.0
"""Exercise CT selection, TP replicas and the Core loader's forwarded kwargs."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

from hcu_vllm_das.quantization import channel_w4a8, mixed_projection as mixed


class TestMergedLinearStub(nn.Module):
    __test__ = False

    def __init__(self, input_size, output_sizes, *, replicated_shard_ids,
                 tp_size, prefix, quant_config, bias):
        super().__init__()
        self.replicas = replicated_shard_ids
        self.widths = [width if i in self.replicas else width // tp_size
                       for i, width in enumerate(output_sizes)]
        self.output_size_per_partition = sum(self.widths)
        self.prefix = prefix
        self.weight = nn.Parameter(torch.zeros(self.output_size_per_partition, input_size))

    def forward(self, x):
        return x @ self.weight.T, None


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(channel_w4a8, "_is_hcu", lambda: True)
    rule = dict(weights=dict(num_bits=8, strategy="channel", type="int"),
                input_activations=dict(num_bits=8, strategy="token", type="int", dynamic=True),
                format="int-quantized")
    quant = CompressedTensorsConfig({"Linear": rule}, [r"re:.*\.(beta|aux1|aux2)$"], "int-quantized")
    quant.packed_modules_mapping = {"packed": ["q", "k", "v", "beta", "aux1", "aux2"]}
    module = SimpleNamespace(_Glm5NextMergedColumnParallelLinear=TestMergedLinearStub)
    mixed._bind_linear(module)
    mixed._bind_linear(module)

    def build():
        return module._Glm5NextMergedColumnParallelLinear(
            3, [8, 8, 8, 4, 2, 2], replicated_shard_ids=(4, 5), tp_size=2,
            prefix="layers.0.attn.packed", bias=False, quant_config=quant)

    return quant, build


def test_mixed_packed_order_and_tp_replication(setup):
    _, build = setup
    layer = build()
    assert [p.prefix for p in layer.parts] == ["layers.0.attn.q", "layers.0.attn.beta"]
    assert [p.replicas for p in layer.parts] == [(), (1, 2)]
    assert layer.output_size_per_partition == 18
    for i, part in enumerate(layer.parts):
        nn.init.constant_(part.weight, i + 1)
    out, bias = layer(torch.ones(2, 3))
    assert bias is None
    torch.testing.assert_close(out, torch.tensor([[3.] * 12 + [6.] * 6] * 2))


def test_core_loader_receives_shard_and_scale_names(setup):
    _, build = setup

    class Model(nn.Module):
        def load_weights(self, weights):
            return list(weights)

    module = SimpleNamespace(Glm5NextModel=Model)
    mixed._bind_loader(module)
    mixed._bind_loader(module)
    model = Model()
    model.attn = nn.Module()
    model.attn.packed = build()
    weights = [
        ("attn.v.weight_scale", 1), ("attn.aux1.weight", 2),
        ("attn.q.weight", 3), ("other.q.weight", 4), ("attn.beta.weight", 5),
    ]
    assert model.load_weights(iter(weights)) == [
        ("attn.packed.parts.0.weight_scale", 1, {"loaded_shard_id": 2}),
        ("attn.packed.parts.1.weight", 2, {"loaded_shard_id": 1}),
        ("attn.packed.parts.0.weight", 3, {"loaded_shard_id": 0}),
        weights[3], ("attn.packed.parts.1.weight", 5, {"loaded_shard_id": 0}),
    ]
    assert model.load_weights([("attn.aux2.weight", 6)]) == [
        ("attn.packed.parts.1.weight", 6, {"loaded_shard_id": 2})]
    with pytest.raises(ValueError, match="pre-sharded"):
        model.load_weights([("attn.q.weight", 7, {"loaded_shard_id": 0})])


@pytest.mark.parametrize("mode", ["uniform", "packed_ignore", "packed_rule"])
def test_preserves_core_precedence(setup, mode):
    quant, build = setup
    if mode == "uniform":
        quant.ignore.clear()
    elif mode == "packed_ignore":
        quant.ignore.append("layers.0.attn.packed")
    elif mode == "packed_rule":
        quant.target_scheme_map[r"re:.*\.packed$"] = quant.target_scheme_map["Linear"]
    assert type(build()) is TestMergedLinearStub


def test_master_off_keeps_storage_without_enabling_int8_kernel(setup, monkeypatch):
    quant, build = setup
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not channel_w4a8._channel_int8(quant.target_scheme_map["Linear"])
    assert len(build().parts) == 2


def test_mixed_does_not_silently_invent_unsupported_scheme(setup):
    quant, build = setup
    quant.target_scheme_map["Linear"]["weights"]["num_bits"] = 4
    with pytest.raises(ValueError, match="Unsupported mixed"):
        build()


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("storage", ["ct", "slim_ignore", "slim_scopes"])
@pytest.mark.parametrize("tp_size, rank", [(2, 1), (4, 3)])
def test_glm5next_core_reloads_scales_and_replicated_shards(
    monkeypatch, tp_size, rank, storage, enabled,
):
    """Use real Core TP loaders with a small checkpoint on a nonzero rank."""
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear
    from vllm.models.glm5next.common import kda, model

    monkeypatch.setattr(channel_w4a8, "_is_hcu", lambda: True)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", enabled)
    for module in (linear, parameter):
        for name, value in (("get_tensor_model_parallel_rank", rank),
                            ("get_tensor_model_parallel_world_size", tp_size)):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda value=value: value)

    class ShardModel(model.Glm5NextModel):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(n_routed_experts=None, mla_use_nope=False)
            self.use_mega_moe = False
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].self_attn = nn.Module()

    # Never rebind a global Core module in a shared pytest process.
    module = SimpleNamespace(Glm5NextModel=ShardModel,
                             _Glm5NextMergedColumnParallelLinear=kda._Glm5NextMergedColumnParallelLinear)
    mixed._bind_linear(module)
    mixed._bind_loader(module)
    quant = CompressedTensorsConfig.from_config({
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "ignore": [r"re:.*\.self_attn\.(b|f_a|g_a)_proj$"],
        "config_groups": {"dense": {
            "targets": ["Linear"],
            "weights": dict(type="int", num_bits=8, strategy="channel"),
            "input_activations": dict(type="int", num_bits=8, strategy="token", dynamic=True),
        }},
    })
    if storage != "ct":
        from hcu_vllm_das.slimquant import SlimQuantConfig

        gates = ["self_attn." + n + "_proj" for n in ("b", "f_a", "g_a")]
        scopes = ({"ignore": ["language_model.model.layers.0." + n for n in gates]}
                  if storage == "slim_ignore" else {"modules_to_not_convert": gates})
        quant = SlimQuantConfig({"quant_method": "slimquant_w4a8", **scopes})
    quant.packed_modules_mapping = model.Glm5NextForConditionalGeneration.packed_modules_mapping
    prefix = "layers.0.self_attn."
    packed = prefix + "in_proj_qkvbfg_a"
    names = quant.packed_modules_mapping["in_proj_qkvbfg_a"]
    widths = [64, 64, 64, 32, 16, 16]
    core = ShardModel()
    with torch.device("cpu"):
        proj = module._Glm5NextMergedColumnParallelLinear(
            64, widths, (4, 5), tp_size, prefix="language_model.model." + packed,
            quant_config=quant, bias=False, params_dtype=torch.bfloat16)
    core.layers[0].self_attn.in_proj_qkvbfg_a = proj
    scales = [torch.arange(64, dtype=torch.float32).view(-1, 1) + 100 * i for i in range(3)]
    weights = [torch.arange(width).view(-1, 1).expand(-1, 64).to(
        torch.int8 if i < 3 else torch.bfloat16) + i * 10 for i, width in enumerate(widths)]
    assert core.load_weights([(prefix + names[i] + ".weight_scale", scales[i])
                              for i in (2, 0, 1)]) == {packed + ".parts.0.weight_scale"}
    assert core.load_weights([(prefix + names[i] + ".weight", weights[i])
                              for i in reversed(range(6))]) == {
        packed + ".parts.0.weight", packed + ".parts.1.weight"}
    qkv, gates = proj.parts
    torch.testing.assert_close(qkv.weight_scale, torch.cat([s.chunk(tp_size)[rank] for s in scales]))
    torch.testing.assert_close(qkv.weight, torch.cat([w.chunk(tp_size)[rank] for w in weights[:3]]))
    torch.testing.assert_close(gates.weight, torch.cat([weights[3].chunk(tp_size)[rank], *weights[4:]]))
    # Reload a single replicated gate. Its sibling and the rank-local b must survive.
    updated = weights[4] + 1
    assert core.load_weights([(prefix + names[4] + ".weight", updated)]) == {packed + ".parts.1.weight"}
    torch.testing.assert_close(gates.weight, torch.cat([weights[3].chunk(tp_size)[rank], updated, weights[5]]))
