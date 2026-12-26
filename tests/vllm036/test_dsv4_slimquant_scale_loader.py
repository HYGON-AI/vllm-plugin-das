"""Exercise the real Core V4/DSpark loaders and expert TP/EP scale slicing."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.models import dsv4_slimquant as candidate
from hcu_vllm_das.quantization.dsv4_scale_loader import (
    ChannelScaleParameters, load_channel_scales,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.models.deepseek_v4.amd import model as core


def experts(tp_rank, ep_rank, tp_size, ep_size):
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    layer.quant_method = SimpleNamespace()
    layer.moe_config = SimpleNamespace(num_experts=8,
        tp_rank=tp_rank, is_act_and_mul=True,
        moe_parallel_config=SimpleNamespace(tp_size=tp_size),
    )
    layer.shared_expert_online_loader = None
    local_experts = 8 // ep_size
    start = ep_rank * local_experts
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0,
        map_global_to_local=lambda expert: expert - start
        if start <= expert < start + local_experts else -1,
    )
    for name, shape in (
        ("w13_weight_scale", (local_experts, 16 // tp_size, 1)),
        ("w2_weight_scale", (local_experts, 6, 1)),
    ):
        parameter = torch.nn.Parameter(torch.zeros(shape), requires_grad=False)
        parameter.quant_method = "channel"
        parameter.weight_loader = layer.weight_loader
        layer.register_parameter(name, parameter)
    return layer


def tiny(role, tp_rank=0, ep_rank=0, tp_size=1, ep_size=1):
    cls = (candidate.ChannelDeepseekV4Model if role == "main"
           else candidate.DSparkDeepseekV4ForCausalLM)
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model._hcu_channel_scales = True
    model.config = SimpleNamespace(n_routed_experts=8, n_shared_experts=1, expert_dtype="int4")
    block = torch.nn.Module()
    block.ffn = torch.nn.Module()
    block.ffn.use_mega_moe = False
    block.ffn.experts = torch.nn.Module()
    block.ffn.experts.routed_experts = experts(tp_rank, ep_rank, tp_size, ep_size)
    if role == "main":
        model.layers = torch.nn.ModuleList([block])
        model.fused_shared_expert_layers = set()
        model.use_mega_moe = False
    else:
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([block])
        model.model.confidence_head = None
    return model, block.ffn.experts.routed_experts


@pytest.mark.parametrize("role", ["main", "draft"])
@pytest.mark.parametrize("tp_size,tp_rank,ep_size,ep_rank", [
    (1, 0, 1, 0), (2, 0, 1, 0), (2, 1, 1, 0),
    (1, 0, 8, 7), (2, 1, 2, 1),
])
@pytest.mark.parametrize("projection", ["w1", "w2", "w3"])
def test_real_streaming_loader_preserves_tp_ep_and_parameter_identity(
    role, tp_size, tp_rank, ep_size, ep_rank, projection,
):
    model, layer = tiny(role, tp_rank, ep_rank, tp_size, ep_size)
    parameter = layer.w2_weight_scale if projection == "w2" else layer.w13_weight_scale
    original_method = model.named_parameters.__func__
    parameters_before = dict(model.named_parameters())
    values = torch.arange(6 if projection == "w2" else 8).reshape(-1, 1).float()
    key = f"layers.0.ffn.experts.7.{projection}.weight_scale_inv"
    if role == "draft":
        key = f"mtp.0.ffn.experts.7.{projection}.scale"
    loaded = model.load_weights(iter([(key, values)]))
    local_id = 7 % (8 // ep_size)
    if projection == "w2":
        torch.testing.assert_close(parameter[local_id], values)
    else:
        width = 8 // tp_size
        offset = width if projection == "w3" else 0
        torch.testing.assert_close(
            parameter[local_id, offset:offset + width],
            values[tp_rank * width:(tp_rank + 1) * width],
        )
    assert loaded and all(not name.endswith("_scale_inv") for name in loaded)
    assert model.named_parameters.__func__ is original_method
    assert dict(model.named_parameters()).keys() == parameters_before.keys()
    assert all(dict(model.named_parameters())[name] is value
               for name, value in parameters_before.items())
    assert "named_parameters" not in vars(model)


@pytest.mark.parametrize("role", ["main", "draft"])
def test_nonlocal_expert_does_not_write_local_storage(role):
    model, layer = tiny(role, ep_rank=7, ep_size=8)
    key = ("layers.0.ffn.experts.0.w1.weight_scale_inv" if role == "main"
           else "mtp.0.ffn.experts.0.w1.scale")
    model.load_weights(iter([(key, torch.ones(8, 1))]))
    assert torch.count_nonzero(layer.w13_weight_scale) == 0


def test_real_loader_failure_leaves_no_alias_or_instance_mutation():
    model, _ = tiny("main")
    before = tuple(model.named_parameters())
    with pytest.raises(KeyError):
        model.load_weights(iter([("missing.weight_scale_inv", torch.ones(1))]))
    assert tuple(model.named_parameters()) == before
    assert "named_parameters" not in vars(model)


class TinyLookup(ChannelScaleParameters, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)


def test_real_inv_parameter_wins_and_scope_is_thread_local():
    model = TinyLookup()
    model.weight_scale_inv = torch.nn.Parameter(torch.full((1,), 7.0), requires_grad=False)

    def loader(module, weights):
        params = dict(module.named_parameters())
        assert params["weight_scale_inv"] is model.weight_scale_inv
        with ThreadPoolExecutor(1) as pool:
            assert list(pool.submit(lambda: dict(model.named_parameters())).result()) == [
                "weight_scale", "weight_scale_inv",
            ]
        return {"weight_scale_inv"}

    assert load_channel_scales(model, loader, iter(())) == {"weight_scale_inv"}


def test_aliases_are_visible_only_inside_original_loader():
    model = TinyLookup()

    def loader(module, weights):
        assert module is model
        params = dict(module.named_parameters())
        assert params["weight_scale_inv"] is params["weight_scale"]
        with ThreadPoolExecutor(1) as pool:
            assert list(pool.submit(lambda: dict(model.named_parameters())).result()) == ["weight_scale"]
        return {"weight_scale_inv"}

    assert load_channel_scales(model, loader, iter(())) == {"weight_scale"}
    assert list(dict(model.named_parameters())) == ["weight_scale"]


@pytest.mark.parametrize("role", ["main", "draft"])
def test_real_merged_linear_scale_loader_keeps_both_shards(role, monkeypatch):
    from vllm.model_executor import parameter as parameter_owner
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    monkeypatch.setattr(parameter_owner, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter_owner, "get_tensor_model_parallel_world_size", lambda: 1)
    model, _ = tiny(role)
    block = model.layers[0] if role == "main" else model.model.layers[0]
    block.ffn.shared_experts = torch.nn.Module()
    linear = MergedColumnParallelLinear(16, [4, 4], bias=False, disable_tp=True)
    scales = parameter_owner.ChannelQuantScaleParameter(
        data=torch.zeros(8, 1), output_dim=0, weight_loader=linear.weight_loader_v2,
    )
    linear.register_parameter("weight_scale", scales)
    block.ffn.shared_experts.gate_up_proj = linear
    first, second = torch.arange(4).float().reshape(4, 1), torch.arange(4, 8).float().reshape(4, 1)
    prefix = "layers.0" if role == "main" else "mtp.0"
    suffix = "weight_scale_inv" if role == "main" else "scale"
    loaded = model.load_weights(iter([
        (f"{prefix}.ffn.shared_experts.w1.{suffix}", first),
        (f"{prefix}.ffn.shared_experts.w3.{suffix}", second),
    ]))
    torch.testing.assert_close(scales, torch.cat((first, second)))
    assert len(loaded) == 1
    assert all(name.endswith("gate_up_proj.weight_scale") for name in loaded)
