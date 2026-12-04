# SPDX-License-Identifier: Apache-2.0
"""SlimQuant W8A8 format selection and exact raw checkpoint loading."""

import copy
from types import SimpleNamespace

import pytest
import torch

from tests.vllm033.test_slimquant import checkpoint_config, native, native_parallel


def w8_config():
    raw = checkpoint_config()
    raw["quant_method"] = "slimquant_w8a8"
    raw["mixed_precision"]["experts"].update(format="int8-per-channel", weight_bits=8)
    return raw


def test_w8_policy_reuses_dense_and_excludes_unlisted_projections():
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )

    raw = w8_config()
    original = copy.deepcopy(raw)
    config = SlimQuantW8A8Config.from_config(raw)
    layer = object.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(layer)
    assert (
        type(config.get_quant_method(layer, "model.layers.0.self_attn.q_proj"))
        is CompressedTensorsLinearMethod
    )
    assert (
        type(config.get_quant_method(layer, "model.layers.0.self_attn.o_proj"))
        is UnquantizedLinearMethod
    )
    assert config.get_name() == "slimquant_w8a8"
    assert raw == original


@pytest.mark.parametrize("packed", [False, True])
def test_w8_and_w4_do_not_accept_each_others_expert_format(packed):
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantW8A8Config

    raw = checkpoint_config() if packed else w8_config()
    cls = SlimQuantW8A8Config if packed else SlimQuantConfig
    raw["quant_method"] = cls.get_name()
    with pytest.raises(ValueError, match="requires declared expert format"):
        cls.from_config(raw)


def test_int8_backend_honors_main_shared_expert_configuration():
    from hcu_vllm_das.moe.int8_experts import config_rejection
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        MoEActivation,
        RoutingMethodType,
    )

    config = FusedMoEConfig(
        num_experts=256,
        num_local_experts=256,
        num_logical_experts=256,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=512,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        moe_backend="aiter",
    )
    assert config_rejection(config) is None
    config.is_fused_shared_expert_requested = True
    assert "shared expert fusion" in config_rejection(config)


@native
def test_w8_fused_expert_checkpoint_preserves_full_int8_values_and_scale_units(
    native_parallel,
):
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (
        CompressedTensorsW8A8Int8MoEMethod,
    )

    with torch.device("cuda:0"):
        runner = FusedMoEFactory(
            num_experts=4,
            top_k=2,
            hidden_size=256,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            prefix="model.layers.0.mlp.experts",
            quant_config=SlimQuantW8A8Config.from_config(w8_config()),
        )
    layer = runner.routed_experts
    assert type(layer.quant_method) is CompressedTensorsW8A8Int8MoEMethod
    raw = {}
    weights = []
    for name, shape in [("gate_up_proj", (4, 256, 256)), ("down_proj", (4, 256, 128))]:
        weight = (
            torch.arange(torch.tensor(shape).prod().item()).reshape(shape) % 256 - 128
        ).to(torch.int8)
        scale = torch.linspace(0.00012345, 0.01234567, shape[0] * shape[1]).reshape(
            *shape[:-1], 1
        )
        raw[name] = weight, scale
        weights.extend([(name, weight), (name + ".weight_scale", scale)])
    assert set(layer.load_weights(weights)) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
    }
    for prefix, name in [("w13", "gate_up_proj"), ("w2", "down_proj")]:
        weight, scale = raw[name]
        torch.testing.assert_close(
            getattr(layer, prefix + "_weight").cpu(), weight, rtol=0, atol=0
        )
        torch.testing.assert_close(
            getattr(layer, prefix + "_weight_scale").cpu(), scale, rtol=0, atol=0
        )
