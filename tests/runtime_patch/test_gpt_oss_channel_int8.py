"""CPU regression contracts for GPT-OSS channel INT8 checkpoint loading."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.core_fix import (
    patch_compressed_tensors_moe_targets,
    patch_gpt_oss_channel_scales,
    patch_gpt_oss_mlp_block,
)
from vllm_hcu.patch.worker.core_fix._common import PatchCompatibilityError


@pytest.mark.parametrize(
    ("schemes", "expected"),
    [
        ({"FusedMoE": "int8"}, "int8"),
        ({"Linear": "linear"}, "linear"),
        ({"Linear": "linear", "FusedMoE": "int8"}, "int8"),
        ({"RoutedExperts": "explicit", "FusedMoE": "int8"}, "explicit"),
        ({}, None),
    ],
)
def test_legacy_fused_moe_target_precedence_and_idempotence(schemes, expected):
    class CompressedTensorsConfig:
        def _add_fused_moe_to_target_scheme_map(self):
            if "RoutedExperts" not in self.target_scheme_map:
                if "Linear" in self.target_scheme_map:
                    self.target_scheme_map["RoutedExperts"] = (
                        self.target_scheme_map["Linear"]
                    )

        def get_quant_method(self, layer, prefix):
            return self.target_scheme_map.get("RoutedExperts")

    module = ModuleType(patch_compressed_tensors_moe_targets.TARGET_MODULE)
    module.CompressedTensorsConfig = CompressedTensorsConfig
    config = CompressedTensorsConfig()
    config.target_scheme_map = dict(schemes)
    assert patch_compressed_tensors_moe_targets.apply_to_module(module)
    assert not patch_compressed_tensors_moe_targets.apply_to_module(module)
    assert config.get_quant_method(None, "experts") == expected
    config._add_fused_moe_to_target_scheme_map()
    assert config.target_scheme_map.get("RoutedExperts") == expected
    assert all(
        config.target_scheme_map[name] == value for name, value in schemes.items()
    )


def _loader_module(*, tp_size=8, tp_rank=0, use_ep=False, missing=()):
    captured = []
    module = ModuleType(patch_gpt_oss_channel_scales.TARGET_MODULE)

    class GptOssModel:
        def __init__(self):
            self.config = SimpleNamespace(intermediate_size=16)
            self.parallel_config = SimpleNamespace(enable_expert_parallel=use_ep)
            experts = 2 if use_ep else 4
            intermediate = 16 if use_ep else (16 + tp_size - 1) // tp_size
            self.params = {
                "layers.0.mlp.experts.routed_experts.w13_weight_scale": torch.empty(
                    experts, 2 * intermediate, 1
                ),
                "layers.0.mlp.experts.routed_experts.w2_weight_scale": torch.empty(
                    experts, 6, 1
                ),
            }
            for parameter in self.params.values():
                parameter.quant_method = "channel"

        def named_parameters(self):
            return self.params.items()

        def _load_weights_other(
            self, ep_rank_end, ep_rank_start, heads_per_rank, head_start,
            weights, stacked_params_mapping,
        ):
            names = set()
            for name, weight in weights:
                captured.append((name, weight))
                names.add(name)
            return names

    def remap(weights, params):
        for name, weight in weights:
            if ".experts.routed_experts." not in name:
                name = name.replace(".experts.", ".experts.routed_experts.")
            yield name, weight

    module.GptOssModel = GptOssModel
    module.FusedMoEParallelConfig = SimpleNamespace(
        flatten_tp_across_dp_and_pcp=lambda **kwargs: (tp_size, tp_rank)
    )
    module.get_tensor_model_parallel_world_size = lambda: tp_size
    module.get_dp_group = lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    module.get_pcp_group = lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    module.cdiv = lambda dividend, divisor: (dividend + divisor - 1) // divisor
    module.remap_moe_expert_weights = remap
    module.is_pp_missing_parameter = lambda name, model: name in missing
    return module, GptOssModel(), captured


@pytest.mark.parametrize("tp_rank", range(8))
@pytest.mark.parametrize("use_ep", [False, True])
def test_channel_scales_shard_tp_or_ep_and_keep_other_weights_streaming(
    tp_rank, use_ep,
):
    module, model, captured = _loader_module(tp_rank=tp_rank, use_ep=use_ep)
    assert patch_gpt_oss_channel_scales.apply_to_module(module)
    assert not patch_gpt_oss_channel_scales.apply_to_module(module)
    gate = torch.arange(4 * 32, dtype=torch.float32).reshape(4, 1, 32)
    down = torch.arange(4 * 6, dtype=torch.float32).reshape(4, 1, 6)
    ordinary = torch.arange(6)
    weights = iter([
        ("layers.0.mlp.experts.w13_weight_scale", gate),
        ("layers.0.mlp.experts.w2_weight_scale", down),
        ("layers.0.attn.weight", ordinary),
    ])
    loaded = model._load_weights_other(3, 1, 8, 0, weights, [])
    gate_name, down_name = model.params
    expected_gate = gate[1:3] if use_ep else gate[:, :, 4 * tp_rank:4 * (tp_rank + 1)]
    expected_down = down[1:3] if use_ep else down
    torch.testing.assert_close(model.params[gate_name], expected_gate.transpose(1, 2))
    torch.testing.assert_close(model.params[down_name], expected_down.transpose(1, 2))
    assert loaded == {gate_name, down_name, "layers.0.attn.weight"}
    assert len(captured) == 1 and captured[0][1] is ordinary


@pytest.mark.parametrize("shape", [(4, 32), (4, 2, 16)])
def test_channel_scales_reject_invalid_export_layout(shape):
    module, model, _ = _loader_module()
    patch_gpt_oss_channel_scales.apply_to_module(module)
    with pytest.raises(ValueError, match="channel scales"):
        model._load_weights_other(4, 0, 8, 0, [
            ("layers.0.mlp.experts.w13_weight_scale", torch.ones(shape))
        ], [])


def _real_streamed_loader(monkeypatch, tp_size, tp_rank, use_ep, base_layer):
    from vllm.model_executor.models import gpt_oss

    monkeypatch.setattr(gpt_oss, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(gpt_oss, "get_dp_group",
                        lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(gpt_oss, "get_pcp_group",
                        lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(gpt_oss, "is_pp_missing_parameter", lambda name, model: False)
    monkeypatch.setattr(gpt_oss.FusedMoEParallelConfig, "flatten_tp_across_dp_and_pcp",
                        staticmethod(lambda **kwargs: (tp_size, tp_rank)))

    class StreamedModel(gpt_oss.GptOssModel):
        pass

    model = object.__new__(StreamedModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(intermediate_size=16)
    model.parallel_config = SimpleNamespace(enable_expert_parallel=use_ep)
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].mlp = torch.nn.Module()
    model.layers[0].mlp.experts = torch.nn.Module()
    parent = model.layers[0].mlp.experts
    if base_layer:
        parent.base_layer = torch.nn.Module()
        parent = parent.base_layer
    experts = object.__new__(gpt_oss.GptOssRoutedExperts)
    torch.nn.Module.__init__(experts)
    parent.routed_experts = experts
    ownership = {1: 1, 3: 0} if use_ep else {expert_id: expert_id for expert_id in range(4)}
    experts.expert_map_manager = SimpleNamespace(
        map_global_to_local=lambda expert_id: ownership.get(expert_id, -1),
    )
    experts.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(tp_rank=0 if use_ep else tp_rank),
    )
    experts.quant_method = SimpleNamespace()
    intermediate = 16 if use_ep else (16 + tp_size - 1) // tp_size
    for projection, channels in [("w13", 2 * intermediate), ("w2", 6)]:
        parameter = torch.nn.Parameter(torch.ones(len(ownership), channels, 1), requires_grad=False)
        parameter.weight_loader = experts.weight_loader
        parameter.quant_method = "channel"
        experts.register_parameter(f"{projection}_weight_scale", parameter)
    module = ModuleType(patch_gpt_oss_channel_scales.TARGET_MODULE)
    module.__dict__.update(vars(gpt_oss))
    module.GptOssModel = StreamedModel
    return module, model, ownership


@pytest.mark.parametrize("projection", ["w13", "w2"])
@pytest.mark.parametrize("strategy", ["tensor", "block", "group", None])
def test_non_channel_scale_metadata_delegates_even_with_channel_shaped_weights(
    projection, strategy,
):
    module, model, captured = _loader_module()
    name = f"layers.0.mlp.experts.routed_experts.{projection}_weight_scale"
    parameter = model.params[name]
    if strategy is None:
        del parameter.quant_method
    else:
        parameter.quant_method = strategy
    parameter.fill_(-1)
    weight = torch.ones(parameter.shape[0], 1, parameter.shape[1])
    patch_gpt_oss_channel_scales.apply_to_module(module)

    loaded = model._load_weights_other(4, 0, 8, 0, iter([(name, weight)]), [])

    assert loaded == {name}
    assert len(captured) == 1
    assert captured[0][0] == name
    assert captured[0][1] is weight
    assert torch.all(parameter == -1)


@pytest.mark.parametrize("projection", ["w13", "w2"])
@pytest.mark.parametrize("streamed", [False, True])
def test_fp8_block_scales_retain_real_core_loading(monkeypatch, projection, streamed):
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_fp8 as fp8,
    )

    module, model, _ = _real_streamed_loader(monkeypatch, 1, 0, False, False)
    model.config.intermediate_size = 256
    experts = model.layers[0].mlp.experts.routed_experts
    method = object.__new__(fp8.CompressedTensorsW8A8Fp8MoEMethod)
    FusedMoEMethodBase.__init__(method, SimpleNamespace(is_act_and_mul=True))
    method.weight_quant = QuantizationArgs(
        num_bits=8, type="float", strategy="block", block_structure=[128, 128],
        dynamic=False, symmetric=True,
    )
    method.input_quant = QuantizationArgs(
        num_bits=8, type="float", strategy="token", dynamic=True, symmetric=True,
    )
    method.block_quant = True
    method.weight_block_size = [128, 128]
    method.static_input_scales = False
    monkeypatch.setattr(fp8, "get_tensor_model_parallel_world_size", lambda: 1)
    method.create_weights(experts, 4, 256, 256, torch.bfloat16,
                          weight_loader=experts.weight_loader)
    experts.quant_method = method
    fused_name = f"layers.0.mlp.experts.routed_experts.{projection}_weight_scale"
    parameter = dict(model.named_parameters())[fused_name]
    assert parameter.quant_method == "block"
    expected = torch.arange(10, 10 + parameter.numel(), dtype=torch.float32).reshape(
        parameter.shape,
    )
    exported = expected.transpose(1, 2).contiguous()
    weights = [
        (f"layers.0.mlp.experts.{expert_id}.{projection}_weight_scale", exported[expert_id])
        for expert_id in range(4)
    ] if streamed else [(f"layers.0.mlp.experts.{projection}_weight_scale", exported)]

    original_loaded = model._load_weights_other(4, 0, 8, 0, iter(weights), [])
    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    parameter.data.fill_(-1)
    assert patch_gpt_oss_channel_scales.apply_to_module(module)
    loaded = model._load_weights_other(4, 0, 8, 0, iter(weights), [])

    assert loaded == original_loaded == {fused_name}
    torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    torch.testing.assert_close(exported, expected.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("tp_size,tp_rank", [
    (tp_size, tp_rank) for tp_size in (1, 2, 4, 8) for tp_rank in range(tp_size)
])
@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.parametrize("projection", ["w13", "w2"])
@pytest.mark.parametrize("base_layer", [False, True])
def test_streamed_channel_scales_load_final_values_with_real_core(
    monkeypatch, tp_size, tp_rank, use_ep, projection, base_layer,
):
    module, model, ownership = _real_streamed_loader(
        monkeypatch, tp_size, tp_rank, use_ep, base_layer,
    )
    patch_gpt_oss_channel_scales.apply_to_module(module)
    prefix = "base_layer." if base_layer else ""
    fused_name = f"layers.0.mlp.experts.{prefix}routed_experts.{projection}_weight_scale"
    parameter = dict(model.named_parameters())[fused_name]
    channels = 32 if projection == "w13" else 6
    weight = torch.arange(10, 10 + channels, dtype=torch.float32).reshape(1, channels)
    for expert_id in range(4):
        parameter.fill_(1)
        name = f"layers.0.mlp.experts.{expert_id}.{projection}_weight_scale"
        loaded = model._load_weights_other(4, 0, 8, 0, iter([(name, weight)]), [])
        expected = torch.ones_like(parameter)
        if expert_id in ownership:
            scale = weight
            if projection == "w13" and not use_ep:
                width = parameter.shape[1]
                scale = weight[:, tp_rank * width:(tp_rank + 1) * width]
            expected[ownership[expert_id]].copy_(scale.t())
            assert loaded == {fused_name}
        else:
            assert loaded == set()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            weight, torch.arange(10, 10 + channels, dtype=torch.float32).reshape(1, channels),
            rtol=0, atol=0,
        )


@pytest.mark.parametrize("shape", [(6,), (6, 1), (2, 3), (1, 5), (1, 1, 6)])
def test_streamed_down_scale_rejects_invalid_or_broadcasting_layout(monkeypatch, shape):
    module, model, _ = _real_streamed_loader(monkeypatch, 2, 1, False, False)
    patch_gpt_oss_channel_scales.apply_to_module(module)
    with pytest.raises(ValueError, match="scales|scale shape mismatch"):
        model._load_weights_other(4, 0, 8, 0, [
            ("layers.0.mlp.experts.0.w2_weight_scale", torch.ones(shape)),
        ], [])
    assert all(torch.all(parameter == 1) for parameter in model.parameters())


def test_streamed_down_scale_skips_missing_pipeline_layer(monkeypatch):
    module, model, _ = _real_streamed_loader(monkeypatch, 2, 1, False, False)
    monkeypatch.setattr(module, "is_pp_missing_parameter", lambda name, model: True)
    patch_gpt_oss_channel_scales.apply_to_module(module)
    loaded = model._load_weights_other(4, 0, 8, 0, [
        ("layers.0.mlp.experts.0.w2_weight_scale", torch.ones(1, 6)),
    ], [])
    assert loaded == set()
    assert all(torch.all(parameter == 1) for parameter in model.parameters())


def test_channel_scales_reject_shape_broadcasting():
    module, model, _ = _loader_module()
    patch_gpt_oss_channel_scales.apply_to_module(module)
    with pytest.raises(ValueError, match="shape mismatch"):
        model._load_weights_other(4, 0, 8, 0, [
            ("layers.0.mlp.experts.w13_weight_scale", torch.ones(1, 1, 32))
        ], [])


@pytest.mark.parametrize("projection", ["w13", "w2"])
@pytest.mark.parametrize("shape", [(4, 6), (4, 6, 1), (4, 2, 3), (4, 1, 1, 6)])
def test_channel_metadata_still_rejects_invalid_stacked_layouts(projection, shape):
    module, model, _ = _loader_module()
    patch_gpt_oss_channel_scales.apply_to_module(module)
    with pytest.raises(ValueError, match="Expected GPT-OSS channel scales"):
        model._load_weights_other(4, 0, 8, 0, [
            (f"layers.0.mlp.experts.{projection}_weight_scale", torch.ones(shape)),
        ], [])


def test_channel_scales_skip_missing_pipeline_layers():
    name = "layers.1.mlp.experts.routed_experts.w13_weight_scale"
    module, model, _ = _loader_module(missing=(name,))
    patch_gpt_oss_channel_scales.apply_to_module(module)
    loaded = model._load_weights_other(
        4, 0, 8, 0, [(name, torch.ones(4, 1, 32))], []
    )
    assert loaded == set()


def test_channel_scale_adapter_checks_upstream_signature():
    module, model, _ = _loader_module()
    module.GptOssModel._load_weights_other = lambda self, weights: set()
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_gpt_oss_channel_scales.apply_to_module(module)


def test_nn_router_supports_fullgraph_compilation(monkeypatch):
    module = ModuleType(patch_gpt_oss_mlp_block.TARGET_MODULE)

    def rocm_unquantized_gemm(layer, x, weight, bias=None):
        raise AssertionError("NN weights must not use the upstream GEMM")

    module.rocm_unquantized_gemm = rocm_unquantized_gemm
    module.torch = torch
    monkeypatch.setattr(patch_gpt_oss_mlp_block, "_use_nn_layout", lambda: True)
    patch_gpt_oss_mlp_block.apply_to_module(module)
    compiled = torch.compile(
        module.rocm_unquantized_gemm, backend="eager", fullgraph=True, dynamic=True
    )
    weight = torch.randn(3, 4)
    bias = torch.randn(4)
    for batch_size in (2, 5):
        inputs = torch.randn(batch_size, 3)
        torch.testing.assert_close(
            compiled(None, inputs, weight, bias), inputs @ weight + bias
        )
