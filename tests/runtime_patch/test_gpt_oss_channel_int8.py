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

        def named_parameters(self):
            return self.params.items()

        def _load_weights_other(
            self, ep_rank_end, ep_rank_start, heads_per_rank, head_start,
            weights, stacked_params_mapping,
        ):
            names = set()
            for name, weight in weights:
                assert not name.endswith("_weight_scale")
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


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("use_ep", [False, True])
@pytest.mark.parametrize("projection", ["w13", "w2"])
@pytest.mark.parametrize("routed", [False, True])
def test_single_expert_scales_remain_owned_by_the_original_loader(
    tp_rank, use_ep, projection, routed,
):
    module, model, captured = _loader_module(tp_size=2, tp_rank=tp_rank, use_ep=use_ep)
    routed_prefix = "routed_experts." if routed else ""
    name = f"layers.0.mlp.experts.{routed_prefix}7.{projection}_weight_scale"
    weight = torch.arange(8, dtype=torch.float32).reshape(1, 8)

    def load_streamed(
        self, ep_rank_end, ep_rank_start, heads_per_rank, head_start,
        weights, stacked_params_mapping,
    ):
        assert (ep_rank_end, ep_rank_start, heads_per_rank, head_start) == (8, 4, 8, 0)
        for streamed_name, streamed_weight in weights:
            captured.append((streamed_name, streamed_weight))
        return {"original-loader-result"}

    module.GptOssModel._load_weights_other = load_streamed
    patch_gpt_oss_channel_scales.apply_to_module(module)
    loaded = model._load_weights_other(8, 4, 8, 0, iter([(name, weight)]), [])
    expected_name = f"layers.0.mlp.experts.routed_experts.7.{projection}_weight_scale"
    assert loaded == {"original-loader-result"}
    assert len(captured) == 1
    assert captured[0][0] == expected_name
    assert captured[0][1] is weight


def test_channel_scales_reject_shape_broadcasting():
    module, model, _ = _loader_module()
    patch_gpt_oss_channel_scales.apply_to_module(module)
    with pytest.raises(ValueError, match="shape mismatch"):
        model._load_weights_other(4, 0, 8, 0, [
            ("layers.0.mlp.experts.w13_weight_scale", torch.ones(1, 1, 32))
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
