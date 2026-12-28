# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 CT draft weights through the Core 0.36 DSpark loader."""
from types import SimpleNamespace as NS

import pytest
import torch
from replay_dsv41_int8_linear import ct_description
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_int8 as int8,
)

from hcu_vllm_das import ct_w4a8_activation
from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM
from hcu_vllm_das.quantization import ct_w4a8

CONTEXT = "model.context_wkv_proj"
SOURCES = [f"model.layers.{i}.attn.wkv" for i in range(40, 43)]
K, HEAD = 16, 4


@pytest.fixture
def make_config(monkeypatch):
    # Only device admission, TP membership and GEMM selection are simulated.
    # CT parsing, parameter allocation and both shard loaders run on CPU.
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ct_w4a8, "_is_hcu", lambda: True)
    monkeypatch.setattr(ct_w4a8_activation, "check_health", lambda: None)
    monkeypatch.setattr(ct_w4a8.CompressedTensorsConfig, "_check_scheme_supported",
                        lambda *args, **kwargs: True)
    monkeypatch.setattr(int8, "init_int8_linear_kernel", lambda **kwargs: object())
    cfg = NS(model_config=NS(hf_text_config=NS(num_hidden_layers=40)))
    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config", lambda: cfg)

    def make(targets, ignore=()):
        raw = ct_description()
        raw["config_groups"]["linear"]["targets"] = list(targets)
        raw["ignore"] = list(ignore)
        return ct_w4a8.HcuDSV41CTW4A8Config.from_config(raw)

    return make


def merged(config, prefix=CONTEXT, widths=(HEAD, HEAD, HEAD)):
    return linear.MergedColumnParallelLinear(
        K, list(widths), bias=False, disable_tp=True, params_dtype=torch.bfloat16,
        prefix=prefix, quant_config=config, return_bias=False,
    )


def test_core_duplicates_three_wkv_weights_and_scales_in_stage_order(make_config):
    fused = [name.removesuffix("wkv") + "fused_wqa_wkv" for name in SOURCES]
    config = make_config(SOURCES + fused)
    draft = HcuDSparkDeepseekV41ForCausalLM.__new__(HcuDSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.quant_config = config
    draft.config = NS(dspark_n_routed_experts=2, n_routed_experts=6)
    draft.use_mega_moe = draft.pad_shared_expert = False
    draft.model = torch.nn.Module()
    draft.model.layers = torch.nn.ModuleList()
    for prefix in fused:
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.fused_wqa_wkv = merged(config, prefix, (2, HEAD))
        draft.model.layers.append(block)
    projection = draft.model.context_wkv_proj = merged(config)
    assert isinstance(projection.scheme, int8.CompressedTensorsW8A8Int8)
    weights = (torch.arange(3 * HEAD * K) - 96).to(torch.int8).reshape(3, HEAD, K)
    scales = torch.arange(1, 3 * HEAD + 1, dtype=torch.float32).reshape(3, HEAD, 1) / 32
    checkpoint = []
    for i in (2, 0, 1):
        checkpoint.append((f"mtp.{i}.attn.wkv.weight_scale", scales[i]))
        checkpoint.append((f"mtp.{i}.attn.wkv.weight", weights[i]))
    loaded = draft.load_weights(iter(checkpoint))
    assert {CONTEXT + ".weight", CONTEXT + ".weight_scale"} <= loaded
    assert torch.equal(projection.weight, weights.flatten(0, 1))
    assert torch.equal(projection.weight_scale, scales.flatten(0, 1))
    for i, block in enumerate(draft.model.layers):
        qkv = block.attn.fused_wqa_wkv
        assert torch.equal(qkv.weight[2:], weights[i])
        assert torch.equal(qkv.weight_scale[2:], scales[i])
    assert CONTEXT not in config.target_scheme_map


def test_explicit_context_rule_takes_priority(make_config):
    config = make_config([CONTEXT, SOURCES[0]])
    assert merged(config).weight.dtype == torch.int8


@pytest.mark.parametrize("targets,ignore", [
    (SOURCES, [CONTEXT]),
    (["model.main_proj"], []),
    (SOURCES, SOURCES),
])
def test_ignored_or_unquantized_context_stays_bf16(make_config, targets, ignore):
    layer = merged(make_config(targets, ignore))
    assert isinstance(layer.quant_method, linear.UnquantizedLinearMethod)
    assert layer.weight.dtype == torch.bfloat16
    assert not hasattr(layer, "weight_scale")


@pytest.mark.parametrize("missing", range(3))
def test_mixed_wkv_shards_fail_before_loading(make_config, missing):
    config = make_config(SOURCES, [SOURCES[missing]])
    with pytest.raises(ValueError, match="same CT scheme"):
        merged(config)


def test_distinct_ct_scale_granularities_cannot_share_projection(make_config):
    config = make_config(SOURCES[:2])
    tensor = ct_description(strategy="tensor")
    tensor["config_groups"]["linear"]["targets"] = [SOURCES[2]]
    other = ct_w4a8.HcuDSV41CTW4A8Config.from_config(tensor)
    config.target_scheme_map.update(other.target_scheme_map)
    with pytest.raises(ValueError, match="same CT scheme"):
        merged(config)
