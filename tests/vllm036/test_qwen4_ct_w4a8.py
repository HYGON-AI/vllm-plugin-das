# SPDX-License-Identifier: Apache-2.0
"""Check the Qwen4 CT selector without initializing any accelerator."""

from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.qwen4.w4a8_policy import packed_channel


def scheme():
    return dict(
        weights=NS(num_bits=4, type="int", strategy="channel", symmetric=True,
                   dynamic=False, group_size=-1),
        input_activations=NS(num_bits=8, type="int", strategy="token", symmetric=True,
                             dynamic=True, group_size=None),
        format="pack-quantized",
    )


def test_channel_int4_token_int8():
    entry = scheme()
    assert packed_channel(entry, None)
    entry["format"] = None
    assert packed_channel(entry, "pack-quantized")
    assert not packed_channel(entry, "int-quantized")
    assert not packed_channel(None, "pack-quantized")


@pytest.mark.parametrize(("key", "name", "value"), [
    ("weights", "num_bits", 8),
    ("weights", "type", "float"),
    ("weights", "strategy", "group"),
    ("weights", "group_size", 128),
    ("weights", "symmetric", False),
    ("weights", "actorder", "group"),
    ("input_activations", "dynamic", False),
    ("input_activations", "symmetric", False),
    ("input_activations", "type", "float"),
    ("input_activations", "group_size", 64),
])
def test_unrelated_schemes_are_not_claimed(key, name, value):
    entry = scheme()
    setattr(entry[key], name, value)
    assert not packed_channel(entry, "pack-quantized")


def test_draft_resolution_is_local_and_idempotent(monkeypatch):
    from vllm.models.qwen4_exp.amd import mtp

    from hcu_vllm_das.qwen4 import w4a8_moe, w4a8_policy

    source = NS(target_scheme_map={"projection": scheme()}, quant_format="pack-quantized")
    draft = NS(quant_config=source, kernel_config=NS(moe_backend="aiter"))
    calls = []

    def resolve(config, index):
        calls.append((config, index))
        return draft

    monkeypatch.setattr(mtp, "_make_draft_vllm_config", resolve, raising=False)

    def select(config, source, *, mtp_start_layer_idx):
        return config, source, mtp_start_layer_idx

    monkeypatch.setattr(w4a8_moe, "packed_config", select)
    w4a8_policy.install_draft_config()
    w4a8_policy.install_draft_config()
    assert mtp._make_draft_vllm_config("target", 40) == (draft, source, 40)
    draft.kernel_config.moe_backend = "auto"
    assert mtp._make_draft_vllm_config("target", 40) is draft
    draft.kernel_config.moe_backend = "aiter"
    draft.quant_config = None
    assert mtp._make_draft_vllm_config("target", 40) is draft
    assert calls == [("target", 40)] * 3


@pytest.mark.parametrize("prefix", ["model.layers.0.mlp.experts", "mtp.layers.40.mlp.experts"])
def test_real_ct_expert_dispatch_is_local(monkeypatch, prefix):
    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe as packed

    monkeypatch.setattr(packed.current_platform, "device_name", "hcu")
    targets = {r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$": scheme()}
    source = packed.CompressedTensorsConfig(
        target_scheme_map=targets, ignore=[], quant_format="pack-quantized",
    )
    config = NS(kernel_config=NS(moe_backend="aiter"), quant_config=source,
                model_config=NS(quantization="compressed-tensors"),
                parallel_config=NS(pipeline_parallel_size=1))
    selected = fp8_moe.local_config(config)
    assert isinstance(selected.quant_config, packed.Qwen4PackedConfig)
    assert config.quant_config is source
    assert selected.quant_config.target_scheme_map is not targets
    layer = expert_layer()
    method = selected.quant_config.get_quant_method(layer, prefix)
    assert isinstance(method, packed.Qwen4PackedMethod)
    selected.quant_config.ignore.append(f"{prefix}.255.down_proj")
    with pytest.raises(ValueError, match="identical"):
        selected.quant_config.get_quant_method(layer, prefix)
    assert source.ignore == []
    config.kernel_config.moe_backend = "auto"
    assert fp8_moe.local_config(config) is config


def expert_layer():
    import torch
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.moe_config = NS(
        moe_backend="aiter", in_dtype=torch.bfloat16, activation=MoEActivation.SILU,
        num_experts=256, num_logical_experts=256, hidden_dim=2048, intermediate_size_per_partition=512,
        experts_per_token=8, has_bias=False, is_lora_enabled=False,
        moe_parallel_config=NS(tp_size=1, dp_size=1, pcp_size=1, sp_size=1,
                               use_ep=False, enable_eplb=False),
    )
    return layer


@pytest.mark.parametrize("extra", [None, "mtp.layers.0.fc", "model.layers.0.unused"])
def test_mixed_ct_keeps_fp8_experts(monkeypatch, extra):
    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe as packed

    monkeypatch.setattr(packed.current_platform, "device_name", "hcu")
    monkeypatch.setattr(fp8_moe, "_is_hcu_gfx938", lambda: True)
    monkeypatch.setattr(packed.CompressedTensorsConfig, "get_quant_method",
                        lambda *args: "core")
    fp8 = scheme()
    fp8["format"] = "float-quantized"
    for q in (fp8["weights"], fp8["input_activations"]):
        q.type, q.num_bits, q.block_structure = "float", 8, None
    prefix = "model.layers.0.mlp.experts"
    targets = {r"re:model\.layers\.0\.mlp\.experts\..*": fp8}
    if extra:
        targets[extra] = scheme()
    source = packed.CompressedTensorsConfig(
        target_scheme_map=targets, ignore=[extra] if extra and "unused" in extra else [],
        quant_format="float-quantized",
    )
    config = NS(kernel_config=NS(moe_backend="aiter"), quant_config=source,
                model_config=NS(quantization="compressed-tensors"),
                parallel_config=NS(pipeline_parallel_size=1))
    quant = fp8_moe.local_config(config).quant_config
    method = quant.get_quant_method(expert_layer(), prefix)
    assert isinstance(method, fp8_moe.Qwen4ChannelMethod)
    if extra:
        monkeypatch.setattr(fp8_moe, "_is_hcu_gfx938", lambda: False)
        other = fp8_moe.local_config(config).quant_config
        assert other.get_quant_method(expert_layer(), prefix) == "core"


@pytest.mark.parametrize("target,ignore", [
    ("mtp.layers.0.fc", "mtp.layers.0.other"),
    (r"re:^mtp\.layers\.0\.fc$", r"re:^mtp\.layers\.0\.other$"),
    (r"re:^mtp\.layers\.[02]\.fc$", r"re:^mtp\.layers\.(0|2)\.other$"),
])
def test_draft_ct_matches_checkpoint_names(monkeypatch, target, ignore):
    from vllm.models.qwen4_exp.amd import mtp

    from hcu_vllm_das.qwen4 import w4a8_moe as packed, w4a8_policy

    monkeypatch.setattr(packed.current_platform, "device_name", "hcu")
    targets = {
        target: scheme(),
        r"re:^mtp\.layers\.\d+\.other$": scheme(),
        r"re:^mtp\.layers\.1\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$": scheme(),
        "model.layers.40.fc": scheme(),
        "mtp.layers.40.trap": scheme(),
    }
    source = packed.CompressedTensorsConfig(
        target_scheme_map=targets, ignore=[ignore, "model.layers.0.fc"],
        quant_format="pack-quantized",
    )
    draft = NS(kernel_config=NS(moe_backend="aiter"), quant_config=source,
               parallel_config=NS(pipeline_parallel_size=1))
    monkeypatch.setattr(mtp, "_make_draft_vllm_config", lambda *_: draft)
    w4a8_policy.install_draft_config()
    layer = expert_layer()
    for start in (40, 48):
        quant = mtp._make_draft_vllm_config(None, start).quant_config
        assert quant.get_scheme_dict(layer, f"mtp.layers.{start}.fc") == scheme()
        assert quant.get_scheme_dict(layer, f"mtp.layers.{start + 1}.fc") is None
        assert quant.get_scheme_dict(layer, f"mtp.layers.{start}.other") is None
        assert quant.get_scheme_dict(layer, f"mtp.layers.{start + 1}.other") == scheme()
        assert quant.get_scheme_dict(layer, f"mtp.layers.{start}.trap") is None
        assert quant.get_scheme_dict(layer, "model.layers.40.fc") == scheme()
        method = quant.get_quant_method(layer, f"mtp.layers.{start + 1}.mlp.experts")
        assert isinstance(method, packed.Qwen4PackedMethod)
    assert source.ignore == [ignore, "model.layers.0.fc"]
    assert source.get_scheme_dict(layer, "mtp.layers.0.fc") == scheme()
    assert source.get_scheme_dict(layer, "mtp.layers.40.fc") is None


@pytest.mark.parametrize("operation", ["checkpoint_reload", "kernel_reload", "weight_transfer"])
def test_weight_update_preflight_rejects_before_mutation(operation):
    from hcu_adapter.bridges.vllm_model_load import validate_model_weight_update

    from hcu_vllm_das.qwen4.w4a8_moe import Qwen4PackedMethod

    layer = expert_layer()
    layer.quant_method = Qwen4PackedMethod(layer.moe_config)
    before = vars(layer.quant_method).copy()
    with pytest.raises(NotImplementedError, match="restart"):
        validate_model_weight_update(layer, operation=operation)
    assert vars(layer.quant_method) == before


@pytest.mark.parametrize("missing", ["w1", "w3", "w2"])
def test_require_every_packed_expert_shard(monkeypatch, missing):
    import torch
    import vllm.config as config

    from hcu_vllm_das.models.hy_v4_flash import w4a8
    from hcu_vllm_das.qwen4.w4a8_moe import HYV4FlashAiterW4A8Method, Qwen4PackedMethod

    ctx = NS(compilation_config=NS(cudagraph_mode=config.CUDAGraphMode.NONE))
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: ctx)
    monkeypatch.setattr(w4a8, "get_current_vllm_config", lambda: ctx)
    layer = expert_layer()
    moe = layer.moe_config
    moe.ep_size = moe.dp_size = moe.pcp_size = moe.tp_size = 1
    moe.swiglu_alpha = moe.swiglu_beta = None
    moe.tp_shard_with_padding = False
    moe.tp_rank = 0
    moe.is_act_and_mul = True
    moe.is_sequence_parallel = False
    layer.apply_router_weight_on_input = False
    layer.quant_config = layer.shared_expert_online_loader = None
    layer.expert_map_manager = NS(num_fused_shared_experts=0, map_global_to_local=lambda i: i)
    layer.quant_method = method = Qwen4PackedMethod(moe)
    method.create_weights(layer, 256, 16, 8, torch.bfloat16, weight_loader=layer.weight_loader)
    prepared = []
    monkeypatch.setattr(HYV4FlashAiterW4A8Method, "process_weights_after_loading",
                        lambda self, layer: prepared.append(layer))

    def load(shard, i, success=True):
        name = "w2_weight_packed" if shard == "w2" else "w13_weight_packed"
        param = getattr(layer, name)
        weight = torch.zeros((16, 1) if shard == "w2" else (8, 2), dtype=torch.int32)
        return param.weight_loader(param, weight, name, shard, i, return_success=success)

    for i in range(256):
        for shard in ("w1", "w3", "w2"):
            if (i, shard) != (255, missing):
                assert load(shard, i)
    assert load(missing, 254)
    # Core returns False for a nonlocal expert. Never count that as a copy.
    layer.expert_map_manager.map_global_to_local = lambda i: -1
    assert load(missing, 255) is False
    layer.expert_map_manager.map_global_to_local = lambda i: i
    param = layer.w13_weight_packed
    with pytest.raises(ValueError, match="Invalid Qwen4 packed"):
        param.weight_loader(param, torch.zeros(1, 2, dtype=torch.int32),
                            "w13_weight_packed", "w3", 255)
    with pytest.raises(RuntimeError, match=f"255.*{missing}"):
        method.process_weights_after_loading(layer)
    assert not prepared
    assert load(missing, 255, False) is None
    method.process_weights_after_loading(layer)
    assert prepared == [layer]
