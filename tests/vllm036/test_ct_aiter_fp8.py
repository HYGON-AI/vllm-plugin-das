# SPDX-License-Identifier: Apache-2.0
"""Check the ordinary CT selector through the Core class on CPU."""
import inspect
import re
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from hcu_adapter.infra import registry
from hcu_vllm_das import glm53_fp8_moe as glm
from hcu_vllm_das.quantization import ct_aiter_fp8 as fp8, deepseek_v3_fp8_policy as policy
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig as CT,
)

PREFIX = "model.layers.2.mlp.experts"


@pytest.mark.parametrize("provider", ["fp8", "w4a8"])
def test_ct_text_exclusions_follow_tower_and_keep_mtp(provider, monkeypatch):
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from hcu_vllm_das.quantization.channel_w4a8 import ChannelW4A8Config
    from hcu_vllm_das.quantization.glm5next_pd import Glm5NextPDConfig
    from vllm.model_executor.models.utils import WeightsMapper

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    config = Glm5NextPDConfig if provider == "fp8" else ChannelW4A8Config
    mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "language_model.model.",
                            "model.visual.": "visual."},
        orig_to_new_regex={re.compile(r"^model\.layers\.(\d+)\.self_attn\."):
                           r"language_model.model.layers.\1.self_attn."},
    )
    ignore = [
        r"re:^model\.layers\.[012]\..*",
        r"re:^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|kv_b_proj)$",
        r"re:^model\.layers\.\d+\.self_attn\.indexer\..*$",
        "model.layers.45.mlp.gate", "model.visual.proj",
    ]
    cfg = config({"Linear": {"format": provider}}, ignore, provider)
    cfg.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    cfg.apply_vllm_mapper(mapper)
    initial = cfg.ignore.copy()
    cfg.apply_vllm_mapper(mapper)
    assert initial == cfg.ignore and "model.layers." not in mapper.orig_to_new_prefix
    assert cfg.target_scheme_map == {"Linear": {"format": provider}}
    layer = torch.nn.Linear(1, 1)
    for name in ("0.mlp.down_proj", "2.mlp.gate_up_proj", "3.self_attn.kv_b_proj",
                 "4.self_attn.qkv_proj", "7.self_attn.indexer.wk", "45.mlp.gate"):
        for prefix in ("model.layers.", "language_model.model.layers."):
            assert cfg.get_scheme_dict(layer, prefix + name) is None
    assert cfg.get_scheme_dict(layer, "visual.proj") is None
    for name in ("3.self_attn.q_b_proj", "3.self_attn.o_proj", "4.mlp.down_proj"):
        assert cfg.get_scheme_dict(layer, "language_model.model.layers." + name)["format"] == provider
    name = "language_model.model.layers.0.mlp.down_proj"
    cfg.target_scheme_map[name] = {"format": "int-quantized"}
    assert cfg.get_scheme_dict(layer, name)["format"] == "int-quantized"
    assert cfg.get_scheme_dict(layer, name.replace(".0.", ".1.")) is None
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    cfg.apply_vllm_mapper(mapper)
    assert cfg.get_scheme_dict(layer, name.replace(".0.", ".1."))["format"] == provider

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    cfg.apply_vllm_mapper(mapper)
    column = object.__new__(ColumnParallelLinear)
    torch.nn.Module.__init__(column)
    base = "language_model.model.layers.3.self_attn."
    for target in ("ColumnParallelLinear", "re:^ColumnParallelLinear$"):
        cfg.target_scheme_map = {target: {"format": provider}}
        assert cfg.get_scheme_dict(column, base + "kv_b_proj") is None
        assert cfg.get_scheme_dict(column, base + "qkv_proj") is None
        assert cfg.get_scheme_dict(column, base + "o_proj")["format"] == provider
        # An explicit runtime path or a complete set of physical shard
        # targets takes precedence over the relative ignore, as in Core.
        cfg.target_scheme_map["re:^" + re.escape(base + "kv_b_proj") + "$"] = {"format": "runtime"}
        assert cfg.get_scheme_dict(column, base + "kv_b_proj")["format"] == "runtime"
        for part in ("q_proj", "k_proj"):
            cfg.target_scheme_map[base + part] = {"format": "shard"}
        assert cfg.get_scheme_dict(column, base + "qkv_proj") is None
        cfg.target_scheme_map[base + "v_proj"] = {"format": "shard"}
        assert cfg.get_scheme_dict(column, base + "qkv_proj")["format"] == "shard"

    # Packed mappings can use multi-component suffixes. CT matches these
    # as suffixes, even though ignore lookups use the final path component.
    cfg.packed_modules_mapping = {
        "self_attn.qkv_proj": ["self_attn." + s for s in ("q_proj", "k_proj", "v_proj")]
    }
    base = "language_model.model.layers.0.self_attn."
    cfg.target_scheme_map = {"re:^ColumnParallelLinear$": {"format": provider}}
    for part in ("q_proj", "k_proj"):
        cfg.target_scheme_map[base + part] = {"format": "shard"}
    assert cfg.get_scheme_dict(column, base + "qkv_proj") is None
    cfg.target_scheme_map[base + "v_proj"] = {"format": "shard"}
    assert cfg.get_scheme_dict(column, base + "qkv_proj")["format"] == "shard"


@pytest.mark.parametrize("switch,prefixes", [
    ("0", {"model.language_model.": "language_model.model."}),
    ("1", {}), ("1", {"model.language_model.": "language_model.model."}),
    ("1", {"model.language_model.": "language_model.model.",
                      "model.layers.": "decoder.layers."}),
])
def test_ct_exclusions_native_mapping_wins(switch, prefixes, monkeypatch):
    from hcu_vllm_das.quantization.glm5next_pd import Glm5NextPDConfig
    from vllm.model_executor.models.utils import WeightsMapper

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", switch)
    mapper = WeightsMapper(orig_to_new_prefix=prefixes)
    ignore = [r"re:^model\.layers\.\d+\.mlp\.gate$", "model.layers.1.self_attn.wk"]
    cfg = Glm5NextPDConfig({"Linear": {"format": "fp8"}}, ignore, "fp8")
    baseline = CT({"Linear": {"format": "fp8"}}, ignore, "fp8")
    cfg.apply_vllm_mapper(mapper)
    baseline.apply_vllm_mapper(mapper)
    assert cfg.ignore == baseline.ignore
    name = "language_model.model.layers.1.self_attn.wk"
    layer = torch.nn.Linear(1, 1)
    assert cfg.get_scheme_dict(layer, name) == baseline.get_scheme_dict(layer, name)


@pytest.fixture
def native_case(monkeypatch):
    import vllm.platforms as platforms

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    original = inspect.unwrap(CT.get_quant_method)
    monkeypatch.setattr(CT, "get_quant_method", original)
    monkeypatch.setattr(policy, "_ct_binding", None)

    def bind(owner, name, impl, *, namespace, expected):
        assert owner is CT and name == "get_quant_method" and expected is original
        monkeypatch.setattr(owner, name, impl)

    monkeypatch.setattr(registry, "replace", bind)
    policy._bind_channel_fp8()
    selected = CT.get_quant_method
    policy._bind_channel_fp8()
    assert CT.get_quant_method is selected and selected is not original
    monkeypatch.setattr(fp8, "require_update_preflight", lambda: None)
    monkeypatch.setattr(fp8.AiterFp8ChannelExperts, "_supports_current_device", staticmethod(lambda: False))
    monkeypatch.setattr(fp8, "adapter_module", lambda name: NS(op_disabled=lambda op: False))
    monkeypatch.setattr(platforms, "current_platform",
                        NS(device_name="hcu", use_sync_weight_loader=lambda: False))
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    device = NS(gcnArchName="gfx938:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: device if rank == 1 else None)
    config = NS(load_config=NS(load_format="auto"), parallel_config=NS(pipeline_parallel_size=1),
                offload_config=None, compilation_config=NS(cudagraph_capture_sizes=[1, 16, 32]))
    monkeypatch.setattr(fp8, "get_current_vllm_config_or_none", lambda: config)
    checkpoint = dict(quant_method="compressed-tensors", format="float-quantized", config_groups={
        "group": dict(targets=["Linear"], weights=dict(num_bits=8, type="float", strategy="channel",
                                                      symmetric=True, dynamic=False),
                      input_activations=dict(num_bits=8, type="float", strategy="token",
                                             symmetric=True, dynamic=True))})
    quant = CT.from_config(checkpoint)
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = (
        "gate_proj", "up_proj", "down_proj")
    layer.apply_router_weight_on_input = False
    p = NS(tp_rank=1, tp_size=4, ep_size=1, dp_size=1, pcp_size=1, sp_size=1,
           use_ep=False, enable_eplb=False)
    layer.moe_config = NS(
        moe_parallel_config=p, moe_backend="aiter", in_dtype=torch.bfloat16,
        activation=fp8.MoEActivation.SILU, is_act_and_mul=True, has_bias=False, is_lora_enabled=False,
        num_logical_experts=4, num_experts=4, num_local_experts=4, experts_per_token=2,
        hidden_dim=2048, hidden_dim_unpadded=2048, intermediate_size_per_partition=512,
        intermediate_size_per_partition_unpadded=512, max_num_tokens=32,
        require_partial_expert_execution=False, is_fused_shared_expert_requested=False)
    return NS(checkpoint=checkpoint, quant=quant, layer=layer, moe=layer.moe_config,
              parallel=p, config=config, device=device)


@pytest.fixture
def case(native_case, monkeypatch):
    monkeypatch.setattr(fp8.CompressedTensorsMoEMethod, "get_moe_method",
                        staticmethod(lambda *args, **kw: "Core"))
    return native_case


def test_explicit_ct_uses_local_width_and_actual_plan(case, monkeypatch):
    method = case.quant.get_quant_method(case.layer, PREFIX)
    assert type(method) is fp8.CTChannelFp8Method
    calls = []

    def lookup(*args, **kwargs):
        calls.append(args)
        return True, NS(quant_type="fp8_w8a8", solution_type="moe_c", dtype=torch.bfloat16,
                        config=dict(MODE=1, BLOCK_SIZE_M=16), need_shuffle=True, need_shuffle_scale=False)

    monkeypatch.setattr(fp8.aiter_fp8, "_vendor", lambda: NS(
        get_aiter_moe_config=lookup, MoeQuantType=NS(FP8_W8A8="fp8_w8a8")))
    plan = fp8._plan(method.problem, 16)
    assert fp8._plan(method.problem, 16) is plan
    assert calls == [(16, 4, 1024, 2048, 2048, 2, 0, torch.bfloat16, "fp8_w8a8")]
    with pytest.raises(NotImplementedError, match="restart"):
        method.validate_weight_update(case.layer, operation="kernel_reload")


@pytest.mark.parametrize("hy4", [False, True], ids=["ct", "hy4"])
@pytest.mark.parametrize("limit", [None, 6.5, 10.0])
def test_pp_uses_shared_channel_method_and_preserves_clamp(case, hy4, limit):
    from hcu_vllm_das.quantization.hy4_channel_fp8 import HcuHY4ChannelFP8Config

    quant = HcuHY4ChannelFP8Config.from_config(case.checkpoint) if hy4 else case.quant
    case.config.parallel_config.pipeline_parallel_size = 2
    case.layer.swiglu_limit = case.moe.swiglu_limit = limit
    method = quant.get_quant_method(case.layer, PREFIX)
    assert type(method) is fp8.CTChannelFp8Method
    assert method.problem.gemm1_limit == limit


@pytest.mark.parametrize("mixed", [False, True])
def test_subclass_can_own_layers_and_delegate_ordinary_experts(case, monkeypatch, mixed):
    owned = object()

    class Custom(CT):
        def get_quant_method(self, layer, prefix):
            if prefix == "owned":
                return owned
            return super().get_quant_method(layer, prefix)

    if mixed:
        case.checkpoint["format"] = "mixed-precision"
        case.checkpoint["config_groups"]["group"]["format"] = "float-quantized"
    quant = Custom.from_config(case.checkpoint)
    assert quant.get_quant_method(case.layer, "owned") is owned
    assert type(quant.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert quant.get_quant_method(case.layer, PREFIX) == "Core"


@pytest.mark.parametrize("layer_limit,moe_limit", [
    (None, 7.0), (7.0, 8.0), (0.0, 0.0), (-1.0, -1.0),
    (float("inf"), float("inf")), (float("nan"), float("nan")), (True, True),
])
def test_invalid_or_inconsistent_clamp_preserves_core(case, layer_limit, moe_limit):
    case.layer.swiglu_limit = layer_limit
    case.moe.swiglu_limit = moe_limit
    assert case.quant.get_quant_method(case.layer, PREFIX) == "Core"


@pytest.mark.parametrize("change", [
    "auto", "deep_gemm", "triton", "master", "disabled", "native", "gfx936", "gfx928",
    "ep", "dp", "pcp", "offload", "ipc", "clamp", "tensor", "block", "int8", "ignore", "specialized",
])
def test_ineligible_preserves_original_ct(case, monkeypatch, change):
    if change in ("auto", "deep_gemm", "triton"):
        case.moe.moe_backend = change
    elif change == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif change == "disabled":
        monkeypatch.setattr(fp8, "adapter_module", lambda name: NS(op_disabled=lambda op: True))
    elif change == "native":
        monkeypatch.setattr(fp8.AiterFp8ChannelExperts, "_supports_current_device", staticmethod(lambda: True))
    elif change.startswith("gfx"):
        case.device.gcnArchName = change
    elif change in ("ep", "dp", "pcp"):
        setattr(case.parallel, change + "_size", 2)
    elif change == "offload":
        case.config.offload_config = NS(uva=NS(cpu_offload_gb=1))
    elif change == "ipc":
        case.config.load_config.load_format = "ipc_cache"
    elif change == "clamp":
        case.layer.swiglu_limit = 7
    elif change in ("tensor", "block"):
        case.quant.target_scheme_map["Linear"]["weights"].strategy = change
    elif change == "int8":
        case.quant.quant_format = "int-quantized"
    elif change == "ignore":
        case.quant.ignore = [f"{PREFIX}.{i}.{proj}_proj" for i in range(4) for proj in ("gate", "up", "down")]
    elif change == "specialized":
        class Specialized(CT):
            def get_scheme_dict(self, layer, prefix):
                return None  # This subclass leaves all expert projections unquantized.
        case.quant = Specialized.from_config(case.checkpoint)
    assert case.quant.get_quant_method(case.layer, PREFIX) == "Core"


def test_other_expert_ignore_is_checked_before_binding(case):
    case.quant.ignore = [f"{PREFIX}.3.down_proj"]
    with pytest.raises(ValueError, match="uniform"):
        case.quant.get_quant_method(case.layer, PREFIX)


@pytest.mark.parametrize("gate,up,down,fused", [
    ("gate_proj", "up_proj", "down_proj", "gate_up_proj"),
    ("w1", "w3", "w2", "w13"),
])
def test_stacked_experts_do_not_override_numbered_rules(case, gate, up, down, fused):
    case.layer.ckpt_gate_proj_name, case.layer.ckpt_up_proj_name = gate, up
    case.layer.ckpt_down_proj_name = down
    group = case.checkpoint["config_groups"]["group"]
    group["targets"] = [f"{PREFIX}.{name}" for name in (fused, down)]
    quant = CT.from_config(case.checkpoint)
    assert type(quant.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method
    quant.ignore = [f"{PREFIX}.0.{up}"]
    with pytest.raises(ValueError, match="uniform"):
        quant.get_quant_method(case.layer, PREFIX)
    quant.ignore = [f"{PREFIX}.3.{down}"]
    with pytest.raises(ValueError, match="uniform"):
        quant.get_quant_method(case.layer, PREFIX)
    # Core must not retry the stacked alias after a partial numbered ignore.
    group["targets"] = [f"{PREFIX}.{fused}"]
    quant = CT.from_config(case.checkpoint)
    quant.ignore = [f"{PREFIX}.0.{up}"]
    with pytest.raises(ValueError, match="uniform"):
        quant.get_quant_method(case.layer, PREFIX)


def _expert_config(case, targets, *, int8=(), ignore=(), cls=CT):
    group = case.checkpoint["config_groups"]["group"]
    groups = {"fp8": dict(group, targets=targets, format="float-quantized")}
    if int8:
        groups["int8"] = dict(targets=int8, format="int-quantized",
                              weights=dict(group["weights"], type="int"),
                              input_activations=dict(group["input_activations"], type="int"))
    return cls.from_config(dict(case.checkpoint, format="mixed-precision",
                                config_groups=groups, ignore=list(ignore)))


def test_parent_qualified_expert_aliases(case):
    targets = [f"{PREFIX}.{name}" for name in ("w1", "w3", "down_proj")]
    cfg = _expert_config(case, targets)
    cfg.packed_modules_mapping = {"experts.gate_up_proj": ["experts.w1", "experts.w3"]}
    assert type(cfg.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method
    cfg.ignore = [f"{PREFIX}.1.w3"]
    with pytest.raises(ValueError, match="uniform|conflicting"):
        cfg.get_quant_method(case.layer, PREFIX)


@pytest.mark.parametrize("owner", ["ct", "qwen4-mtp", "glm-tp8"])
@pytest.mark.parametrize("alias,proj", [("w1", "gate_proj"), ("w3", "up_proj")])
@pytest.mark.parametrize("rule", ["ignore", "int8", "conflict", "same"])
@pytest.mark.parametrize("regex", [False, True])
def test_numbered_expert_aliases_precede_stacked_defaults(case, owner, alias, proj, rule, regex):
    from hcu_vllm_das.qwen4.w4a8_moe import Qwen4PackedConfig

    mtp = owner == "qwen4-mtp"
    prefix = "mtp.layers.40.mlp.experts" if mtp else PREFIX
    ckpt = "mtp.layers.0.mlp.experts" if mtp else PREFIX
    target = f"{ckpt}.1.{alias}"
    if regex:
        target = "re:^" + re.escape(target) + "$"
    stacked = [f"{ckpt}.{s}" for s in ("w1", "w3", "down_proj")]
    if rule in ("conflict", "same"):
        stacked.append(f"{ckpt}.1.{proj}")
    if rule == "same":
        stacked.append(target)
    cfg = _expert_config(case, stacked, int8=[target] if rule in ("int8", "conflict") else [],
                         ignore=[target] if rule == "ignore" else [],
                         cls=Qwen4PackedConfig if mtp else CT)
    cfg.packed_modules_mapping = {"gate_up_proj": ["w1", "w3"]}
    if mtp:
        cfg._mtp_start_layer_idx = 40
        cfg._qwen4_channel_fp8 = True
        cfg._qwen4_pipeline_parallel_size = 1
    if owner == "glm-tp8":
        cfg = glm.Glm53ChannelConfig.for_moe(cfg)
        _glm_tp8(case)
    before = deepcopy((cfg.target_scheme_map, cfg.packed_modules_mapping, cfg.ignore))
    if rule == "same":
        expected = glm.Glm53ChannelMethod if owner == "glm-tp8" else fp8.CTChannelFp8Method
        assert type(cfg.get_quant_method(case.layer, prefix)) is expected
    else:
        with pytest.raises(ValueError, match="uniform|conflicting"):
            cfg.get_quant_method(case.layer, prefix)
        assert not list(case.layer.named_parameters())
    assert (cfg.target_scheme_map, cfg.packed_modules_mapping, cfg.ignore) == before


@pytest.mark.parametrize("fused,shards", [
    ("gate_up_proj", ["gate_proj", "up_proj"]),
    ("gate_up_proj", ["w1", "w3"]),
    ("w13", ["w1", "w3"]),
])
@pytest.mark.parametrize("mixed", [False, True])
def test_packed_expert_checks_both_shards(case, fused, shards, mixed):
    if fused == "w13":
        case.layer.ckpt_gate_proj_name, case.layer.ckpt_up_proj_name = shards
        case.layer.ckpt_down_proj_name = "w2"
    gate, up = [f"{PREFIX}.{name}" for name in shards]
    targets = [gate, f"{PREFIX}.{case.layer.ckpt_down_proj_name}"]
    quant = _expert_config(case, targets if mixed else [*targets, up], int8=[up] if mixed else [])
    quant.packed_modules_mapping = {fused: shards}
    # Core's fused lookup returns the first matched shard even when the second differs.
    assert quant.get_scheme_dict(case.layer, f"{PREFIX}.{fused}") == quant.get_scheme_dict(case.layer, gate)
    if mixed:
        with pytest.raises(ValueError, match="uniform|shards"):
            quant.get_quant_method(case.layer, PREFIX)
    else:
        assert type(quant.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method


@pytest.mark.parametrize("fused,gate,up,down", [
    ("gate_up_proj", "gate_proj", "up_proj", "down_proj"),
    ("gate_up_proj", "w1", "w3", "down_proj"),
    ("w13", "w1", "w3", "w2"),
])
@pytest.mark.parametrize("ignore", ["none", "gate", "up", "both", "all",
                                     "canonical_gate", "canonical_up", "canonical_all", "mixed_all"])
@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("scope", ["", "experts."])
def test_explicit_fused_target_checks_shard_exclusions(
        case, fused, gate, up, down, ignore, mtp, scope):
    from hcu_vllm_das.qwen4.w4a8_moe import Qwen4PackedConfig

    prefix = "mtp.layers.40.mlp.experts" if mtp else PREFIX
    ckpt = "mtp.layers.0.mlp.experts" if mtp else PREFIX
    if fused == "w13":
        case.layer.ckpt_gate_proj_name, case.layer.ckpt_up_proj_name = gate, up
        case.layer.ckpt_down_proj_name = down
    ignored = {"canonical_gate": (case.layer.ckpt_gate_proj_name,),
               "canonical_up": (case.layer.ckpt_up_proj_name,),
               "canonical_all": (case.layer.ckpt_gate_proj_name, case.layer.ckpt_up_proj_name, down),
               "mixed_all": (gate, case.layer.ckpt_up_proj_name, down),
               "none": (), "gate": (gate,), "up": (up,), "both": (gate, up),
               "all": (gate, up, down)}[ignore]
    cfg = _expert_config(case, [f"{ckpt}.{fused}", f"{ckpt}.{down}"],
                         ignore=[f"{ckpt}.{name}" for name in ignored],
                         cls=Qwen4PackedConfig if mtp else CT)
    if mtp:
        cfg._mtp_start_layer_idx = 40
        cfg._qwen4_channel_fp8 = True
        cfg._qwen4_pipeline_parallel_size = 1
    cfg.packed_modules_mapping = {scope + fused: [scope + gate, scope + up]}
    original = deepcopy((cfg.target_scheme_map, cfg.packed_modules_mapping, cfg.ignore))
    if ignore == "none":
        assert type(cfg.get_quant_method(case.layer, prefix)) is fp8.CTChannelFp8Method
    elif ignore in ("all", "canonical_all", "mixed_all"):
        assert fp8.resolved_expert_config(cfg, case.layer, prefix)[1] is None
        assert cfg.get_quant_method(case.layer, prefix) == "Core"
    else:
        with pytest.raises(ValueError, match="uniform|shards"):
            cfg.get_quant_method(case.layer, prefix)
    assert (cfg.target_scheme_map, cfg.packed_modules_mapping, cfg.ignore) == original


@pytest.mark.parametrize("expert", [None, 0, 3])
def test_stacked_mtp_respects_checkpoint_numbered_ignore(case, expert):
    from hcu_vllm_das.qwen4.w4a8_moe import Qwen4PackedConfig

    prefix, ckpt = "mtp.layers.40.mlp.experts", "mtp.layers.0.mlp.experts"
    targets = [f"{ckpt}.gate_up_proj", f"{ckpt}.down_proj"]
    ignore = [] if expert is None else [f"{ckpt}.{expert}.up_proj"]
    quant = _expert_config(case, targets, ignore=ignore, cls=Qwen4PackedConfig)
    quant._mtp_start_layer_idx = 40
    quant._qwen4_channel_fp8 = True
    quant._qwen4_pipeline_parallel_size = 1
    if expert is None:
        assert type(quant.get_quant_method(case.layer, prefix)) is fp8.CTChannelFp8Method
    else:
        with pytest.raises(ValueError, match="uniform"):
            quant.get_quant_method(case.layer, prefix)


@pytest.mark.parametrize("previous_layer", [False, True])
@pytest.mark.parametrize("rule", ["ignore", "int8", "fp8", "partial-ignore", "partial-int8"])
def test_stacked_rule_precedes_linear_expert_default(case, previous_layer, rule):
    stacked = [f"{PREFIX}.gate_up_proj", f"{PREFIX}.down_proj"]
    if rule.startswith("partial-"):
        stacked = stacked[1:]
    quant = _expert_config(case, ["Linear", *stacked] if rule == "fp8" else ["Linear"],
                           int8=stacked if rule.endswith("int8") else [],
                           ignore=stacked if rule.endswith("ignore") else [])
    if previous_layer:
        quant._add_fused_moe_to_target_scheme_map()
        assert quant.target_scheme_map["RoutedExperts"] is quant.target_scheme_map["Linear"]
    if rule.startswith("partial-"):
        with pytest.raises(ValueError, match="uniform"):
            quant.get_quant_method(case.layer, PREFIX)
    elif rule == "fp8":
        assert type(quant.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method
    else:
        assert quant.get_quant_method(case.layer, PREFIX) == "Core"


@pytest.mark.parametrize("packed", [True, False])
def test_qwen4_fp8_respects_master_rollback(case, monkeypatch, packed):
    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe

    cls = w4a8_moe.Qwen4PackedConfig if packed else fp8_moe.Qwen4ChannelConfig
    quant = fp8_moe._copy_config(case.config, case.quant, cls, channel_fp8=not packed).quant_config
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with patch.object(quant, "get_scheme_dict", wraps=quant.get_scheme_dict) as lookup:
        assert quant.get_quant_method(case.layer, PREFIX) == "Core"
        lookup.assert_not_called()


@pytest.mark.parametrize("explicit", [True, False])
def test_stacked_fused_lookup_shared_only_within_layer(case, monkeypatch, explicit):
    fused = f"{PREFIX}.gate_up_proj"
    targets = [fused] if explicit else [f"{PREFIX}.gate_proj", f"{PREFIX}.up_proj"]
    quant = _expert_config(case, [*targets, f"{PREFIX}.down_proj"])
    quant.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    lookups = []
    original = CT.get_scheme_dict

    def record(self, layer, name):
        if name == fused:
            lookups.append(bool(self.packed_modules_mapping))
        return original(self, layer, name)

    monkeypatch.setattr(CT, "get_scheme_dict", record)
    assert type(quant.get_quant_method(case.layer, PREFIX)) is fp8.CTChannelFp8Method
    # A miss needs one further probe to distinguish exclusions from no rule.
    assert lookups == ([False] if explicit else [False, False])
    quant.ignore = [f"{PREFIX}.up_proj"]
    with pytest.raises(ValueError, match="uniform|shards"):
        quant.get_quant_method(case.layer, PREFIX)


@pytest.mark.parametrize("owner", ["ct", "qwen4", "qwen4-mtp"])
@pytest.mark.parametrize("override", [
    "int8", "ignore", "numbered-ignore", "shard-ignore", "alias-int8", "alias-ignore",
    "runtime-class-int8", "runtime-class-ignore", "alias-class-int8", "alias-class-ignore",
    "runtime-regex-int8", "runtime-regex-ignore", "alias-regex-int8", "alias-regex-ignore",
])
def test_real_core_registers_effective_expert_dtype(native_case, monkeypatch, owner, override):
    from hcu_vllm_das.qwen4 import fp8_moe, w4a8_moe
    from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (
        CompressedTensorsW8A8Int8MoEMethod,
    )

    # Leave Core CT method selection and weight registration intact. Only
    # device discovery and the unused forward backend need substitutes.
    monkeypatch.setattr(compressed_tensors.current_platform, "get_device_capability", lambda: None,
                        raising=False)
    monkeypatch.setattr(CompressedTensorsW8A8Int8MoEMethod.__module__ + ".select_int8_moe_backend",
                        lambda **kwargs: (None, None))
    monkeypatch.setattr(UnquantizedFusedMoEMethod.__module__ + ".select_unquantized_moe_backend",
                        lambda **kwargs: (None, None))
    monkeypatch.setattr(UnquantizedFusedMoEMethod, "dispatch_forward", lambda *a, **kw: None)

    case = native_case
    mtp = owner == "qwen4-mtp"
    prefix = "mtp.layers.40.mlp.experts" if mtp else PREFIX
    ckpt = "mtp.layers.0.mlp.experts" if mtp else PREFIX
    stacked = [f"{ckpt}.gate_up_proj", f"{ckpt}.down_proj"]
    int8 = override.endswith("int8")
    if override.startswith(("alias-", "runtime-")):
        parts = ("w1", "w3") if override.startswith("alias-") else ("gate_proj", "up_proj")
        numbered = [f"{ckpt}.{i}.{proj}" for i in range(case.moe.num_logical_experts)
                    for proj in (*parts, "down_proj")]
        fallback = (["RoutedExperts"] if "-class-" in override else
                    ["re:^RoutedExperts$"] if "-regex-" in override else stacked)
        quant = _expert_config(case, fallback, int8=numbered if int8 else [],
                               ignore=[] if int8 else numbered)
    elif override == "shard-ignore":
        quant = _expert_config(case, stacked, ignore=[
            f"{ckpt}.{proj}_proj" for proj in ("gate", "up", "down")
        ])
    elif override == "numbered-ignore":
        ignored = [f"{ckpt}.{i}.{proj}_proj" for i in range(case.moe.num_logical_experts)
                   for proj in ("gate", "up", "down")]
        quant = _expert_config(case, stacked, ignore=ignored)
    else:
        quant = _expert_config(case, ["Linear"], int8=stacked if override == "int8" else [],
                               ignore=stacked if override == "ignore" else [])
    parts = ["w1", "w3"] if override.startswith(("alias-", "runtime-")) else ["gate_proj", "up_proj"]
    quant.packed_modules_mapping = {"gate_up_proj": parts}
    if owner != "ct":
        cls = w4a8_moe.Qwen4PackedConfig if mtp else fp8_moe.Qwen4ChannelConfig
        quant = fp8_moe._copy_config(case.config, quant, cls, channel_fp8=True).quant_config
        if mtp:
            quant._mtp_start_layer_idx = 40
    targets, ignored = deepcopy(quant.target_scheme_map), list(quant.ignore)
    method = quant.get_quant_method(case.layer, prefix)
    assert type(method) is (CompressedTensorsW8A8Int8MoEMethod if int8 else UnquantizedFusedMoEMethod)
    method.create_weights(case.layer, 4, 2048, 512, torch.bfloat16)
    expected = {"w13_weight": torch.int8 if int8 else torch.bfloat16,
                "w2_weight": torch.int8 if int8 else torch.bfloat16}
    if int8:
        expected.update(w13_weight_scale=torch.float32, w2_weight_scale=torch.float32)
    assert {name: p.dtype for name, p in case.layer.named_parameters()} == expected
    assert quant.target_scheme_map == targets and quant.ignore == ignored


def test_foreign_ct_selector_is_preserved(monkeypatch):
    def foreign(*args):
        return "foreign"

    monkeypatch.setattr(CT, "get_quant_method", foreign)
    monkeypatch.setattr(policy, "_ct_binding", None)
    policy._bind_channel_fp8()
    assert CT.get_quant_method is foreign


@pytest.mark.parametrize("missing", [True, False])
def test_interior_capture_plan_checked_before_pack(case, monkeypatch, missing):
    method = case.quant.get_quant_method(case.layer, PREFIX)
    monkeypatch.setattr(policy, "check_health", lambda: None)
    monkeypatch.setattr(fp8.aiter_fp8, "prepare_weights", lambda *args: pytest.fail("packed too early"))
    layer = NS(w13_weight=NS(device=NS(index=1)), w2_weight=None, w13_weight_scale=None,
               w2_weight_scale=None, expert_map=None)

    def lookup(problem, tokens):
        if tokens == 16 and missing:
            raise NotImplementedError("no plan")
        return NS(layout_key=tokens == 16)

    monkeypatch.setattr(fp8, "_plan", lookup)
    with pytest.raises(NotImplementedError if missing else ValueError, match="no plan|layout at M=16"):
        method.process_weights_after_loading(layer)
    assert method.prepared is None


def test_core_clamp_mismatch_is_retryable_before_weight_packing(case, monkeypatch):
    case.layer.swiglu_limit = case.moe.swiglu_limit = 10.0
    method = case.quant.get_quant_method(case.layer, PREFIX)
    monkeypatch.setattr(policy, "check_health", lambda: None)
    monkeypatch.setattr(fp8, "_plan", lambda *args: NS(layout_key="raw"))
    monkeypatch.setattr(method, "get_fused_moe_quant_config", lambda layer: NS())
    kernel = NS(fused_experts=NS(activation_config=NS(clamp_limit=None)))
    monkeypatch.setattr(fp8, "make_fp8_moe_kernel", lambda *a, **kw: kernel)
    monkeypatch.setattr(fp8.aiter_fp8, "prepare_weights", lambda *args: pytest.fail("packed too early"))
    layer = NS(w13_weight=NS(device=NS(index=1)), w2_weight=None, w13_weight_scale=None,
               w2_weight_scale=None, expert_map=None, _expert_routing_tables=lambda: None)
    for _ in range(2):
        with pytest.raises(ValueError, match="activation limit"):
            method.process_weights_after_loading(layer)
        assert method.prepared is None and getattr(method, "moe_kernel", None) is None


def _enable_ep(case, rank=1, size=2):
    from vllm.model_executor.layers.fused_moe import config as core
    from vllm.model_executor.layers.fused_moe.expert_map_manager import determine_expert_map

    # Core assigns whole experts to each rank with EP, so routed TP is one.
    pc = NS(enable_expert_parallel=True, all2all_backend="allgather_reducescatter",
            enable_eplb=False, mori_ep_v2=False)
    with patch.object(core, "get_tensor_model_parallel_rank", return_value=rank):
        parallel = core.FusedMoEParallelConfig.make(size, 1, 1, 1, pc)
    assert (parallel.tp_size, parallel.ep_size, parallel.ep_rank) == (1, size, rank)
    case.parallel = case.moe.moe_parallel_config = parallel
    case.layer.expert_placement_strategy = "linear"
    local, mapping, mask = determine_expert_map(
        parallel.ep_size, rank, case.moe.num_experts, return_expert_mask=True)
    case.moe.num_local_experts = local
    case.layer._expert_map = mapping
    case.layer.expert_mask = mask


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_ep_uses_local_expert_count_for_any_even_partition(case, size):
    case.moe.num_experts = case.moe.num_logical_experts = 48
    _enable_ep(case, rank=size - 1, size=size)
    method = case.quant.get_quant_method(case.layer, PREFIX)
    assert type(method) is fp8.CTChannelFp8Method
    assert method.problem.experts == 48 // size
    mapping = case.layer._expert_map
    fp8._validate_expert_map(case.moe, mapping, mapping.device)


@pytest.mark.parametrize("owner,field,value", [
    ("parallel", "tp_size", 2), ("parallel", "tp_rank", 1),
    ("parallel", "ep_rank", -1), ("parallel", "ep_rank", 2),
    ("parallel", "dp_size", 2), ("parallel", "pcp_size", 2),
    ("parallel", "sp_size", 2), ("parallel", "enable_eplb", True),
    ("parallel", "all2all_backend", "passthrough"),
    ("moe", "num_local_experts", 3), ("moe", "num_logical_experts", 3),
    ("moe", "experts_per_token", 3), ("moe", "moe_backend", "auto"),
    ("layer", "expert_placement_strategy", "round_robin"),
])
def test_ineligible_ep_preserves_core(case, owner, field, value):
    _enable_ep(case)
    setattr(getattr(case, owner), field, value)
    assert case.quant.get_quant_method(case.layer, PREFIX) == "Core"


def test_ep_respects_master_switch_and_remote_expert_rules(case, monkeypatch):
    _enable_ep(case)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert case.quant.get_quant_method(case.layer, PREFIX) == "Core"
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    case.quant.ignore = [f"{PREFIX}.1.up_proj"]  # on the other EP rank
    with pytest.raises(ValueError, match="uniform"):
        case.quant.get_quant_method(case.layer, PREFIX)


def test_ep_load_requires_canonical_map_for_this_rank(case):
    _enable_ep(case)
    mapping = case.layer._expert_map
    fp8._validate_expert_map(case.moe, mapping, mapping.device)
    for invalid in (None, case.layer.expert_mask, mapping.long(), mapping[:-1],
                    mapping.roll(2), mapping.flip(0), mapping.clamp_max(0),
                    torch.stack((mapping, mapping), dim=1)[:, 0]):
        with pytest.raises(ValueError):
            fp8._validate_expert_map(case.moe, invalid, mapping.device)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_ep_routes_contribute_once_across_ranks(case, monkeypatch, dtype):
    # A mixed row, one fully local row per rank, padding and invalid IDs.
    # Narrowing the last ID first would route a nonfinite weight to expert 1.
    ids = torch.tensor([[0, 3], [1, 0], [3, 2], [-1, -1],
                        [-1, 2**32 + 1 if dtype == torch.int64 else 4]], dtype=dtype)
    weights = torch.tensor([[.25, .75], [.5, .5], [.25, .75], [float("nan")] * 2,
                            [float("nan")] * 2], dtype=torch.float32)
    x = torch.ones((len(ids), case.moe.hidden_dim), dtype=torch.bfloat16)
    x[3:] = float("nan")
    total = torch.zeros_like(x)
    calls = []

    def run(hidden, scores, local_ids, prepared, plan, *, output):
        calls.append((rank, plan))
        assert local_ids.dtype == torch.int32
        assert ((local_ids >= 0) & (local_ids < 2)).all()
        assert (local_ids[:, 0] != local_ids[:, 1]).all()
        owned = (ids >= rank * 2) & (ids < rank * 2 + 2)
        assert torch.equal(local_ids[owned].long(), ids[owned].long() - rank * 2)
        assert torch.equal(scores, torch.where(owned, weights, 0))
        assert torch.equal(hidden, torch.where(owned.any(-1, keepdim=True), x, 0))
        output.copy_(hidden * (scores * (local_ids + rank * 2 + 1)).sum(-1, keepdim=True))

    monkeypatch.setattr(fp8, "_plan", lambda problem, tokens: (problem.experts, tokens))
    monkeypatch.setattr(fp8.aiter_fp8, "run", run)
    for rank in (0, 1):
        _enable_ep(case, rank)
        method = case.quant.get_quant_method(case.layer, PREFIX)
        assert type(method) is fp8.CTChannelFp8Method
        assert method.experts_cls._supports_parallel_config(case.parallel)
        experts = object.__new__(method.experts_cls)
        experts.moe_config, experts.problem = case.moe, method.problem
        experts.quant_config = NS(w1_scale=None, w2_scale=None)
        experts.prepared = NS(validate_bindings=lambda tensors: None)
        method.moe_kernel = NS(fused_experts=experts)
        case.layer.quant_method = method
        # Exercise Core's map-vs-mask selection after kernel installation.
        assert case.layer.expert_map is case.layer._expert_map
        for rows in (len(ids), 0):
            output = torch.empty_like(x[:rows])
            experts.apply(output, x[:rows], None, None, weights[:rows], ids[:rows],
                          case.moe.activation, 4, case.layer.expert_map, None, None,
                          None, None, None, False)
            total[:rows].add_(output)
    assert calls == [(0, (2, len(ids))), (1, (2, len(ids)))]
    expected = torch.tensor([3.25, 1.5, 3.25, 0., 0.], dtype=x.dtype)
    assert torch.equal(total, expected[:, None].expand_as(total))


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("tp,ep,pp", [(2, True, 1), (4, True, 1), (8, True, 1),
                                     (4, False, 1), (8, True, 2), (8, False, 2), (8, False, 1)])
def test_glm_dsa_delegates_other_partitions_to_shared_ct(case, tp, ep, pp, mtp):
    target = NS(model_type="glm_moe_dsa", hidden_size=6144,
                n_routed_experts=256, moe_intermediate_size=2048)
    hf = NS(**vars(target))
    if mtp:
        hf.model_type = "deepseek_mtp"
    cfg = NS(model_config=NS(hf_config=hf, quantization="compressed-tensors"),
             kernel_config=NS(moe_backend="aiter"), quant_config=case.quant,
             parallel_config=NS(tensor_parallel_size=tp, enable_expert_parallel=ep,
                                pipeline_parallel_size=pp, data_parallel_size=1,
                                prefill_context_parallel_size=1, enable_eplb=False),
             speculative_config=NS(target_model_config=NS(hf_config=target)))
    moe = case.moe
    moe.num_logical_experts = moe.num_experts = moe.num_local_experts = 256
    moe.hidden_dim = moe.hidden_dim_unpadded = 6144
    moe.intermediate_size_per_partition = moe.intermediate_size_per_partition_unpadded = (
        2048 if ep else 2048 // tp)
    moe.experts_per_token = 8
    case.parallel.tp_size = tp
    if ep:
        _enable_ep(case, rank=tp - 1, size=tp)
    case.config.parallel_config = cfg.parallel_config
    local = glm.local_config(cfg)
    assert local is not cfg  # keep the DSA model and indexer
    if (tp, ep, pp) == (8, False, 1):
        assert type(local.quant_config.get_quant_method(case.layer, PREFIX)) is glm.Glm53ChannelMethod
        return
    assert local.quant_config is case.quant
    method = local.quant_config.get_quant_method(case.layer, PREFIX)
    assert type(method) is fp8.CTChannelFp8Method
    assert method.problem.experts == (256 // tp if ep else 256)
    assert method.problem.n1 == 2 * moe.intermediate_size_per_partition


def _glm_tp8(case):
    moe = case.moe
    case.parallel.tp_size = 8
    moe.num_experts = moe.num_logical_experts = moe.num_local_experts = 256
    moe.hidden_dim = moe.hidden_dim_unpadded = 6144
    moe.intermediate_size_per_partition = moe.intermediate_size_per_partition_unpadded = 256
    moe.experts_per_token = 8


@pytest.mark.parametrize("parts", [["gate_proj", "up_proj"], ["w1", "w3"]])
@pytest.mark.parametrize("ignored", [[], ["gate_proj"], ["up_proj"], ["gate_proj", "up_proj", "down_proj"]])
def test_glm_reload_layout_respects_ct_exclusions(native_case, ignored, parts, monkeypatch):
    from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors

    case = native_case
    monkeypatch.setattr(compressed_tensors.current_platform, "get_device_capability", lambda: None,
                        raising=False)
    monkeypatch.setattr(UnquantizedFusedMoEMethod.__module__ + ".select_unquantized_moe_backend",
                        lambda **kwargs: (None, None))
    monkeypatch.setattr(UnquantizedFusedMoEMethod, "dispatch_forward", lambda *a, **kw: None)
    cfg = _expert_config(case, [f"{PREFIX}.gate_up_proj", f"{PREFIX}.down_proj"],
                         ignore=[f"{PREFIX}.{name}" for name in ignored])
    cfg.packed_modules_mapping = {"gate_up_proj": parts}
    legacy = glm.Glm53ChannelConfig.for_moe(cfg)
    _glm_tp8(case)
    if not ignored:
        assert type(legacy.get_quant_method(case.layer, PREFIX)) is glm.Glm53ChannelMethod
    elif len(ignored) == 3:
        method = legacy.get_quant_method(case.layer, PREFIX)
        assert type(method) is UnquantizedFusedMoEMethod
        with torch.device("meta"):
            method.create_weights(case.layer, 256, 6144, 256, torch.bfloat16)
        assert {k: p.dtype for k, p in case.layer.named_parameters()} == {
            "w13_weight": torch.bfloat16, "w2_weight": torch.bfloat16}
    else:
        with pytest.raises(ValueError, match="uniform|shards"):
            legacy.get_quant_method(case.layer, PREFIX)
