# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks for the explicitly selected V4 DSpark extension."""
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das import dsv4_decode as port
from test_dsv4_prefill import config


def decode_config():
    cfg = config("deep_gemm")
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.parallel_config.data_parallel_size = 8
    cfg.parallel_config.all2all_backend = "deepep_low_latency"
    cfg.parallel_config.expert_placement_strategy = "linear"
    cfg.model_config.hf_config.dspark_block_size = 5
    cfg.speculative_config = NS(method="dspark", num_speculative_tokens=5)
    return cfg


def test_ifb_opt_in_only():
    cfg = decode_config()
    assert not port.use_auto(cfg)
    cfg.scheduler_config = NS(max_num_seqs=64)
    cfg.additional_config = {"dsv4_all2all_backend": "deepep_auto"}
    port.validate(cfg)
    assert port.use_auto(cfg)
    cfg.scheduler_config.max_num_seqs = 65
    with pytest.raises(ValueError, match="64 sequences"):
        port.validate(cfg)
    cfg.scheduler_config.max_num_seqs = 64
    cfg.kv_transfer_config = NS()
    with pytest.raises(ValueError, match="colocated"):
        port.validate(cfg)
    cfg.kv_transfer_config = NS(kv_connector="DecodeBenchConnector",
                                kv_connector_module_path=None)
    port.validate(cfg)
    cfg.kv_transfer_config.kv_connector_module_path = "external"
    with pytest.raises(ValueError, match="colocated"):
        port.validate(cfg)
    cfg.kv_transfer_config = NS(kv_connector="NixlConnector", kv_connector_module_path=None)
    with pytest.raises(ValueError, match="colocated"):
        port.validate(cfg)
    cfg.kv_transfer_config = None
    cfg.additional_config["dsv4_all2all_backend"] = "unknown"
    with pytest.raises(ValueError, match="deepep_auto"):
        port.validate(cfg)


def test_ifb_requires_linear_expert_placement_only_for_auto():
    cfg = decode_config()
    cfg.parallel_config.expert_placement_strategy = "round_robin"
    port.validate(cfg)
    assert not port.use_auto(cfg)

    cfg.scheduler_config = NS(max_num_seqs=64)
    cfg.additional_config = {"dsv4_all2all_backend": "deepep_auto"}
    with pytest.raises(ValueError, match="expert_placement_strategy=linear"):
        port.validate(cfg)


@pytest.mark.parametrize("mode,limit,allowed", [
    ("FULL_AND_PIECEWISE", 384, True), ("FULL_AND_PIECEWISE", 512, False),
    ("FULL", 385, False), ("PIECEWISE", 400, False),
    ("FULL_DECODE_ONLY", 512, True), ("NONE", 512, True),
])
def test_ifb_mixed_capture_capacity(mode, limit, allowed):
    from vllm.config.compilation import CUDAGraphMode

    cfg = decode_config()
    cfg.model_config.enforce_eager = False
    cfg.scheduler_config = NS(max_num_seqs=64, max_num_batched_tokens=8192)
    cfg.compilation_config = NS(cudagraph_mode=CUDAGraphMode[mode],
                                cudagraph_capture_sizes=[limit, 16],
                                max_cudagraph_capture_size=limit)
    port.validate(cfg)  # Pure LL does not instantiate the HT path.
    cfg.additional_config = {"dsv4_all2all_backend": "deepep_auto"}
    if allowed:
        port.validate(cfg)
    else:
        with pytest.raises(ValueError, match="mixed graph capture exceeds LL capacity 384"):
            port.validate(cfg)
        cfg.model_config.enforce_eager = True
        port.validate(cfg)
    cfg.model_config.enforce_eager = False
    cfg.additional_config["dsv4_ll_capacity"] = 1024
    port.validate(cfg)


def test_ifb_route_across_ranks_and_graph_cleanup():
    import torch
    from hcu_vllm_das.moe.dsv4_auto import _use_ll

    calls = []
    buf = NS(clean_low_latency_buffer=lambda *a, **kw: calls.append((a, kw)))
    moe = NS(max_num_tokens=384, hidden_dim=4096, num_experts=256, experts_per_token=6)

    def context(*sizes):
        dp = NS(num_tokens_across_dp_cpu=torch.tensor(sizes, dtype=torch.int32))
        return NS(dp_metadata=dp, additional_kwargs={}, ubatch_slices=None, cudagraph_runtime_mode=None)

    for n in (8192, 385, 384, 1, 4096, 6):
        ctx = context(0, 1, n, 1, 0, 6, 0, 0)
        for _ in range(3):
            assert _use_ll(ctx, buf, moe) is (n <= 384)
    assert calls == [((384, 4096, 256), {"quant_group_size": 0, "num_topk": 6})] * 3
    moe.max_num_tokens = 1024
    for peak in (1024, 1025, 1024):
        ctx = context(0, 1, peak, 1, 0, 6, 0, 0)
        assert _use_ll(ctx, buf, moe) is (peak == 1024)
    assert calls[-2:] == [((1024, 4096, 256), {"quant_group_size": 0, "num_topk": 6})] * 2
    moe.max_num_tokens = 384
    mixed = context(0, 0, 0, 385, 0, 0, 0, 0)
    from vllm.config.compilation import CUDAGraphMode
    mixed.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    with pytest.raises(RuntimeError, match="HT requires eager"):
        _use_ll(mixed, buf, moe)
    with pytest.raises(RuntimeError, match="eight"):
        _use_ll(context(1), buf, moe)
    for change in ({"dp_metadata": None}, {"ubatch_slices": [1]}):
        ctx = context(*([6] * 8))
        vars(ctx).update(change)
        with pytest.raises(RuntimeError, match="synchronized"):
            _use_ll(ctx, buf, moe)


@pytest.mark.parametrize("capacity", [384, 1024])
def test_ifb_draft_skips_ht_but_keeps_ll_cleanup(monkeypatch, capacity):
    import torch
    from hcu_vllm_das.moe import dsv4_auto as auto

    cfg = decode_config()
    cfg.scheduler_config = NS(max_num_seqs=64)
    events = []
    buf = NS(clean_low_latency_buffer=lambda *a, **kw: events.append("clean"))
    base = auto.HcuDSV41ChannelFP8MoEMethod

    def init(self, w, a, moe, name):
        self._config = cfg
        self.moe = moe
        self.moe_kernel = NS(prepare_finalize=NS(buffer=buf))

    monkeypatch.setattr(base, "__init__", init)
    monkeypatch.setattr(base, "process_weights_after_loading", lambda *a: events.append("pack"))
    monkeypatch.setattr(base, "apply", lambda *a: events.append("ll"))
    monkeypatch.setattr(auto, "reserve_ht_workspace", lambda *a: pytest.fail("draft reserved HT"))
    moe = NS(max_num_tokens=8192, hidden_dim=4096, num_experts=256, experts_per_token=6)
    extra = {"dsv4_ll_capacity": capacity} if capacity != 384 else {}
    method = auto.V4AutoMethod(None, None, moe, draft=True, extra=extra)
    method.process_weights_after_loading(None)
    assert method.moe.max_num_tokens == capacity and moe.max_num_tokens == 8192
    for peak in (320, capacity, capacity + 1):
        dp = NS(num_tokens_across_dp_cpu=torch.tensor([0, peak] + [6] * 6))
        ctx = NS(dp_metadata=dp, additional_kwargs={}, ubatch_slices=None, cudagraph_runtime_mode=None)
        monkeypatch.setattr(auto, "get_forward_context", lambda: ctx)
        if peak > capacity:
            with pytest.raises(RuntimeError, match="draft exceeded"):
                method.apply(*([None] * 6))
        else:
            method.apply(*([None] * 6))
    assert events == ["pack", "clean", "ll", "clean", "ll"]


def test_ifb_ht_workspace_covers_skewed_routing(monkeypatch):
    import torch
    from hcu_vllm_das.moe import channel_fp8_runtime as runtime

    reservations = []
    monkeypatch.setattr(runtime, "current_workspace_manager",
                        lambda: NS(get_simultaneous=lambda *a: reservations.append(a)))
    moe = NS(max_num_tokens=8192, dp_size=8, experts_per_token=6,
             intermediate_size_per_partition=2048, hidden_dim=4096,
             num_experts=256, num_local_experts=32, in_dtype=torch.bfloat16,
             activation=None)
    experts = object.__new__(runtime.ChannelFP8ContiguousExperts)
    runtime.reserve_ht_workspace(experts, moe)
    ((rows, width), dtype), second = reservations[0]
    assert dtype == torch.bfloat16 and width == 4096
    assert second == reservations[0][0]
    assert rows == 401408  # round_up(8 * 8192 * 6 + 32 * 255, 256)
    # A rank can receive all six assignments of every token.
    counts = torch.tensor([65536] * 6 + [0] * 26)
    meta = NS(expert_num_tokens_cpu=counts)
    w13, w2, out = experts.workspace_shapes(
        65536, 4096, 4096, 6, 256, 32, meta, None,
    )
    assert max(w13[0], w2[0], out[0]) <= rows


@pytest.mark.parametrize("owner,key,value", [
    ("parallel_config", "prefill_context_parallel_size", 8),
    ("parallel_config", "data_parallel_size", 4),
    ("parallel_config", "all2all_backend", "deepep_high_throughput"),
    ("speculative_config", "num_speculative_tokens", 3),
    ("kernel_config", "moe_backend", "deep_gemm_mega_moe"),
    ("cache_config", "enable_prefix_caching", True),
    ("cache_config", "swa_bounded_replay", True),
    ("model_config", "quantization", "fp8"),
])
def test_decode_scope(owner, key, value):
    cfg = decode_config()
    port.validate(cfg)
    setattr(getattr(cfg, owner), key, value)
    with pytest.raises(ValueError):
        port.validate(cfg)


@pytest.mark.parametrize("field", ["num_attention_heads", "head_dim", "index_head_dim", "index_topk"])
@pytest.mark.parametrize("value", [None, 1])
def test_unsupported_attention_geometry(field, value):
    cfg = decode_config()
    hf = cfg.model_config.hf_config
    if value is None:
        delattr(hf, field)
    else:
        setattr(hf, field, value)
    with pytest.raises(ValueError, match="Flash"):
        port.validate(cfg)


@pytest.mark.parametrize("capabilities", [False, True])
def test_conflicting_roles_rejected_before_publication(monkeypatch, capabilities):
    pre = port.dsv4_prefill
    context = NS(requested_extensions=set(), requested_capabilities=set())
    if capabilities:
        context.requested_capabilities.update((port.CAPABILITY, pre.CAPABILITY))
    else:
        context.requested_extensions.update((port.ENTRY, pre.ENTRY))
    for role in (pre, port):
        monkeypatch.setattr(role, "_registry", lambda: pytest.fail("registry accessed"))
        with pytest.raises(ValueError, match="separate processes"):
            role.activate(context)


def test_registration(monkeypatch):
    class Registry:
        models = {k: NS(module_name="vllm.models.deepseek_v4", class_name=cls)
                  for k, (cls, _) in port._MODELS.items()}

        @classmethod
        def register_model(cls, name, path):
            module, symbol = path.split(":")
            cls.models[name] = NS(module_name=module, class_name=symbol)

    monkeypatch.setattr(port, "_registry", lambda: Registry)
    monkeypatch.setattr(port, "_entries", {})
    requested = NS(requested_extensions={port.ENTRY}, requested_capabilities=set())
    draft = Registry.models["DSparkDraftModel"]
    Registry.models["DSparkDraftModel"] = object()
    with pytest.raises(RuntimeError):
        port.activate(requested)
    assert Registry.models[port.ARCH].class_name == port.ARCH
    Registry.models["DSparkDraftModel"] = draft
    port.activate(requested)
    port.activate(requested)
    port.check_health()
    Registry.models["DSparkDraftModel"] = draft
    with pytest.raises(RuntimeError):
        port.check_health()


def _draft_quant_config(monkeypatch, ignore):
    from hcu_vllm_das.models import dsv4_decode as dec

    cfg = decode_config()
    cfg.speculative_config.draft_model_config = NS(hf_config=NS(num_hidden_layers=43))
    monkeypatch.setattr(dec, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(port, "check_health", lambda: None)
    fp8 = dict(num_bits=8, type="float", symmetric=True)
    group = dict(targets=["Linear"], weights=dict(fp8, strategy="channel", dynamic=False),
                 input_activations=dict(fp8, strategy="token", dynamic=True))
    cfg.quant_config = dec.CompressedTensorsConfig.from_config(dict(
        config_groups={"base": group}, format="float-quantized", ignore=ignore))
    return cfg


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("rule", ["ignore", "regex", "override", "uniform"])
@pytest.mark.parametrize("mapped", [False, True], ids=["checkpoint", "core_mapped"])
def test_draft_expert_checkpoint_schemes(monkeypatch, stage, rule, mapped):
    import re
    from hcu_vllm_das.models import dsv4_decode as dec

    cfg = _draft_quant_config(monkeypatch, [])
    quant = cfg.quant_config
    monkeypatch.setattr(dec, "create_channel_fp8_moe_method", lambda *args: args)
    layer = object.__new__(dec.RoutedExperts)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    layer.moe_config = NS(num_logical_experts=8)
    prefix = f"draft.model.layers.{43 + stage}.ffn.experts"
    raw = f"mtp.{stage}.ffn.experts.7.w2"
    assert dec.HcuV4DraftForCausalLM._remap_dspark_name(None, raw) == (
        f"model.layers.{stage}.ffn.experts.7.w2")
    if rule == "override":
        quant.target_scheme_map[raw] = dict(quant.target_scheme_map["Linear"], input_activations=None)
    elif rule != "uniform":
        quant.ignore = [raw if rule == "ignore" else f"re:^{re.escape(raw)}$"]

    expected = raw
    if mapped:
        mapper = dec.HcuV4DecodeForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
        quant.apply_vllm_mapper(mapper)
        expected = f"model.{raw}"
        if rule == "override":
            assert expected in quant.target_scheme_map
        elif rule != "uniform":
            assert quant.ignore == [expected if rule == "ignore" else f"re:^{re.escape(expected)}$"]

    target = dec._config(cfg).quant_config
    draft = dec._config(cfg, draft=True).quant_config
    assert target.get_quant_method(layer, "model.layers.2.ffn.experts")[-1] == "model.layers.2.ffn.experts"
    if rule == "uniform":
        assert draft.get_quant_method(layer, prefix)[-1] == prefix
    else:
        with pytest.raises(ValueError, match=re.escape(expected)):
            draft.get_quant_method(layer, prefix)


def _linear_quant_config(monkeypatch, ignore):
    cfg = _draft_quant_config(monkeypatch, ignore)
    # Exercise Core's matcher and method selection without initializing a GPU kernel.
    monkeypatch.setattr(cfg.quant_config, "_check_scheme_supported", lambda *a: None)
    monkeypatch.setattr(cfg.quant_config, "_get_scheme_from_parts",
                        lambda **kw: NS(get_min_capability=lambda: 0, args=kw))
    return cfg


@pytest.mark.parametrize("rule,prefix", [
    (["mtp.2.attn.wq_b"], "model.layers.45.attn.wq_b"),
    ([r"re:^mtp\.[12]\.attn\.wq_b$"], "draft.model.layers.44.attn.wq_b"),
    (["model.mtp.0.attn.wo_b"], "draft.model.layers.43.attn.wo_b"),
    (["mtp.0.main_proj"], "draft.model.main_proj"),
    (["mtp.1.ffn.shared_experts.w2"], "model.layers.44.ffn.shared_experts.down_proj"),
    (["mtp.2.attn.wq_a", "mtp.2.attn.wkv"], "model.layers.45.attn.fused_wqa_wkv"),
    (["mtp.0.ffn.shared_experts.w1", "mtp.0.ffn.shared_experts.w3"],
     "model.layers.43.ffn.shared_experts.gate_up_proj"),
    (["model.layers.45.attn.wq_b"], "model.layers.45.attn.wq_b"),
    (["re:.*attn.wo_a.*"], "model.layers.45.attn.wo_a"),
])
def test_draft_linear_ignore(monkeypatch, rule, prefix):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod
    from hcu_vllm_das.models import dsv4_decode as dec

    cfg = _linear_quant_config(monkeypatch, rule)
    draft = dec._config(cfg, draft=True).quant_config
    target = dec._config(cfg).quant_config

    def ignored(config, name):
        layer = object.__new__(ColumnParallelLinear)
        return isinstance(config.get_quant_method(layer, name), UnquantizedLinearMethod)

    assert ignored(draft, prefix)
    assert not ignored(draft, "model.layers.43.attn.wq_b")
    assert not ignored(target, "model.layers.2.attn.wq_b")
    assert not ignored(target, "model.main_proj")
    assert cfg.quant_config.ignore == rule
    assert not cfg.quant_config.packed_modules_mapping


@pytest.mark.parametrize("rule", ["ignore", "override"])
def test_draft_linear_partial_rule(monkeypatch, rule):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from hcu_vllm_das.models import dsv4_decode as dec

    raw = "mtp.2.attn.wq_a"
    cfg = _linear_quant_config(monkeypatch, [raw] if rule == "ignore" else [])
    if rule == "override":
        schemes = cfg.quant_config.target_scheme_map
        schemes[raw] = dict(schemes["Linear"], input_activations=None)
    draft = dec._config(cfg, draft=True).quant_config
    with pytest.raises(ValueError, match="shards"):
        draft.get_quant_method(object.__new__(MergedColumnParallelLinear),
                               "model.layers.45.attn.fused_wqa_wkv")


def test_draft_linear_override(monkeypatch):
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from hcu_vllm_das.models import dsv4_decode as dec

    cfg = _linear_quant_config(monkeypatch, [])
    schemes = cfg.quant_config.target_scheme_map
    schemes["mtp.2.attn.wq_b"] = dict(schemes["Linear"], input_activations=None)
    draft = dec._config(cfg, draft=True).quant_config
    for stage in (0, 1, 2):
        layer = object.__new__(ColumnParallelLinear)
        draft.get_quant_method(layer, f"model.layers.{43 + stage}.attn.wq_b")
        assert (layer.scheme.args["input_quant"] is None) == (stage == 2)


def _draft_with_overrides(monkeypatch, targets, *, reverse=False, ignore=()):
    from hcu_vllm_das.models import dsv4_decode as dec

    cfg = _linear_quant_config(monkeypatch, list(ignore))
    base = cfg.quant_config.target_scheme_map["Linear"]
    override = dict(base, input_activations=None)
    rules = {"re:.*": base, **dict.fromkeys(targets, override)}
    cfg.quant_config.target_scheme_map = dict(reversed(rules.items())) if reverse else rules
    return dec._config(cfg, draft=True).quant_config


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("prefix,targets", [
    ("draft.model.layers.45.attn.wq_b", ["model.mtp.2.attn.wq_b"]),
    ("draft.model.layers.45.attn.wq_b", ["mtp.2.attn.wq_b"]),
    ("draft.model.layers.45.attn.wq_b", ["draft.model.layers.45.attn.wq_b"]),
    ("model.main_proj", ["mtp.0.main_proj"]),
    ("model.layers.43.ffn.shared_experts.down_proj", ["model.mtp.0.ffn.shared_experts.w2"]),
    ("model.layers.45.attn.fused_wqa_wkv", ["mtp.2.attn.wq_a", "model.mtp.2.attn.wkv"]),
    ("model.layers.44.ffn.shared_experts.gate_up_proj",
     ["mtp.1.ffn.shared_experts.w1", "mtp.1.ffn.shared_experts.w3"]),
])
def test_draft_exact_before_regex(monkeypatch, prefix, targets, reverse):
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    draft = _draft_with_overrides(monkeypatch, targets, reverse=reverse)
    original = list(draft.target_scheme_map)
    for name in (prefix, "model.layers.43.attn.wq_b", prefix):
        layer = object.__new__(ColumnParallelLinear)
        draft.get_quant_method(layer, name)
        assert (layer.scheme.args["input_quant"] is None) == (name == prefix)
    assert list(draft.target_scheme_map) == original


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("targets", [
    ["model.mtp.2.attn.wq_a"],
    ["mtp.2.attn.wkv"],
])
def test_draft_regex_cannot_mask_partial_shard(monkeypatch, reverse, targets):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    draft = _draft_with_overrides(monkeypatch, targets, reverse=reverse)
    with pytest.raises(ValueError, match="shards"):
        draft.get_quant_method(object.__new__(MergedColumnParallelLinear),
                               "draft.model.layers.45.attn.fused_wqa_wkv")


def test_draft_shard_exclusions_across_aliases(monkeypatch):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, UnquantizedLinearMethod

    draft = _draft_with_overrides(monkeypatch, ["model.mtp.2.attn.fused_wqa_wkv"],
                                  ignore=["mtp.2.attn.wq_a", "model.mtp.2.attn.wkv"])
    method = draft.get_quant_method(object.__new__(MergedColumnParallelLinear),
                                    "model.layers.45.attn.fused_wqa_wkv")
    assert isinstance(method, UnquantizedLinearMethod)


@pytest.mark.parametrize("other", ["model.mtp.2.attn.wq_b", "model.layers.45.attn.wq_b"])
def test_draft_conflicting_exact_aliases(monkeypatch, other):
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    draft = _draft_with_overrides(monkeypatch, ["mtp.2.attn.wq_b"])
    draft.target_scheme_map[other] = draft.target_scheme_map["re:.*"]
    with pytest.raises(ValueError, match="Conflicting"):
        draft.get_quant_method(object.__new__(ColumnParallelLinear), "model.layers.45.attn.wq_b")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("alias", ["mtp.2", "model.mtp.2", "model.layers.45"])
def test_draft_expert_exact_before_regex(monkeypatch, reverse, alias):
    from hcu_vllm_das.models import dsv4_decode as dec

    name = f"{alias}.ffn.experts.7.w2"
    draft = _draft_with_overrides(monkeypatch, [name], reverse=reverse)
    layer = object.__new__(dec.RoutedExperts)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    layer.moe_config = NS(num_logical_experts=8)
    monkeypatch.setattr(dec, "create_channel_fp8_moe_method", lambda *a: pytest.fail("unsafe scheme"))
    with pytest.raises(ValueError, match="Channel-FP8") as exc:
        draft.get_quant_method(layer, "model.layers.45.ffn.experts")
    assert name in str(exc.value)


@pytest.mark.parametrize("reverse", [False, True])
def test_draft_regex_ambiguity_and_ignore(monkeypatch, reverse):
    from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

    raw = "mtp.2.attn.wq_b"
    prefix = "model.layers.45.attn.wq_b"
    draft = _draft_with_overrides(monkeypatch, [r"re:^mtp\.2\.attn\.wq_b$"], reverse=reverse)
    with pytest.raises(ValueError, match="Conflicting"):
        draft.get_quant_method(object.__new__(ColumnParallelLinear), prefix)
    # Equivalent exact aliases outrank both regexes, even with an implicit format.
    rules = draft.target_scheme_map
    rules[raw] = dict(rules["re:.*"], input_activations=None)
    rules[f"model.{raw}"] = dict(rules[raw], format=draft.quant_format)
    layer = object.__new__(ColumnParallelLinear)
    draft.get_quant_method(layer, prefix)
    assert layer.scheme.args["input_quant"] is None
    assert layer.scheme.args["layer_name"] == prefix
    draft.ignore = [prefix]
    method = draft.get_quant_method(object.__new__(ColumnParallelLinear), prefix)
    assert isinstance(method, UnquantizedLinearMethod)


def test_draft_and_target_use_private_decoder():
    from hcu_vllm_das.models import dsv4_decode as dec

    assert dec.HcuV4DecodeForCausalLM.model_cls is dec.Backbone
    assert dec.Draft.__init__.__globals__["DeepseekV4DecoderLayer"] is dec.Decoder
    assert dec.dspark.DSparkDeepseekV4Model.__init__.__globals__["DeepseekV4DecoderLayer"] is dec.core.DeepseekV4DecoderLayer
    assert dec._init_decoder.__globals__["DeepseekV4MoE"] is dec.DecodeMoE
    assert dec.DecodeAttention._dense.__globals__["flash_mla_with_kvcache"] is dec._decode
    marker = object()
    assert list(dec._weights([("mtp.2.ffn.w2.scale", marker), ("mtp.1.norm.weight", marker)])) == [
        ("mtp.2.ffn.w2.weight_scale", marker), ("mtp.1.norm.weight", marker)]


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_decode_c4_nonzero_pages(monkeypatch, width):
    import torch
    from hcu_vllm_das.models.dsv4_attention import _paged
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    monkeypatch.setattr(ops, "current_workspace_manager", lambda: NS(
        get_simultaneous=lambda spec: (torch.empty(spec[0], dtype=spec[1], device="cuda"),)))
    rng = torch.Generator(device="cuda").manual_seed(38)
    def fp8(*shape):
        return torch.randint(-2, 3, shape, dtype=torch.int8, device="cuda",
                             generator=rng).to(torch.float8_e4m3fn)
    q, k = fp8(2, width, 64, 128), fp8(4, 64, 128)
    weights = torch.randint(-1, 3, (2 * width, 64), generator=rng, device="cuda").float()
    scales = torch.randint(1, 4, (4, 64), generator=rng, device="cuda").float()
    cache = torch.cat((k.view(torch.uint8).flatten(1), scales.view(torch.uint8)), dim=1)
    cache = cache.view(4, 64, 1, 132)
    tables = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([[65] * width, [113] * width], device="cuda", dtype=torch.int32)
    lengths[0, 0] = 63
    logits = _paged(q, cache, weights, lengths, tables, None, 128, compress_ratio=4)
    for i in range(2 * width):
        pages = tables[i // width].long()
        keys = k.float()[pages].view(128, 128)
        ref = (keys @ q.float().flatten(0, 1)[i].T).relu() @ weights[i]
        ref *= scales[pages].flatten()
        end = lengths.flatten()[i].item()
        torch.testing.assert_close(logits[i, :end], ref[:end], atol=0, rtol=0)


def test_decode_plans_scoped_to_step_and_layer_type(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    monkeypatch.setattr(dec, "_provider", lambda: (None, lambda: (object(), None)))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="gfx938"))
    q = NS(device=None, shape=(6, 64, 512))
    seen = []

    def dense(q, cache, meta, attn, swa, out):
        seen.append(meta.tile_sched_swaonly if swa else getattr(
            meta, f"tile_sched_c{layer.compress_ratio}a"))

    layer = NS(kv_cache_dtype="fp8_ds_mla", _dense=dense)
    for _ in range(2):
        step = NS(tile_sched_swaonly=None, tile_sched_c4a=None, tile_sched_c128a=None)
        for ratio in (1, 4, 128, 1, 4, 128):
            layer.compress_ratio = ratio
            dec.DecodeAttention._forward_decode(
                layer, q, None, None, step, None, ratio == 1, None, False)
        assert seen[-6:-3] == seen[-3:]
    assert None not in seen and len(set(seen)) == 6


@pytest.mark.parametrize("page", [2, 64])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_decode_dense_graph(monkeypatch, page):
    """Nonzero SWA + compressed pages, masked padding, fresh lengths on replay."""
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    from flash_mla.flash_mla_interface import flash_mla_with_kvcache, get_mla_metadata

    monkeypatch.setattr(dec, "_provider", lambda: (flash_mla_with_kvcache, get_mla_metadata))
    monkeypatch.setattr(dec.vllm_flashmla_decode, "_require_dispatch_healthy", lambda: None)
    generator = torch.Generator().manual_seed(52)

    def bank(size):
        values = torch.randint(-2, 3, (128, 512), generator=generator).float()
        packed = torch.cat([values[:, :448].to(torch.float8_e4m3fn).view(torch.uint8),
                            values[:, 448:].bfloat16().view(torch.uint8)], 1)
        # Simulate padded page pitch as used by the unified KV allocator.
        storage = torch.empty((128 // size, size * 584 + 256), dtype=torch.uint8)
        storage[:, :size * 576].copy_(packed.reshape(128 // size, -1))
        storage[:, size * 576:].fill_(127)
        cache = storage.cuda()[:, :size * 584].view(-1, size, 1, 584)
        return values, cache

    main, swa = bank(32)
    extra, cache = bank(page)
    q = torch.randn(6, 1, 64, 512, generator=generator).bfloat16().cuda()
    out = torch.empty_like(q)
    sink = torch.linspace(-1, 1, 64, device="cuda")
    ids = torch.arange(128, dtype=torch.int32, device="cuda").expand(6, 1, -1).contiguous()
    more = torch.full((6, 1, 8192 if page == 2 else 512), -1, dtype=torch.int32, device="cuda")
    more[:, :, :128] = ids.flip(-1)
    lengths = torch.tensor([0, 1, 9, 17, 43, 127], dtype=torch.int32, device="cuda")
    counts = torch.tensor([0, 0, 3, 8, 64, 126], dtype=torch.int32, device="cuda")
    scale = 512 ** -0.5

    def layer(plan, indices, result):
        returned, _ = dec._decode(q=q, k_cache=swa, block_table=None, cache_seqlens=None, head_dim_v=512,
                    tile_scheduler_metadata=plan, softmax_scale=scale,
                    is_fp8_kvcache=True, indices=ids, topk_length=lengths, attn_sink=sink,
                    extra_k_cache=cache, extra_indices_in_kvcache=indices,
                    extra_topk_length=counts, out=result)
        assert returned is result

    other = torch.empty_like(out)
    different = more.clone()
    different[:, :, :128] = ids

    def run():
        plan = get_mla_metadata()[0]
        layer(plan, more, out)
        layer(plan, different, other)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(2):
        counts[2:].add_(step)
        lengths[1:].add_(step)
        graph.replay()
        independent = torch.empty_like(other)
        layer(get_mla_metadata()[0], different, independent)
        torch.testing.assert_close(other, independent, atol=0, rtol=0)
        for i, (n, m) in enumerate(zip(lengths.tolist(), counts.tolist())):
            kv = torch.cat((main[:n], extra.flip(0)[:m]))
            scores = (q[i, 0].float().cpu() @ kv.T) * scale
            probs = torch.cat((scores, sink.cpu()[:, None]), dim=1).softmax(1)
            ref = probs[:, :-1] @ kv
            torch.testing.assert_close(out[i, 0].float().cpu(), ref, atol=0.025, rtol=0.02)


@pytest.mark.parametrize("mode,choice,expected", [
    ("aiter", "auto", 32), ("aiter", "1", 1), ("aiter", "16", 16), ("stock", "auto", 1),
])
def test_decode_mhc_policy(monkeypatch, mode, choice, expected):
    from hcu_vllm_das.models import dsv4_decode as dec

    def init(layer):
        layer.hc_mult, layer.hidden_size = 4, 4096
        layer.mhc_pre = layer.mhc_fused_post_pre = lambda x, n_splits=1: (x, n_splits)

    monkeypatch.setattr(dec, "_init_decoder", init)
    monkeypatch.setattr(dec, "_tune_linears", lambda _: None)
    monkeypatch.setattr(dec.vllm_mhc, "selected_mode", lambda: mode)
    monkeypatch.setattr(dec.vllm_mhc, "selected_split_k", lambda mode: choice)
    layer = NS()
    dec.Decoder.__init__(layer)
    assert layer.mhc_pre("pre") == ("pre", expected)
    assert layer.mhc_fused_post_pre("fused") == ("fused", expected)


@pytest.mark.parametrize("rows", [6, 48, 384])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_decode_mhc_split_graph(rows):
    import torch
    from hcu_adapter.kernels.mhc_aiter import MhcAiterRuntime, load_provider
    from hcu_vllm_das.models.dsv4_decode import _SplitProjection

    if not torch.cuda.is_available() or not torch.version.hip or not getattr(
            torch.cuda.get_device_properties(0), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("Requires gfx938")
    runtime = MhcAiterRuntime(load_provider(), None, None, None, None)
    op = _SplitProjection(runtime.pre, 32)
    gen = torch.Generator(device="cuda").manual_seed(55)
    residual = torch.randn(rows, 4, 4096, device="cuda", dtype=torch.bfloat16, generator=gen)
    args = (residual, torch.randn(24, 16384, device="cuda", generator=gen) * .01,
            torch.ones(3, device="cuda") * .2, torch.randn(24, device="cuda", generator=gen),
            1e-6, 1e-6, 1e-6, 2., 20)
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op(*args)
    for delta in [0., .2]:
        residual.add_(delta)
        reference = runtime.pre(*args)
        graph.replay()
        for got, ref in zip(result, reference):
            if ref.dtype == torch.float32:
                torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
            else:
                torch.testing.assert_close(got, ref, atol=.02, rtol=.01)


@pytest.mark.parametrize("block_k", [256, 512])
@pytest.mark.parametrize("m", [1, 6, 12, 16, 48])
@pytest.mark.hcu
def test_decode_scaled_mm_tiles(m, block_k):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    assert dec.triton_scaled_mm.__globals__["scaled_mm_kernel"] is dec.scaled_mm_kernel
    assert dec._decode_mm.__code__ is dec.triton_scaled_mm.__code__
    kernel = object.__new__(dec._DecodeFP8)
    kernel.narrow_block_k = block_k
    gen = torch.Generator(device="cuda").manual_seed(123)
    for n, k in [(1536, 4096), (32768, 1024), (4096, 8192),
                 (8192, 1024), (4096, 4096), (4096, 2048)]:
        a = torch.randn(m, k, generator=gen, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn(n, k, generator=gen, device="cuda").to(torch.float8_e4m3fn)
        sa = torch.rand(m, 1, generator=gen, device="cuda")
        sb = torch.rand(n, 1, generator=gen, device="cuda")
        kw = dict(A=a, B=b.T, out_dtype=torch.bfloat16, As=sa, Bs=sb,
                  bias=None, output_shape=(m, n))
        def run():
            return kernel.apply_scaled_mm(**kw)
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
            native = dec.TritonFP8ScaledMMLinearKernel.apply_scaled_mm(kernel, **kw)
        for _ in range(2):
            sa.uniform_(generator=gen)
            graph.replay()
            ref = dec.TritonFP8ScaledMMLinearKernel.apply_scaled_mm(kernel, **kw)
            torch.testing.assert_close(out, native, rtol=0, atol=0)
            # Different Triton tiles can round the last BF16 bit differently.
            # Keep Graph parity exact and audit every discrepant eager value
            # against an independent FP64 dot product and both scales.
            eager = run()
            eps = torch.finfo(ref.dtype).eps
            torch.testing.assert_close(native, ref, rtol=eps, atol=0)
            torch.testing.assert_close(eager, ref, rtol=eps, atol=0)
            i, j = torch.where((native != ref) | (eager != ref))
            if i.numel():
                lhs = a.view(torch.uint8)[i].view(a.dtype).double()
                rhs = b.view(torch.uint8)[j].view(b.dtype).double()
                exact = (lhs * rhs).sum(1) * sa[i, 0].double() * sb[j, 0].double()
                for value in (native, eager, ref):
                    torch.testing.assert_close(value[i, j].double(), exact, rtol=eps, atol=0)


@pytest.mark.parametrize("n", [512, 1024, 2048])
@pytest.mark.hcu
def test_decode_compressor_graph(n):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    original = dec.rocm.DeepseekV4ROCMAiterMLAAttention._prepare_and_attn
    assert original.__globals__["torch"] is torch
    assert dec.DecodeAttention._prepare_and_attn.__globals__["torch"].mm is dec._compressor_mm
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    gen = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(6, 4096, device="cuda", generator=gen, dtype=torch.bfloat16)
    w = torch.randn(n, 4096, device="cuda", generator=gen, dtype=torch.bfloat16)
    def run():
        return dec._compressor_mm(x, w.T, out_dtype=torch.float32)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for _ in range(3):
        x.normal_(generator=gen)
        graph.replay()
        assert out.dtype == torch.float32
        ref = x.double() @ w.double().T
        torch.testing.assert_close(out.double(), ref, atol=5e-4, rtol=1e-5)
    if n == 1024:
        # The vendor's parallel reduction may differ across two calls.
        # Check dispatch separately from the FP64 numerical check above.
        from unittest.mock import patch
        with patch.object(torch, "mm", wraps=torch.mm) as native:
            run()
        native.assert_called_once()


@pytest.mark.parametrize("switch,real,bench", [
    (None, True, False), ("1", True, True), ("0", False, False),
])
def test_decode_wo_a_transfer_scope(monkeypatch, switch, real, bench):
    from hcu_vllm_das.models import dsv4_decode as dec

    if switch is None:
        monkeypatch.delenv(dec.WO_A_TOKEN_MAJOR_SWITCH, raising=False)
    else:
        monkeypatch.setenv(dec.WO_A_TOKEN_MAJOR_SWITCH, switch)
    assert dec._allow_wo_a_layout(None) is real
    kv = NS(kv_connector="DecodeBenchConnector", kv_connector_module_path=None)
    assert dec._allow_wo_a_layout(kv) is bench
    kv.kv_connector_module_path = "custom"
    assert not dec._allow_wo_a_layout(kv)
    kv.kv_connector_module_path = None
    kv.kv_connector = "MooncakeConnector"
    assert not dec._allow_wo_a_layout(kv)


def test_decode_wo_a_fallback(monkeypatch):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    parent = dec.rocm.DeepseekV4ROCMAiterMLAAttention
    monkeypatch.setattr(parent, "_o_proj", lambda self, x, pos: pos)
    layer = object.__new__(dec.DecodeAttention)
    torch.nn.Module.__init__(layer)
    layer._direct_wo_a = True
    layer._wo_b_scale = layer._wo_a_fp8_weight = None
    x = torch.ones(6, 64, 512, dtype=torch.bfloat16)
    assert layer._o_proj(x, 42) == 42
    layer._direct_wo_a = False
    assert layer._o_proj(x, 43) == 43


@pytest.mark.parametrize("rows", [5, 6, 12, 48, 49])
@pytest.mark.hcu
@pytest.mark.gfx938
def test_decode_wo_a_graph(rows):
    import torch
    from hcu_vllm_das.models import dsv4_decode as dec

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    device = torch.device("cuda:0")
    if not dec.wo_a_layout.qualify_wo_a_layout(device):
        pytest.skip("Native BMM preflight not admitted")
    layer = object.__new__(dec.DecodeAttention)
    torch.nn.Module.__init__(layer)
    layer._direct_wo_a = True
    layer._wo_b_scale = layer._wo_a_fp8_weight = None
    layer.n_local_groups, layer.o_lora_rank = 8, 1024
    layer.rotary_emb, layer.rope_head_dim = None, 64
    layer.wo_b = lambda z: z
    gen = torch.Generator(device=device).manual_seed(73)
    with torch.inference_mode():
        w = torch.randn(8192, 4096, device=device, generator=gen, dtype=torch.bfloat16)
        layer.wo_a = NS(weight=w)
        x = torch.randn(rows, 64, 512, device=device, generator=gen, dtype=w.dtype)
        layer._o_proj(x, None)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer._o_proj(x, None)
        for _ in range(2):
            x.normal_(generator=gen)
            graph.replay()
            ref = dec.rocm.DeepseekV4ROCMAiterMLAAttention._o_proj(layer, x, None)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            assert out.is_contiguous()


@pytest.mark.parametrize("backend,prefetch", [
    ("auto", False), ("uva", False), ("auto", True), ("prefetch", True),
])
@pytest.mark.parametrize("ifb", [False, True])
@pytest.mark.parametrize("params", [
    set(), {"w13_weight"}, {"w2_weight"}, {"w13_weight_scale"}, {"w2_weight_scale"},
    {"ffn.experts"}, {"routed_experts.w2_weight"}, {"attn", "experts"},
])
def test_decode_rejects_offload_of_packed_experts(monkeypatch, backend, prefetch, ifb, params):
    from vllm import envs
    from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig

    cfg = decode_config()
    if ifb:
        cfg.additional_config = {"dsv4_all2all_backend": "deepep_auto"}
        cfg.scheduler_config = NS(max_num_seqs=64)
    if prefetch:
        cfg.offload_config = OffloadConfig(
            offload_backend=backend,
            prefetch=PrefetchOffloadConfig(offload_group_size=2, offload_params=params))
    else:
        monkeypatch.setattr(envs, "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", True)
        cfg.offload_config = OffloadConfig(
            offload_backend=backend,
            uva=UVAOffloadConfig(cpu_offload_gb=1, cpu_offload_params=params))
    with pytest.raises(ValueError, match="packed expert parameter"):
        port.validate(cfg)


def test_decode_prefetch_preserves_unrelated_parameters():
    from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig

    cfg = decode_config()
    cfg.offload_config = OffloadConfig()
    port.validate(cfg)
    cfg.offload_config = OffloadConfig(prefetch=PrefetchOffloadConfig(
        offload_group_size=2, offload_params={"attn", "shared_experts", "weight"}))
    port.validate(cfg)
    cfg.offload_config = OffloadConfig(prefetch=PrefetchOffloadConfig(offload_group_size=64))
    port.validate(cfg)
    cfg.offload_config.offload_backend = "uva"
    cfg.offload_config.prefetch.offload_group_size = 2
    port.validate(cfg)


@pytest.mark.parametrize("backend", ["auto", "uva"])
def test_decode_cpu_offload_preserves_unrelated_parameters(backend):
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig

    cfg = decode_config()
    cfg.offload_config = OffloadConfig(offload_backend=backend)
    port.validate(cfg)
    cfg.offload_config.uva = UVAOffloadConfig(
        cpu_offload_gb=1, cpu_offload_params={"attn", "shared_experts", "weight", "w2"})
    port.validate(cfg)


def test_decode_validates_only_effective_offload_backend():
    from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig

    cfg = decode_config()
    cfg.offload_config = OffloadConfig(prefetch=PrefetchOffloadConfig(
        offload_group_size=2, offload_params={"attn"}))
    cfg.offload_config.uva = UVAOffloadConfig(cpu_offload_gb=1, cpu_offload_params={"experts"})
    # Core prefers a configured prefetch group in auto, even if both budgets are set.
    port.validate(cfg)
    cfg.offload_config.offload_backend = "prefetch"
    port.validate(cfg)
    cfg.offload_config.offload_backend = "uva"
    with pytest.raises(ValueError, match="cannot offload packed expert"):
        port.validate(cfg)
    cfg.offload_config.uva.cpu_offload_params = {"attn"}
    cfg.offload_config.prefetch.offload_params = {"experts"}
    port.validate(cfg)
    cfg.offload_config.offload_backend = "auto"
    with pytest.raises(ValueError, match="cannot prefetch packed expert"):
        port.validate(cfg)


@pytest.mark.parametrize("role", [port.dsv4_prefill, port])
@pytest.mark.parametrize("provider", ["channel_fp8", "slimquant"])
@pytest.mark.parametrize("by_capability", [False, True])
def test_explicit_role_precedes_shared_v4_registration(monkeypatch, role, provider, by_capability):
    from hcu_adapter.extensions import (
        ExtensionContext, ExtensionSpec, ExtensionStatus, activate_extensions,
    )

    if not hasattr(ExtensionSpec, "optional_alternatives"):
        pytest.skip("joint V4 publication requires Adapter optional alternatives")

    class Registry:
        models = {k: NS(module_name="vllm.models.deepseek_v4", class_name=native)
                  for k, (native, _) in port._MODELS.items()}

        @classmethod
        def register_model(cls, name, path):
            mod, symbol = path.split(":")
            cls.models[name] = NS(module_name=mod, class_name=symbol)

    def publish_shared(_):
        for name, (native, _) in port._MODELS.items():
            Registry.register_model(name, f"hcu_vllm_das.models.dsv4_dispatch:{native}")

    pre = port.dsv4_prefill
    monkeypatch.setattr(pre, "_entry", None)
    monkeypatch.setattr(port, "_entries", {})
    monkeypatch.setattr(role, "_registry", lambda: Registry)
    monkeypatch.setattr(pre.profile_worker, "install", lambda platform: True)
    generic = f"das_hcu_dsv4_{provider}"
    capability = f"dsv4-{provider.replace('_', '-')}"
    shared = ExtensionSpec(generic.replace("_", "-"), 1, 106, {capability}, publish_shared)
    points = [NS(name=generic, load=lambda: lambda: shared),
              NS(name=role.ENTRY, load=lambda: role.extension_spec)]
    context = ExtensionContext(
        "test", "0.33.0",
        requested_extensions=() if by_capability else {role.ENTRY},
        requested_capabilities={role.CAPABILITY} if by_capability else (),
    )
    reports = activate_extensions(context, points)
    assert {r.entry_point_name: r.status for r in reports} == {
        generic: ExtensionStatus.SKIPPED, role.ENTRY: ExtensionStatus.ACTIVE,
    }
    role.check_health()
    expected = "HcuV4PrefillForCausalLM" if role is pre else "HcuV4DecodeForCausalLM"
    assert Registry.models[port.ARCH].class_name == expected
    draft = "DSparkDeepseekV4ForCausalLM" if role is pre else "HcuV4DraftForCausalLM"
    assert Registry.models["DSparkDraftModel"].class_name == draft


@pytest.mark.parametrize("rows", [0, 6, 513])
def test_flash_decode_sender_quantization(rows):
    import torch
    from hcu_vllm_das.moe.dsv4_auto import _FlashDecodeHT
    from hcu_vllm_das.moe.channel_fp8_prepare import ChannelFP8PrepareError
    from vllm import _custom_ops as ops

    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("Requires HIP")
    ht = object.__new__(_FlashDecodeHT)
    ht._do_dispatch = lambda **kwargs: kwargs
    x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(6, device="cuda").repeat(rows, 1)
    w = torch.ones_like(ids, dtype=torch.float32)
    cfg = NS(quant_dtype=torch.float8_e4m3fn, per_act_token_quant=True,
             per_out_ch_quant=True, block_shape=None, a1_scale=None, is_scale_swizzled=False)
    sent = ht.prepare_async(x, w, ids, 256, None, False, cfg)
    assert sent["defer_input_quant"] and sent["rank_topk_ids"] is ids
    q, s = sent["tokens"], sent["token_scales"]
    assert q.shape == x.shape and s.shape == (rows, 1)
    if rows:
        expected, scale = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
        assert torch.equal(s, scale)
    with pytest.raises(ChannelFP8PrepareError):
        ht.prepare_async(x, w, ids, 272, None, False, cfg)

@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_flash_decode_dp8_transport():
    """Run this case alone with torchrun --standalone --nproc-per-node=8 -m pytest."""
    import os
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    if (os.getenv("LOCAL_WORLD_SIZE") != "8" or os.getenv("WORLD_SIZE") != "8"
            or not torch.version.hip or torch.cuda.device_count() != 8):
        pytest.skip("Requires a dedicated single-node torchrun with eight HCUs")
    import deep_ep
    from hcu_vllm_das.moe.channel_fp8_prepare import HcuChannelFP8HTPrepareAndFinalize
    from hcu_vllm_das.moe.dsv4_auto import _FlashDecodeHT, _use_ll

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(minutes=3))
    buf = None
    try:
        rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(1024, 4096, 8, 256)
        buf = deep_ep.Buffer(dist.group.WORLD, num_nvl_bytes=1 << 30, num_rdma_bytes=rdma,
                             low_latency_mode=True, num_qps_per_rank=32, explicitly_destroy=True)
        moe = NS(max_num_tokens=1024, hidden_dim=4096, num_experts=256, experts_per_token=6)
        cfg = NS(quant_dtype=torch.float8_e4m3fn, per_act_token_quant=True,
                 per_out_ch_quant=True, block_shape=None, a1_scale=None,
                 is_scale_swizzled=False, is_block_quantized=False)

        def context(peak):
            sizes = torch.tensor([peak, 1, 6, 7, 8, 32, 64, 0], dtype=torch.int32, device="cpu")
            return NS(dp_metadata=NS(num_tokens_across_dp_cpu=sizes), ubatch_slices=None,
                      additional_kwargs={}, cudagraph_runtime_mode=None)

        def inputs(rows):
            x = torch.randn(rows, 4096, dtype=torch.bfloat16, device="cuda")
            # One expert per destination rank, so identity experts need no local reduction.
            row = torch.arange(rows, device="cuda")[:, None]
            ids = (row + rank + 32 * torch.arange(6, device="cuda")) % 256
            return x, ids, torch.ones_like(ids, dtype=torch.float32)

        x, ids, weights = inputs(int(context(1024).dp_metadata.num_tokens_across_dp_cpu[rank]))

        def ll_round_trip():
            use_ll = _use_ll(context(1024), buf, moe)
            assert use_ll
            (q, scale), _, handle, _, recv = buf.low_latency_dispatch(
                x, ids, weights, 1024, 256, quant_type=2, quant_group_size=0,
                fp8_round_scale=False, return_recv_hook=True)
            recv()
            values = q.to(torch.bfloat16) * scale.view(*q.shape[:2], 1).to(torch.bfloat16)
            out, _, finish = buf.low_latency_combine(values, ids, weights, handle,
                                                      return_recv_hook=True)
            finish()
            return out

        # Warm and capture on a side stream. Replay must clean the same buffer
        # after HT and read the new input rather than returning the warmup data.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = ll_round_trip().clone()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replayed = ll_round_trip()

        ctx = context(1025)
        use_ll = _use_ll(ctx, buf, moe)
        assert not use_ll
        ht_x, ht_ids, ht_weights = inputs(int(ctx.dp_metadata.num_tokens_across_dp_cpu[rank]))

        def ht_round_trip(factory):
            ht = factory(buf, 8, 8, rank * 32)
            receive = ht.prepare_async(ht_x, ht_weights, ht_ids, 256, None, False, cfg)
            q, scale, _, received_ids, _ = receive()
            values = (q.float() * scale).to(torch.bfloat16)
            out, _, _ = buf.combine(x=values, handle=ht.handles[0],
                                    config=ht._get_combine_config())
            return q.view(torch.uint8).clone(), scale.clone(), received_ids.clone(), out.clone()

        reference = ht_round_trip(HcuChannelFP8HTPrepareAndFinalize)
        actual = ht_round_trip(_FlashDecodeHT)
        x.neg_()
        graph.replay()
        torch.cuda.synchronize()
        for result, baseline in zip(actual, reference):
            torch.testing.assert_close(result, baseline, rtol=0, atol=0)
        torch.testing.assert_close(replayed, -expected, rtol=0, atol=0)
        torch.testing.assert_close(expected.float(), -6 * x.float(), rtol=0.1, atol=0.05)
    finally:
        if buf is not None:
            buf.destroy()
        dist.destroy_process_group()
