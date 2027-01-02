# SPDX-License-Identifier: Apache-2.0
"""Packed channel INT4 is expanded once without rescaling or requantization."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import channel_w4a8 as provider


def test_deepep_mixed_int8_admission(monkeypatch):
    from hcu_vllm_das import environment

    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    monkeypatch.setattr(environment, "optional_custom_ops_allowed", lambda: True)
    parallel = SimpleNamespace(use_ep=True, all2all_backend="deepep_high_throughput")
    moe = SimpleNamespace(moe_parallel_config=parallel)
    scheme = {
        "format": "int-quantized",
        "weights": dict(type="int", strategy="channel", num_bits=8),
        "input_activations": dict(type="int", strategy="token", num_bits=8, dynamic=True),
    }
    eligible = provider._deep_ep_int8
    assert eligible(scheme, moe)
    for other in (None, {}, dict(scheme, format="pack-quantized"),
                  dict(scheme, weights=dict(scheme["weights"], num_bits=4)),
                  dict(scheme, weights=dict(scheme["weights"], type="float")),
                  dict(scheme, input_activations=dict(scheme["input_activations"], symmetric=False))):
        assert not eligible(other, moe)
    parallel.all2all_backend = "allgather_reducescatter"
    assert not eligible(scheme, moe)
    parallel.all2all_backend = "deepep_high_throughput"
    parallel.use_ep = False
    assert not eligible(scheme, moe)
    parallel.use_ep = True
    monkeypatch.setattr(environment, "optional_custom_ops_allowed", lambda: False)
    assert not eligible(scheme, moe)


def test_int8_reduction_runs_after_upstream_load(monkeypatch):
    from vllm import config

    cfg = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=1))
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    parallel = SimpleNamespace(use_ep=True, all2all_backend="deepep_high_throughput")
    moe = SimpleNamespace(moe_parallel_config=parallel, skip_final_all_reduce=True)

    def init(self, weight, activation, config, prefix):
        self.moe = config
        self.int8_backend = None

    def load(self, layer):
        assert self.moe.skip_final_all_reduce
        self.moe_kernel = SimpleNamespace(output_is_reduced=lambda: layer.reduced)

    core = provider.CompressedTensorsW8A8Int8MoEMethod
    monkeypatch.setattr(core, "__init__", init)
    monkeypatch.setattr(core, "process_weights_after_loading", load)
    method = provider.DeepEPChannelInt8Method(None, None, moe, "draft")
    method.process_weights_after_loading(SimpleNamespace(reduced=False))
    assert moe.skip_final_all_reduce
    method.process_weights_after_loading(SimpleNamespace(reduced=True))
    assert not moe.skip_final_all_reduce


@pytest.mark.parametrize("owned,capturing", [(True, True), (True, False), (False, True)])
def test_int8_ht_only_breaks_owned_piecewise_capture(monkeypatch, owned, capturing):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from hcu_vllm_das import dsv4_breakable

    method = object.__new__(provider.DeepEPChannelInt8Method)
    method._pcp_ht_break = owned
    method.moe_kernel = object()
    layer = SimpleNamespace(w13_weight=object(), w2_weight=object(), activation="silu",
                            global_num_experts=256, expert_map=object(),
                            apply_router_weight_on_input=False)
    x, weights, ids, shared, shared_x = (object() for _ in range(5))
    monkeypatch.setattr(BreakableCUDAGraphCapture, "is_active", lambda: capturing)
    core = provider.CompressedTensorsW8A8Int8MoEMethod
    monkeypatch.setattr(core, "apply", lambda *args: ("core", args))

    def capture(*args, **kwargs):
        assert args == (method.moe_kernel, x, layer.w13_weight, layer.w2_weight)
        assert kwargs == dict(topk_weights=weights, topk_ids=ids, activation="silu",
                              global_num_experts=256, expert_map=layer.expert_map,
                              apply_router_weight_on_input=False, shared_experts=shared,
                              shared_experts_input=shared_x)
        return "capture"

    monkeypatch.setattr(dsv4_breakable, "apply_ht_capture", capture)
    args = (layer, x, weights, ids, shared, shared_x)
    result = method.apply(*args)
    assert result == ("capture" if owned and capturing else ("core", (method, *args)))


def test_ht_keeps_core_experts_and_quantizes_after_dispatch(monkeypatch):
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from hcu_vllm_das.moe import ct_w4a8_prepare as ht

    buffer, experts = object(), object()
    native = ht.DeepEPHTPrepareAndFinalize(buffer, 8, 1, 16)
    core = SimpleNamespace(prepare_finalize=native, fused_experts=experts)
    monkeypatch.setattr(mk, "FusedMoEKernel", lambda p, e: SimpleNamespace(
        prepare_finalize=p, fused_experts=e))
    kernel = provider._token_quantized_ht(core)
    assert kernel.fused_experts is experts and core.prepare_finalize is native
    assert provider._token_quantized_ht(kernel) is kernel
    pf = kernel.prepare_finalize
    assert isinstance(pf, ht.HcuCTHTPrepareAndFinalize)
    assert pf.buffer is buffer and pf.num_dispatchers() == 8
    assert pf.dp_size == 1 and pf.rank_expert_offset == 16
    x = torch.ones(3, 64, dtype=torch.bfloat16)

    def dispatch(self, *args, **kwargs):
        assert kwargs["defer_input_quant"] is True
        return lambda: (x, None, None, None, None)

    def quantize(value, scale, **kwargs):
        assert value is x and scale is None and kwargs["per_act_token_quant"]
        return x.to(torch.int8), torch.ones(3, 1)

    monkeypatch.setattr(ht.DeepEPHTPrepareAndFinalize, "prepare_async", dispatch)
    monkeypatch.setattr(ht, "moe_kernel_quantize_input", quantize)
    quant = SimpleNamespace(quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None)
    q, scale, *_ = pf.prepare_async(x, None, None, 64, None, False, quant)()
    assert q.dtype == torch.int8 and scale.dtype == torch.float32 and scale.shape == (3, 1)


def test_signed_codes_and_expert_order():
    # Low nibble first, CT unsigned storage offset 8, including both extremes.
    packed = torch.tensor([[[0x76543210, -0x01234568]], [[-1, 0]]], dtype=torch.int32)
    expected = torch.tensor(
        [[list(range(-8, 8))], [[7] * 8 + [-8] * 8]], dtype=torch.int8,
    )
    assert torch.equal(provider.expand_codes(packed), expected)
    with pytest.raises(ValueError):
        provider.expand_codes(packed.float())


@pytest.mark.parametrize("hidden,width", [(2048, 128), (768, 64), (512, 256)])
def test_expanded_int4_uses_ct_word_alignment(monkeypatch, hidden, width):
    method = object.__new__(provider.ChannelW4A8Method)
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=True)
    layer = torch.nn.Module()
    method.create_weights(layer, 1, hidden, width, torch.bfloat16,
                          weight_loader=lambda p, value: p.copy_(value))
    for weight in (layer.w13_weight_packed, layer.w2_weight_packed):
        weight.weight_loader(weight, torch.full_like(weight, 0x76543210))
    scales = (layer.w13_weight_scale, layer.w2_weight_scale)
    called = []
    monkeypatch.setattr(provider.CompressedTensorsW8A8Int8MoEMethod,
                        "process_weights_after_loading", lambda self, obj: called.append(obj))
    method.process_weights_after_loading(layer)
    assert called == [layer]
    assert layer.w13_weight_scale is scales[0] and layer.w2_weight_scale is scales[1]
    assert layer.w13_weight.shape == (1, 2 * width, hidden)
    assert layer.w2_weight.shape == (1, hidden, width)
    for weight in (layer.w13_weight, layer.w2_weight):
        assert weight.dtype == torch.int8
        words = weight.reshape(-1, 8)
        assert torch.equal(words, torch.arange(-8, 0, dtype=torch.int8).expand_as(words))
    with pytest.raises(RuntimeError, match="already converted"):
        method.process_weights_after_loading(layer)


def test_int8_batched_only_after_core_declines(monkeypatch):
    from hcu_vllm_das.quantization import ct_int8_ll as ll

    scheme = dict(weights="w", input_activations="x")
    parallel = SimpleNamespace(all2all_backend="deepep_low_latency")
    moe = SimpleNamespace(moe_backend="auto", moe_parallel_config=parallel)
    monkeypatch.setattr(ll, "MaskedChannelInt8Method", lambda *args: ("local", *args))
    monkeypatch.setattr(provider, "DeepEPChannelInt8Method", lambda *args: ("core", *args))
    assert provider._int8_method(scheme, moe, "layer") == ("core", "w", "x", moe, "layer")

    def decline(*args):
        raise NotImplementedError("No Int8 MoE backend supports the deployment configuration")

    monkeypatch.setattr(provider, "DeepEPChannelInt8Method", decline)
    assert provider._int8_method(scheme, moe, "layer") == ("local", "w", "x", moe)
    for backend, mode in (("auto", "deepep_high_throughput"), ("triton", "deepep_low_latency")):
        moe.moe_backend, parallel.all2all_backend = backend, mode
        with pytest.raises(NotImplementedError, match="No Int8"):
            provider._int8_method(scheme, moe, "layer")

    def unrelated(*args):
        raise NotImplementedError("unrelated")

    moe.moe_backend = "auto"
    monkeypatch.setattr(provider, "DeepEPChannelInt8Method", unrelated)
    with pytest.raises(NotImplementedError, match="unrelated"):
        provider._int8_method(scheme, moe, "layer")


def test_int8_masked_provider_contract(monkeypatch):
    import sys
    from hcu_vllm_das.quantization import ct_int8_ll as ll

    weight = torch.ones(3, 128, 64, dtype=torch.int8)
    scale = torch.ones(3, 128, 1)
    pack = lambda w: w.view(3, 4, 32, 64)
    packed = ll._pack(weight, scale, pack)
    with pytest.raises(ValueError, match="storage"):
        ll._pack(weight, scale, lambda w: w.float())
    with pytest.raises(ValueError, match="aligned"):
        ll._pack(weight, scale.half(), pack)
    with pytest.raises(ValueError, match="aligned"):
        ll._pack(weight.int(), scale, pack)
    calls = []
    dg = SimpleNamespace(pack_i8_masked_weight=pack)
    monkeypatch.setitem(sys.modules, "deepgemm", dg)
    activation = SimpleNamespace(fuse_silu_mul_quant_ep=lambda x: x)
    monkeypatch.setitem(sys.modules, "lightop", SimpleNamespace(activation=activation))
    with pytest.raises(RuntimeError, match="masked INT8"):
        ll._masked_ops()
    dg.m_grouped_i8_gemm_nt_masked = lambda *args: calls.append(args)
    counts = torch.tensor([0, 1, 12], dtype=torch.int32)
    x, sx = torch.ones(3, 16, 64, dtype=torch.int8), torch.ones(3, 16, 1)
    out = torch.empty(3, 16, 128, dtype=torch.bfloat16)
    ll._masked_ops().gemm_masked((x, sx), (packed, scale), out, counts, 16)
    (a, b, y, rows, hint), = calls
    assert y is out and rows is counts and hint == 16
    assert a[0] is x and a[1].shape == (3, 16) and a[1].data_ptr() == sx.data_ptr()
    assert b[0] is packed and b[1].shape == (3, 128) and b[1].data_ptr() == scale.data_ptr()


@pytest.mark.parametrize("kind,bits", [("int", 8), ("float", 8), ("float", 4)])
def test_other_formats_remain_upstream(monkeypatch, kind, bits):
    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    group = {
        "weights": {"type": kind, "num_bits": bits, "strategy": "channel"},
        "input_activations": {"type": "int", "num_bits": 8, "strategy": "token", "dynamic": True},
    }
    cfg = {"quant_method": "compressed-tensors", "format": "pack-quantized",
           "config_groups": {"experts": group}}
    override = provider.ChannelW4A8Config.override_quantization_method
    assert override(cfg, None, SimpleNamespace()) is None
    group["weights"].update(type="int", num_bits=4)
    assert override(cfg, "awq", SimpleNamespace()) is None
    for model in ("hy_v4", "deepseek_v41"):
        assert override(cfg, None, SimpleNamespace(model_type=model)) is None


@pytest.mark.parametrize("backend", ["auto", "aiter", "deep_gemm"])
def test_public_moe_backend_owns_packing(monkeypatch, backend):
    from hcu_vllm_das.quantization import ct_w4a8

    scheme = {"weights": object(), "input_activations": object()}
    moe = SimpleNamespace(moe_backend=backend)
    monkeypatch.setattr(ct_w4a8, "make_packed_method", lambda *args: ("packed", *args))
    monkeypatch.setattr(provider, "ChannelW4A8Method", lambda *args: ("int8", *args))
    method = provider.channel_moe_method(scheme, moe, "model.mlp.experts")
    if backend == "deep_gemm":
        assert method == ("packed", scheme, moe)
    else:
        assert method == ("int8", scheme["weights"], scheme["input_activations"],
                          moe, "model.mlp.experts")


def test_packed_topology_error_is_not_silently_widened(monkeypatch):
    from hcu_vllm_das.quantization import ct_w4a8

    def unsupported(config, moe):
        raise ValueError("unsupported topology")

    monkeypatch.setattr(ct_w4a8, "get_current_vllm_config", object)
    monkeypatch.setattr(ct_w4a8, "validate_topology", unsupported)
    with pytest.raises(ValueError, match="unsupported topology"):
        provider.channel_moe_method({}, SimpleNamespace(moe_backend="deep_gemm"), "")


@pytest.mark.parametrize("alias", [None, "language_model.lm_head"])
@pytest.mark.parametrize("ignore", [False, True])
def test_ct_output_head_mapping(alias, ignore):
    from vllm.model_executor.models.utils import WeightsMapper

    config = object.__new__(provider.ChannelW4A8Config)
    config.target_scheme_map = {"Linear": "shared", "lm_head": "int8"}
    config.ignore = ["lm_head"] if ignore else []
    config.kv_cache_scheme = None
    mapper = WeightsMapper(orig_to_new_prefix={"lm_head": alias} if alias else {})
    config.apply_vllm_mapper(mapper)
    expected = {"Linear": "shared", "lm_head": "int8"}
    if alias:
        expected[alias] = "int8"
    assert config.target_scheme_map == expected
    assert config.ignore == (["lm_head", alias] if ignore and alias else
                             ["lm_head"] if ignore else [])


def test_ct_head_explicit_wrapped_scheme_has_priority():
    from vllm.model_executor.models.utils import WeightsMapper

    config = object.__new__(provider.ChannelW4A8Config)
    config.target_scheme_map = {"lm_head": "int8", "language_model.lm_head": "bf16"}
    config.ignore = []
    config.kv_cache_scheme = None
    config.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix={
        "lm_head": "language_model.lm_head",
    }))
    assert config.target_scheme_map["language_model.lm_head"] == "bf16"


@pytest.mark.parametrize("custom_ops", [True, False])
@pytest.mark.parametrize("has_linear", [True, False])
@pytest.mark.parametrize("variant", [
    "decoder", "exact", "inherited", "plain", "partial", "mixed", "ignored", "ignored-alias", "native",
    "shared-exact", "shared-regex", "shared-class", "multi",
])
def test_single_mtp_decoder_uses_core_ct_rules(monkeypatch, variant, has_linear, custom_ops):
    from hcu_vllm_das import environment

    monkeypatch.setattr(environment, "optional_custom_ops_allowed", lambda: custom_ops)
    quant = object.__new__(provider.ChannelW4A8Config)
    packed = {
        "format": "pack-quantized",
        "weights": {"type": "int", "num_bits": 4, "strategy": "channel"},
        "input_activations": {"type": "int", "num_bits": 8, "strategy": "token", "dynamic": True},
    }
    native = {"format": "int-quantized", "weights": {"type": "int", "num_bits": 8}}
    quant.target_scheme_map = {"Linear": native} if has_linear else {}
    quant.ignore = []
    quant.packed_modules_mapping = {}
    prefix = "model.layers.78.mlp.experts"
    if variant in ("exact", "mixed"):
        for expert in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"model.decoder.mlp.experts.{expert}.{proj}"
                quant.target_scheme_map[key] = packed
        if variant == "mixed":
            quant.target_scheme_map["model.decoder.mlp.experts.1.down_proj"] = native
    elif variant != "plain":
        rule = r"re:^model\.decoder\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"
        if variant == "partial":
            rule = rule.replace(r"\d+", "0")
        quant.target_scheme_map[rule] = packed
    if variant == "ignored":
        quant.ignore = [prefix + ".1.down_proj"]
    if variant == "ignored-alias":
        quant.ignore = ["model.decoder.mlp.experts.1.down_proj"]
    if variant == "native":
        quant.target_scheme_map[prefix + ".1.up_proj"] = dict(native)
    if variant == "shared-exact":
        quant.target_scheme_map[prefix + ".1.up_proj"] = native
    if variant == "shared-regex":
        quant.target_scheme_map[r"re:^model\.layers\.78\.mlp\.experts\.1\.down_proj$"] = native
    if variant == "shared-class":
        quant.target_scheme_map["RoutedExperts"] = native
    if variant == "inherited":
        quant._add_fused_moe_to_target_scheme_map()
    before = dict(quant.target_scheme_map)
    hf = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=2 if variant == "multi" else 1)
    cfg = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf), quant_config=quant)
    draft = provider.single_decoder_config(cfg)
    if variant == "multi":
        assert draft is cfg
        return
    assert draft is not cfg
    assert not hasattr(quant, "_draft_index")
    monkeypatch.setattr(provider, "RoutedExperts", type("RoutedExperts", (), {}))
    layer = provider.RoutedExperts()
    layer.moe_config = SimpleNamespace(num_logical_experts=2)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    draft.quant_config._add_fused_moe_to_target_scheme_map()
    assert quant.target_scheme_map == before
    resolve = draft.quant_config._draft_expert_scheme
    expected = packed if variant in ("decoder", "exact", "inherited") else None
    assert resolve(layer, prefix) == expected
    assert resolve(layer, prefix.replace("78", "77")) is None
    # Exercise the actual CT method selection before constructing a device kernel.
    monkeypatch.setattr(provider, "channel_moe_method", lambda scheme, moe, name: scheme)
    monkeypatch.setattr(provider.CompressedTensorsConfig, "get_quant_method", lambda *args: None)
    assert draft.quant_config.get_quant_method(layer, prefix) == expected
    assert quant.target_scheme_map == before


@pytest.mark.parametrize("has_linear", [False, True])
@pytest.mark.parametrize("projections, rule", [
    (("gate_proj", "up_proj", "down_proj"), "exact"),
    (("gate_proj", "up_proj", "down_proj"), "regex-ignore"),
    (("gate_proj", "up_proj", "down_proj"), "mixed"),
    (("gate_proj", "up_proj", "down_proj"), "fused"),
    (("gate_proj", "up_proj", "down_proj"), "single-target"),
    (("gate_proj", "up_proj", "down_proj"), "single-ignore"),
    (("gate_proj", "up_proj", "down_proj"), "other-shard"),
    (("gate_proj", "up_proj", "down_proj"), "other-layer"),
    (("w1", "w3", "w2"), "regex"),
    (("w1", "w3", "w2"), "ignore"),
    (("gate", "up", "down"), "unfused"),
])
def test_single_mtp_decoder_preserves_stacked_rules(monkeypatch, projections, rule, has_linear):
    monkeypatch.setattr(provider, "RoutedExperts", type("RoutedExperts", (), {}))
    layer = provider.RoutedExperts()
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = projections
    layer.moe_config = SimpleNamespace(num_logical_experts=2)
    prefix = "model.layers.78.mlp.experts"
    quant = object.__new__(provider.ChannelW4A8Config)
    quant._draft_index = 78
    quant.ignore = []
    quant.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    native = {"format": "int-quantized", "weights": {"type": "int", "num_bits": 8}}
    packed = dict(format="pack-quantized", weights=dict(type="int", strategy="channel", num_bits=4),
                  input_activations=dict(type="int", strategy="token", num_bits=8, dynamic=True))
    targets = quant.target_scheme_map = {r"re:^model\.decoder\.mlp\.experts\.\d+\.\w+$": packed}
    if has_linear:
        targets["Linear"] = native
    if rule == "exact":
        targets[prefix + ".gate_up_proj"] = targets[prefix + ".down_proj"] = native
    elif rule == "regex-ignore":
        quant.ignore = [r"re:^model\.layers\.78\.mlp\.experts\.down_proj$"]
    elif rule == "mixed":
        targets[prefix + ".gate_up_proj"] = packed
        targets[prefix + ".down_proj"] = native
    elif rule == "fused":
        targets[prefix + ".gate_proj"] = targets[prefix + ".up_proj"] = native
    elif rule == "single-target":
        targets[prefix + ".gate_proj"] = native
    elif rule == "single-ignore":
        quant.ignore = [r"re:^model\.layers\.78\.mlp\.experts\.up_proj$"]
    elif rule == "other-shard":
        targets["model.layers.77.mlp.experts.gate_proj"] = native
        quant.ignore = ["model.layers.77.mlp.experts.up_proj"]
    elif rule == "other-layer":
        targets["model.layers.77.mlp.experts.gate_up_proj"] = native
    elif rule == "regex":
        targets[r"re:^model\.layers\.78\.mlp\.experts\.w13$"] = native
    elif rule == "ignore":
        quant.ignore = [prefix + ".w2"]
    elif rule == "unfused":
        targets[prefix + ".up"] = native

    # A partial native rule must never be replaced by the decoder alias.
    monkeypatch.setattr(provider.CompressedTensorsConfig, "get_quant_method", lambda *args: "core")
    monkeypatch.setattr(provider, "channel_moe_method", lambda *args: "alias")
    if not has_linear and rule not in ("exact", "other-layer", "other-shard"):
        with pytest.raises(ValueError, match="uniform stacked projections"):
            quant.get_quant_method(layer, prefix)
        return
    expected = "alias" if rule in ("other-layer", "other-shard") else "core"
    assert quant.get_quant_method(layer, prefix) == expected


@pytest.mark.parametrize("backend", ["deepep_high_throughput", "deepep_low_latency"])
@pytest.mark.parametrize("variant", [
    "uniform", "alias", "exact", "regex", "ignored", "disabled", "w4", "w4-mixed", "w4-ignored",
])
def test_single_mtp_decoder_checks_all_native_experts(monkeypatch, backend, variant):
    from hcu_vllm_das import environment

    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    monkeypatch.setattr(environment, "optional_custom_ops_allowed", lambda: variant != "disabled")
    monkeypatch.setattr(provider, "RoutedExperts", type("RoutedExperts", (), {}))
    layer = provider.RoutedExperts()
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = (
        "gate_proj", "up_proj", "down_proj")
    layer.moe_config = SimpleNamespace(num_logical_experts=2, moe_parallel_config=SimpleNamespace(
        use_ep=True, all2all_backend=backend))
    activation = dict(type="int", strategy="token", num_bits=8, dynamic=True)
    native = dict(format="int-quantized", weights=dict(type="int", strategy="channel", num_bits=8),
                  input_activations=activation)
    packed = dict(format="pack-quantized", weights=dict(type="int", strategy="channel", num_bits=4),
                  input_activations=activation)
    prefix = "model.layers.78.mlp.experts"
    quant = object.__new__(provider.ChannelW4A8Config)
    quant.target_scheme_map = {"Linear": native}
    quant.ignore = []
    quant.packed_modules_mapping = {}
    quant._draft_index = 78
    if variant.startswith("w4"):
        quant.target_scheme_map["Linear"] = packed
        if variant == "w4-mixed":
            quant.target_scheme_map[prefix + ".1.down_proj"] = native
        if variant == "w4-ignored":
            quant.ignore.append(prefix + ".1.up_proj")
    elif variant == "alias":
        quant.target_scheme_map[r"re:^model\.decoder\.mlp\.experts\.\d+\..+$"] = packed
    elif variant == "exact":
        quant.target_scheme_map[prefix + ".1.down_proj"] = packed
    elif variant == "regex":
        quant.target_scheme_map[r"re:^model\.layers\.78\.mlp\.experts\.1\.gate_proj$"] = packed
    elif variant == "ignored":
        quant.ignore.append(prefix + ".1.up_proj")

    monkeypatch.setattr(provider, "_int8_method", lambda *args: "int8")
    monkeypatch.setattr(provider, "channel_moe_method", lambda *args: "packed")
    monkeypatch.setattr(provider.CompressedTensorsConfig, "get_quant_method", lambda *args: "core")
    if variant in ("exact", "regex", "ignored", "w4-mixed", "w4-ignored"):
        kind = "MTP W4A8" if variant.startswith("w4") else "DeepEP INT8"
        with pytest.raises(ValueError, match=f"{kind}.*expert 1"):
            quant.get_quant_method(layer, prefix)
    else:
        expected = {"uniform": "int8", "alias": "packed", "disabled": "core", "w4": "packed"}
        assert quant.get_quant_method(layer, prefix) == expected[variant]


@pytest.mark.parametrize("backend", [
    "deepep_high_throughput", "deepep_low_latency", "allgather_reducescatter", "tp-aiter",
    "tp-aiter-packed",
])
@pytest.mark.parametrize("linear_bits", [8, 4, None])
@pytest.mark.parametrize("rule, expected", [
    ("alias", "w4"), ("ignore", "bf16"), ("packed", "w4"), ("int8", "int8"),
    ("mixed", "error"), ("partial-ignore", "error"), ("split", "w4"),
    ("mixed-shards", "error"), ("mixed-up-w4", "error"), ("partial-shard", "error"),
    ("explicit-class", "int8"), ("numbered", "int8"), ("numbered-w4", "w4"),
    ("stacked-w4-expert1", "w4"), ("stacked-w4-expert0", "w4"),
    ("stacked-w4-one-proj", "w4"), ("stacked-int8-down-w4", "error"),
    ("stacked-w4-ignore", "error"), ("stacked-int8-ignore", "error"),
    ("stacked-int8-first-proj", "int8"), ("explicit-class-shard", "int8"),
    ("numbered-only-mixed", "error"), ("numbered-only-ignore", "error"),
])
def test_deepep_respects_stacked_expert_rules(monkeypatch, backend, linear_bits, rule, expected):
    from replay_dsv41_int8_linear import ct_description
    from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
    from vllm.platforms import current_platform
    from hcu_vllm_das import environment

    prefix = "model.layers.78.mlp.experts"
    gate, down = prefix + ".gate_up_proj", prefix + ".down_proj"
    raw = ct_description()
    groups = raw["config_groups"]
    int8 = groups["linear"]
    packed = groups["draft"] = dict(
        int8, format="pack-quantized", weights=dict(int8["weights"], num_bits=4),
        targets=[r"re:^model\.decoder\.mlp\.experts\.\d+\.(gate|up|down)_proj$"])
    if linear_bits != 8:
        int8["targets"].remove("Linear")
    if linear_bits == 4:
        packed["targets"].append("Linear")
    if rule == "ignore":
        raw["ignore"] = [gate, down]
    elif rule == "partial-ignore":
        raw["ignore"] = [down]
    elif rule == "int8":
        int8["targets"].extend([gate, down])
    elif rule == "mixed":
        packed["targets"].append(gate)
        int8["targets"].append(down)
    elif rule == "mixed-up-w4":
        int8["targets"].extend([prefix + ".gate_proj", down])
        packed["targets"].append(prefix + ".up_proj")
    elif rule == "numbered-w4":
        packed["targets"].append(r"re:^model\.layers\.78\.mlp\.experts\.\d+\..+$")
    elif rule == "explicit-class-shard":
        int8["targets"].append("RoutedExperts")
        raw["ignore"] = [prefix + ".up_proj"]
    elif rule.startswith("numbered-only-"):
        packed["targets"].extend(f"{prefix}.0.{proj}_proj" for proj in ("gate", "up", "down"))
        packed["targets"].extend([prefix + ".1.gate_proj", prefix + ".1.up_proj"])
        if rule.endswith("-ignore"):
            raw["ignore"] = [prefix + ".1.down_proj"]
        else:
            int8["targets"].append(prefix + ".1.down_proj")
    elif rule.startswith("stacked-"):
        # A numbered rule overrides only its matching projections. The other
        # weights still inherit the stacked group, even with a Linear default.
        group = packed if rule.startswith("stacked-w4-") else int8
        group["targets"].extend([gate, down])
        if rule == "stacked-int8-first-proj":
            int8["targets"].append(prefix + ".0.up_proj")
        elif rule.endswith("-ignore"):
            raw["ignore"] = [prefix + ".1.up_proj"]
        elif rule.endswith(("-expert0", "-expert1")):
            packed["targets"].extend(f"{prefix}.{rule[-1]}.{proj}_proj"
                                     for proj in ("gate", "up", "down"))
        else:
            packed["targets"].append(prefix + ".1.down_proj")
    elif rule in ("split", "mixed-shards", "partial-shard"):
        packed["targets"].extend([prefix + ".gate_proj", down])
        if rule != "partial-shard":
            group = packed if rule == "split" else int8
            group["targets"].append(prefix + ".up_proj")
    elif rule != "alias":
        packed["targets"].extend([r"re:^model\.layers\.78\.mlp\.experts\.gate_up_proj$", down])
        if rule == "explicit-class":
            int8["targets"].append("RoutedExperts")
        if rule == "numbered":
            int8["targets"].append(r"re:^model\.layers\.78\.mlp\.experts\.\d+\..+$")
    if not int8["targets"]:
        del groups["linear"]

    # Keep Core CT matching and actual parameter registration on CPU. Only
    # backend discovery and the live engine configuration need substitutes.
    monkeypatch.setattr(provider, "_is_hcu", lambda: True)
    monkeypatch.setattr(environment, "optional_custom_ops_allowed", lambda: True)
    core_int8 = provider.CompressedTensorsW8A8Int8MoEMethod
    tp_only = backend in ("tp-aiter", "tp-aiter-packed")
    packed_tp = backend == "tp-aiter-packed"
    w4_method = provider.ChannelW4A8Method
    if packed_tp:
        from hcu_vllm_das.models.hy_v4_flash import w4a8
        from hcu_vllm_das.quantization import ct_aiter_tp

        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
        monkeypatch.setattr(ct_aiter_tp, "_device_architecture", lambda: "gfx936")
        w4_method = ct_aiter_tp.CTTPAiterW4A8Method
        if rule == "alias":
            packed["targets"].append(r"re:^model\.layers\.0\.mlp\.experts\.\d+\.(gate|up|down)_proj$")
    selected = []

    def select_backend(*, config, **kwargs):
        selected.append((config.moe_backend, config.moe_parallel_config.use_ep))
        return None, None

    # Core probes FP8 capability before its native INT8 allgather method.
    monkeypatch.setattr(current_platform, "get_device_capability", lambda: None)
    monkeypatch.setattr(core_int8.__module__ + ".select_int8_moe_backend", select_backend)
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: None)
    monkeypatch.setattr(UnquantizedFusedMoEMethod, "__init__",
                        lambda self, moe: setattr(self, "moe", moe))
    quant = provider.ChannelW4A8Config.from_config(raw)
    quant.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    hf = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=1)
    cfg = SimpleNamespace(quant_config=quant, model_config=SimpleNamespace(hf_config=hf))
    if packed_tp:
        cfg.load_config = SimpleNamespace(load_format="auto")
        cfg.offload_config = None
        cfg.compilation_config = SimpleNamespace(
            cudagraph_mode=ct_aiter_tp.CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[1, 4, 16])
        monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: cfg)
        monkeypatch.setattr(ct_aiter_tp, "get_current_vllm_config", lambda: cfg)
        monkeypatch.setattr(w4a8, "get_current_vllm_config", lambda: cfg)
    draft = provider.single_decoder_config(cfg).quant_config

    def check(config, kind, prefix=prefix):
        selected.clear()
        layer = object.__new__(provider.RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.ckpt_gate_proj_name = "gate_proj"
        layer.ckpt_up_proj_name = "up_proj"
        layer.ckpt_down_proj_name = "down_proj"
        layer.moe_config = SimpleNamespace(
            num_logical_experts=2, moe_backend="aiter" if tp_only else "auto", has_bias=False, is_act_and_mul=True,
            hidden_dim_unpadded=512, intermediate_size_per_partition_unpadded=256,
            moe_parallel_config=SimpleNamespace(use_ep=not tp_only, tp_size=8 if tp_only else 1,
                                                all2all_backend="allgather_reducescatter" if tp_only else backend))
        if packed_tp:
            layer.apply_router_weight_on_input = False
            vars(layer.moe_config.moe_parallel_config).update(
                tp_rank=1, ep_size=1, dp_size=1, pcp_size=1, enable_eplb=False)
            vars(layer.moe_config).update(
                tp_size=8, ep_size=1, dp_size=1, pcp_size=1, is_sequence_parallel=False,
                in_dtype=torch.bfloat16, num_experts=2, num_local_experts=2, experts_per_token=1,
                hidden_dim=512, intermediate_size_per_partition=256, max_num_tokens=16,
                activation=SimpleNamespace(value="silu"), is_lora_enabled=False,
                swiglu_alpha=None, swiglu_beta=None)
        if kind == "error":
            with pytest.raises(ValueError, match="uniform|same scheme|multiple"):
                config.get_quant_method(layer, prefix)
            assert not selected
            return
        result = config.get_quant_method(layer, prefix)
        if tp_only:
            uses_int8 = kind == "int8" or (kind == "w4" and not packed_tp)
            assert selected == ([("aiter", False)] if uses_int8 else [])
        int8_method = (core_int8 if tp_only or backend == "allgather_reducescatter"
                       else provider.DeepEPChannelInt8Method)
        assert type(result) is {"w4": w4_method, "int8": int8_method,
                                "bf16": UnquantizedFusedMoEMethod}[kind]
        result.create_weights(layer, 2, 512, 256, torch.bfloat16, weight_loader=layer.weight_loader)
        weights = {"w4": {"_packed": torch.int32, "_shape": torch.int64, "_scale": torch.float32},
                   "int8": {"": torch.int8, "_scale": torch.float32}, "bf16": {"": torch.bfloat16}}
        assert {k: p.dtype for k, p in layer.named_parameters()} == {
            name + suffix: dtype for name in ("w13_weight", "w2_weight")
            for suffix, dtype in weights[kind].items()}

    check(draft, expected)
    assert ("RoutedExperts" in quant.target_scheme_map) == rule.startswith("explicit-class")
    # The target never inherits the single-decoder alias.
    default = {8: "int8", 4: "w4", None: "bf16"}[linear_bits]
    check(quant, default if rule == "alias" else expected)
    if packed_tp and rule == "alias":
        check(quant, "w4", "model.layers.0.mlp.experts")


@pytest.mark.parametrize("backend", ["deepep_high_throughput", "deepep_low_latency", "deepep_auto",
                                     "allgather_reducescatter"])
@pytest.mark.parametrize("tp,ep,reduced,skip", [
    (1, True, True, True), (1, True, False, True), (2, True, True, True),
    (1, False, True, True), (1, True, True, False),
])
def test_deferred_reduction_respects_selected_combine(backend, tp, ep, reduced, skip):
    from hcu_vllm_das.quantization.ct_w4a8_method import _resolve_deferred_reduction

    cfg = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp))
    moe = SimpleNamespace(skip_final_all_reduce=skip, moe_parallel_config=SimpleNamespace(
        use_ep=ep, all2all_backend=backend))
    kernel = SimpleNamespace(output_is_reduced=lambda: reduced)
    for _ in range(2):
        _resolve_deferred_reduction(cfg, moe, kernel)
        assert moe.skip_final_all_reduce == (
            skip and not (tp == 1 and ep and reduced and backend.startswith("deepep_")))


def test_pcp_high_throughput_needs_a_breakable_piecewise_graph():
    from vllm.config import CUDAGraphMode as Mode
    from hcu_vllm_das.quantization.ct_w4a8 import use_pcp_ht_break

    ht = "deepep_high_throughput"
    parallel = SimpleNamespace(prefill_context_parallel_size=8, data_parallel_size=1,
                               use_ubatching=False)
    model = SimpleNamespace(enforce_eager=False, quantization="hcu_channel_w4a8")
    compilation = SimpleNamespace(cudagraph_mode=Mode.PIECEWISE, use_breakable_cudagraph=True)
    config = SimpleNamespace(parallel_config=parallel, model_config=model,
                             compilation_config=compilation)
    assert use_pcp_ht_break(config, ht)
    assert not use_pcp_ht_break(config, "deepep_low_latency")
    for target, name, value in (
        (model, "enforce_eager", True), (model, "quantization", "hcu_dsv41_ct_w4a8"),
        (parallel, "data_parallel_size", 2), (parallel, "prefill_context_parallel_size", 1),
        (parallel, "use_ubatching", True), (compilation, "use_breakable_cudagraph", False),
        (compilation, "cudagraph_mode", Mode.FULL_AND_PIECEWISE),
    ):
        saved = getattr(target, name)
        setattr(target, name, value)
        assert not use_pcp_ht_break(config, ht)
        setattr(target, name, saved)
