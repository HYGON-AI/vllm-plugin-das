"""Exercise the real Core V4/DSpark loaders and expert TP/EP scale slicing."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.models import dsv4_dispatch as candidate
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
    layer.moe_config = SimpleNamespace(
        tp_rank=tp_rank, is_act_and_mul=True, num_experts=8,
        moe_parallel_config=SimpleNamespace(tp_size=tp_size),
    )
    layer.shared_expert_online_loader = None
    local_experts = 8 // ep_size
    start = ep_rank * local_experts
    layer.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=0,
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
    model.config = SimpleNamespace(n_routed_experts=8, n_shared_experts=1, expert_dtype="fp8")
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


@pytest.mark.parametrize("enabled", [True, False])
def test_mtp_only_flattens_channel_int8_h_proj(monkeypatch, enabled):
    from vllm.model_executor.kernels.linear.int8.triton import (
        TritonInt8LinearKernel,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Int8,
    )

    quant = _ct_config()
    original = CompressedTensorsLinearMethod(quant)

    def projection():
        scheme = CompressedTensorsW8A8Int8("channel", False, True)
        kernel = TritonInt8LinearKernel
        scheme.kernel = kernel.__new__(kernel)
        return SimpleNamespace(quant_method=original, scheme=scheme, logical_widths=[6])

    def init(self, **kw):
        torch.nn.Module.__init__(self)
        self.quant_config = kw["vllm_config"].quant_config
        self.model = SimpleNamespace(layers={
            str(i): SimpleNamespace(h_proj=projection(), e_proj=projection())
            for i in (43, 44)
        })

    weight = torch.randn(8, 6)

    def apply(self, layer, x, bias):
        rows, width = x.shape
        assert width == 8 and rows % 4 == 0
        return x @ weight + bias

    monkeypatch.setattr(candidate.core_mtp.DeepSeekV4MTP, "__init__", init)
    monkeypatch.setattr(CompressedTensorsLinearMethod, "apply", apply)
    cfg = SimpleNamespace(quant_config=quant if enabled else None)
    model = candidate.DeepSeekV4MTP(vllm_config=cfg)
    for block in model.model.layers.values():
        assert block.e_proj.quant_method is original
        layer = block.h_proj
        if not enabled:
            assert layer.quant_method is original
            continue
        bias = torch.randn(6)
        for tokens in (0, 1, 5):
            x = torch.randn(tokens, 8, 4).transpose(1, 2)
            out = layer.quant_method.apply(layer, x, bias)
            torch.testing.assert_close(out, x @ weight + bias)
        assert layer.quant_method.quantization_config is quant
        assert (
            type(layer.quant_method).process_weights_after_loading
            is type(original).process_weights_after_loading
        )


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


def _ct_config(strategy="channel", bits=8, kind="int"):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    weights = SimpleNamespace(strategy=strategy, num_bits=bits, type=kind)
    return CompressedTensorsConfig({"Linear": {"weights": weights}}, [], "int-quantized")


@pytest.mark.parametrize("missing", [
    "hcu_adapter.features.dsv4",
    "hcu_adapter.features.dsv4.vllm_channel_int8",
])
def test_missing_int8_bridge_keeps_core_path(monkeypatch, missing):
    from hcu_vllm_das import adapter_api

    def unavailable(name):
        assert name == "hcu_adapter.features.dsv4.vllm_channel_int8"
        raise ModuleNotFoundError(name=missing)

    quant = _ct_config()
    monkeypatch.setattr(adapter_api.importlib, "import_module", unavailable)
    assert not candidate._uses_channel_int8_scales(quant)


def test_int8_bridge_dependency_error_propagates(monkeypatch):
    from hcu_vllm_das import adapter_api

    def broken_bridge(name):
        raise ModuleNotFoundError(name="hcu_adapter.features.dsv4.kernels")

    quant = _ct_config()
    monkeypatch.setattr(adapter_api.importlib, "import_module", broken_bridge)
    with pytest.raises(ModuleNotFoundError) as exc:
        candidate._uses_channel_int8_scales(quant)
    assert exc.value.name == "hcu_adapter.features.dsv4.kernels"


def test_channel_int8_admission():
    assert candidate._uses_channel_int8_scales(_ct_config())
    for other in (None, _ct_config("tensor"), _ct_config(bits=4), _ct_config(kind="float"),
                  SimpleNamespace(get_name=lambda: "compressed-tensors")):
        assert not candidate._uses_channel_int8_scales(other)


@pytest.mark.parametrize("role", ["main", "draft"])
@pytest.mark.parametrize("rows,width", [(4, 4), (2048, 4096)])
def test_channel_int8_grouped_wo_a(role, rows, width, monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.model_executor.kernels import linear as kernels
    from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.models.deepseek_v4.amd.rocm import DeepseekV4ROCMAiterMLAAttention

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(CompressedTensorsConfig, "_check_scheme_supported", lambda *a, **kw: True)
    monkeypatch.setattr(TritonInt8LinearKernel, "is_supported", lambda *a, **kw: (True, None))
    monkeypatch.setattr(kernels, "choose_scaled_mm_linear_kernel", lambda *a, **kw: TritonInt8LinearKernel)
    quant = CompressedTensorsConfig.from_config({
        "quant_method": "compressed-tensors", "format": "int-quantized", "ignore": [],
        "config_groups": {"linear": {
            "targets": ["Linear"],
            "weights": dict(num_bits=8, type="int", symmetric=True, dynamic=False, strategy="channel"),
            "input_activations": dict(num_bits=8, type="int", symmetric=True, dynamic=True, strategy="token"),
        }},
    })
    wo_a = ColumnParallelLinear(width, rows, bias=False, disable_tp=True,
                                quant_config=quant, prefix="model.layers.0.attn.wo_a")
    model, _ = tiny(role)
    block = model.layers[0] if role == "main" else model.model.layers[0]
    block.attn = torch.nn.Module()
    block.attn.wo_a = wo_a
    candidate._bind_grouped_wo_a(model)
    prefix = "layers.0.attn.wo_a" if role == "main" else "mtp.0.attn.wo_a"
    suffix = ".weight_scale_inv" if role == "main" else ".scale"
    weight = torch.arange(rows * width, dtype=torch.int8).view(rows, width)
    scale = torch.tensor([1., 2., 3., 1.]).repeat(rows // 4).view(rows, 1) / 8
    model.load_weights(iter([(prefix + ".weight", weight), (prefix + suffix, scale)]))
    wo_a.quant_method.process_weights_after_loading(wo_a)
    torch.testing.assert_close(wo_a.weight, weight)
    torch.testing.assert_close(wo_a.weight_scale, scale)

    attn = SimpleNamespace(wo_a=wo_a, wo_b=torch.nn.Identity(), _wo_b_scale=None,
                           _wo_a_fp8_weight=None, rotary_emb=None, rope_head_dim=0,
                           n_local_groups=2, o_lora_rank=rows // 2)
    reference = (weight.float() * scale).bfloat16().view(2, rows // 2, width)
    x = torch.zeros(1, 2, width, dtype=torch.bfloat16)
    for col in (0, 1):
        x.zero_()
        x[:, :, col] = 1
        actual = DeepseekV4ROCMAiterMLAAttention._o_proj(attn, x, None)
        expected = torch.einsum("tgk,grk->tgr", x, reference).flatten(1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if col == 0:
            cached = wo_a._dsv4_wo_a_bf16
        else:
            assert wo_a._dsv4_wo_a_bf16 is cached


def test_channel_int8_indexer_scale():
    model, _ = tiny("main")
    model._hcu_channel_scales = candidate._uses_channel_int8_scales(_ct_config())
    block = model.layers[0]
    block.attn = torch.nn.Module()
    block.attn.indexer = torch.nn.Module()
    block.attn.indexer.wq_b = torch.nn.Module()
    scale = torch.nn.Parameter(torch.zeros(4, 1), requires_grad=False)
    block.attn.indexer.wq_b.weight_scale = scale
    name = "layers.0.attn.indexer.wq_b.weight_scale"
    values = torch.arange(4).float().view(-1, 1)
    assert model.load_weights(iter([(name + "_inv", values)])) == {name}
    torch.testing.assert_close(scale, values)
    assert name + "_inv" not in dict(model.named_parameters())


def _mtp_draft(quant, monkeypatch):
    def init(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.quant_config = vllm_config.quant_config
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleDict()

    monkeypatch.setattr(candidate.core_mtp.DeepSeekV4MTP, "__init__", init)
    draft = candidate.DeepSeekV4MTP(vllm_config=SimpleNamespace(quant_config=quant))
    draft.config = SimpleNamespace(num_hidden_layers=4, num_nextn_predict_layers=1,
                                   n_routed_experts=8, model_type="deepseek_v4")
    draft.model.mtp_start_layer_idx = 4
    draft.model.num_mtp_layers = 1
    layer = torch.nn.Module()
    draft.model.layers = torch.nn.ModuleDict({"4": layer})
    layer.mtp_block = torch.nn.Module()
    layer.mtp_block.ffn = torch.nn.Module()
    layer.mtp_block.ffn.use_mega_moe = False
    return draft, layer


def test_channel_int8_mtp_scale(monkeypatch):
    draft, layer = _mtp_draft(_ct_config(), monkeypatch)
    layer.e_proj = torch.nn.Module()
    layer.e_proj.weight_scale = torch.nn.Parameter(torch.zeros(4, 1), requires_grad=False)
    values = torch.arange(4).float().view(-1, 1)
    loaded = draft.load_weights(iter([("mtp.0.e_proj.scale", values)]))
    assert loaded == {"model.layers.4.e_proj.weight_scale"}
    torch.testing.assert_close(layer.e_proj.weight_scale, values)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("provider", ["fp8", "mixed", "native"])
def test_mtp_merged_attention_scales(monkeypatch, provider, reverse):
    from vllm.model_executor import parameter as parameter_owner
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    if provider == "fp8":
        from hcu_vllm_das.quantization.dsv4_channel_fp8 import HcuDSV4ChannelFP8Config as Config
    elif provider == "mixed":
        from hcu_vllm_das.quantization.dsv4_slimquant import HcuDSV4SlimQuantConfig as Config

    quant = None if provider == "native" else Config.__new__(Config)
    draft, layer = _mtp_draft(quant, monkeypatch)
    assert draft._hcu_channel_scales is (provider != "native")
    monkeypatch.setattr(parameter_owner, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter_owner, "get_tensor_model_parallel_world_size", lambda: 1)
    layer.mtp_block.attn = torch.nn.Module()
    linear = MergedColumnParallelLinear(16, [8, 4], bias=False, disable_tp=True)
    layer.mtp_block.attn.fused_wqa_wkv = linear
    scales = parameter_owner.ChannelQuantScaleParameter(
        data=torch.zeros(12, 1), output_dim=0, weight_loader=linear.weight_loader_v2,
    )
    suffix = "weight_scale_inv" if provider == "native" else "weight_scale"
    linear.register_parameter(suffix, scales)
    before = dict(draft.named_parameters())
    values = torch.arange(1, 13).float().view(-1, 1)
    shards = [("mtp.0.attn.wq_a.scale", values[:8]), ("mtp.0.attn.wkv.scale", values[8:])]
    loaded = draft.load_weights(reversed(shards) if reverse else iter(shards))
    assert loaded == {f"model.layers.4.mtp_block.attn.fused_wqa_wkv.{suffix}"}
    torch.testing.assert_close(scales, values)
    assert dict(draft.named_parameters()) == before


@pytest.mark.parametrize("shape", [(1, 4, 16), (7, 4, 16), (0, 4, 16), (3, 16)])
def test_mtp_channel_int8_projection_preserves_streams(shape):
    weight = torch.randn(16, 8)
    bias = torch.randn(8)
    x = torch.randn(*shape[:-1], 32)[..., ::2]

    def project(layer, rows, bias):
        assert rows.ndim == 2 and rows.shape[-1] == 16
        return rows @ weight + bias

    layer = SimpleNamespace(scheme=SimpleNamespace(apply_weights=project))
    method = candidate._MTPChannelInt8Linear(_ct_config())
    torch.testing.assert_close(method.apply(layer, x, bias), x @ weight + bias)


def test_dspark_ct_int8_uses_channel_loader(monkeypatch):
    def init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)

    monkeypatch.setattr(candidate.core_dspark.DSparkDeepseekV4ForCausalLM, "__init__", init)
    config = SimpleNamespace(quant_config=_ct_config())
    draft = candidate.DSparkDeepseekV4ForCausalLM(vllm_config=config)
    model, layer = tiny("draft")
    model.config.expert_dtype = "int8"
    model._hcu_channel_scales = draft._hcu_channel_scales
    scale = torch.arange(8, dtype=torch.float32).reshape(-1, 1)
    model.load_weights(iter([("mtp.0.ffn.experts.7.w1.scale", scale)]))
    torch.testing.assert_close(layer.w13_weight_scale[7, :8], scale)


@pytest.mark.parametrize("main_bf16,draft_bf16,scale", [
    (True, True, None), (False, False, None), (False, False, ".scale"),
    (False, True, ".scale"), (True, False, ".scale"),
    (True, False, ".weight_scale"), (False, True, ".weight_scale_inv"),
])
def test_channel_wo_a_native_precision(tmp_path, monkeypatch, main_bf16, draft_bf16, scale):
    import json
    from safetensors.torch import save_file
    from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer

    weight_map = {}
    for group, bf16 in (("layers", main_bf16), ("mtp", draft_bf16)):
        prefix = f"{group}.0.attn.wo_a"
        data = {prefix + ".weight": (torch.full((4, 4), 0.25, dtype=torch.bfloat16)
                                     if bf16 else torch.ones(4, 4, dtype=torch.int8))}
        if not bf16 and scale:
            data[prefix + scale] = torch.ones(4, 1)
        # Another unscaled INT8 layer in the same shard must not inherit the exclusion.
        data[f"{group}.1.attn.wo_a.weight"] = torch.ones(4, 4, dtype=torch.int8)
        shard = f"{group}.safetensors"
        save_file(data, tmp_path / shard)
        weight_map.update(dict.fromkeys(data, shard))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    hf = SimpleNamespace(num_hidden_layers=2, num_nextn_predict_layers=2)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(model=str(tmp_path), hf_config=hf),
        quant_config=_ct_config(),
    )
    local = candidate._projection_config(cfg)
    assert cfg.quant_config.ignore == []
    ignore = local.quant_config.ignore
    for name in ("layers.0.attn.wo_a", "model.layers.0.attn.wo_a"):
        assert should_ignore_layer(name, ignore) == main_bf16
    for name in ("mtp.0.attn.wo_a", "model.layers.2.attn.wo_a"):
        assert should_ignore_layer(name, ignore) == draft_bf16
    for name in ("model.layers.0.attn.wo_b", "model.layers.1.attn.wo_a", "model.layers.3.attn.wo_a"):
        assert not should_ignore_layer(name, ignore)

    # A wrong INT8 destination would silently round 0.25 to zero.
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import ColumnParallelLinear

    group = SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)

    for idx, bf16 in ((0, main_bf16), (2, draft_bf16)):
        if bf16:
            layer = ColumnParallelLinear(
                4, 4, bias=False, disable_tp=True, params_dtype=torch.bfloat16,
                quant_config=local.quant_config, prefix=f"model.layers.{idx}.attn.wo_a",
            )
            value = torch.full((4, 4), 0.25, dtype=torch.bfloat16)
            layer.weight.weight_loader(layer.weight, value)
            torch.testing.assert_close(layer.weight, value)
            assert not hasattr(layer, "weight_scale")

    # Exercise Core's MTP constructor and prefix remapping without allocating layers.
    def predictor(*, vllm_config, prefix):
        ignore = vllm_config.quant_config.ignore
        assert should_ignore_layer(f"{prefix}.layers.2.attn.wo_a", ignore) == draft_bf16
        assert not should_ignore_layer(f"{prefix}.layers.2.attn.wo_b", ignore)
        return SimpleNamespace(layers={})

    monkeypatch.setattr(candidate.core_mtp, "DeepSeekV4MultiTokenPredictor", predictor)
    draft = candidate.DeepSeekV4MTP(vllm_config=cfg)
    assert (draft.quant_config is cfg.quant_config) == (not main_bf16 and not draft_bf16)
    assert cfg.quant_config.ignore == []


def test_dspark_projects_in_local_context(monkeypatch):
    from contextlib import contextmanager
    import vllm.config as runtime

    config = SimpleNamespace(quant_config=_ct_config())
    local = SimpleNamespace(quant_config=_ct_config())
    local.quant_config.ignore = ["wo_a"]
    contexts = [config]

    @contextmanager
    def scoped(value):
        contexts.append(value)
        try:
            yield
        finally:
            contexts.pop()

    def init(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        assert contexts[-1].quant_config is local.quant_config
        assert vllm_config is local

    monkeypatch.setattr(candidate, "_projection_config", lambda cfg: local)
    monkeypatch.setattr(runtime, "get_current_vllm_config", lambda: contexts[-1])
    monkeypatch.setattr(runtime, "set_current_vllm_config", scoped)
    monkeypatch.setattr(candidate.core_dspark.DSparkDeepseekV4ForCausalLM, "__init__", init)
    candidate.DSparkDeepseekV4ForCausalLM(vllm_config=config)
    assert contexts == [config]
    assert config.quant_config.ignore == []
