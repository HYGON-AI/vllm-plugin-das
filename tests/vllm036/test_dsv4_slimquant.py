"""CPU contracts for V4 mixed policy and real Core packed expert loading."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

from hcu_vllm_das.quantization import dsv4_slimquant as candidate
from hcu_vllm_das.quantization.dsv4_slimquant_weights import SlimQuantWeights


def config():
    return candidate.HcuDSV4SlimQuantConfig({
        "quant_method": "slimquant_w4a8", "activation_scheme": "dynamic",
        "mixed_quantization": dict(candidate.MIXED_POLICY),
    })


@pytest.mark.parametrize("prefix", [
    "model.layers.0.attn.wo_a", "model.layers.0.attn.compressor.wkv",
    "model.layers.0.attn.indexer.weights_proj", "model.layers.0.ffn.gate", "lm_head",
])
def test_bf16_linears_keep_official_method(prefix):
    layer = LinearBase.__new__(LinearBase)
    assert isinstance(config().get_quant_method(layer, prefix), UnquantizedLinearMethod)


@pytest.mark.parametrize("field,value", [
    ("activation_scheme", "static"), ("mixed_quantization", {}),
    ("ignore", ["lm_head"]), ("mixed_precision", {}),
])
def test_foreign_or_incomplete_policy_is_rejected(field, value):
    raw = {"quant_method": "slimquant_w4a8", "activation_scheme": "dynamic",
           "mixed_quantization": dict(candidate.MIXED_POLICY), field: value}
    with pytest.raises(ValueError):
        candidate.HcuDSV4SlimQuantConfig(raw)


@pytest.mark.parametrize("model_type", ["llama", "deepseek_v3", "deepseek_v41", None])
def test_foreign_model_does_not_override(model_type, monkeypatch):
    monkeypatch.setattr(candidate, "is_hcu", lambda: True)
    raw = {"quant_method": "slimquant_w4a8", "mixed_quantization": candidate.MIXED_POLICY}
    assert candidate.HcuDSV4SlimQuantConfig.override_quantization_method(
        raw, None, {"model_type": model_type}) is None


@pytest.mark.parametrize("architecture,expected", [
    ("DeepSeekV4MTPModel", True), ("DeepSeekMTPModel", False), (None, False),
])
def test_core_intermediate_mtp_identity_is_architecture_scoped(architecture, expected):
    assert candidate.is_v4({"model_type": "deepseek_mtp", "architectures": [architecture]}) is expected


def layer_and_weights(rank=0):
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.global_num_experts = 8
    layer.quant_config = SimpleNamespace(get_name=lambda: candidate.NAME)
    layer.quant_method = SimpleNamespace()
    layer.moe_config = SimpleNamespace(num_experts=8,tp_rank=0, is_act_and_mul=True, tp_shard_with_padding=False,
                                      moe_parallel_config=SimpleNamespace(tp_size=1))
    layer.shared_expert_online_loader = None
    layer.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0,map_global_to_local=lambda expert: 0 if expert == rank else -1)
    weights = SlimQuantWeights(layer, 1, 512, 256, layer.weight_loader, {})
    return layer, weights


@pytest.mark.parametrize("backend,tp,arch,expected", [
    ("aiter", 8, "gfx936", "aiter"),
    ("aiter", 8, "gfx938", "hipc"),
    ("aiter", 8, None, "hipc"),
    ("aiter", 4, "gfx936", "hipc"),
    ("auto", 8, "gfx936", "hipc"),
])
def test_tp8_aiter_override_is_arch_scoped(monkeypatch, backend, tp, arch, expected):
    import vllm.config
    from hcu_vllm_das.moe import dsv4_aiter, dsv4_slimquant, int8_experts

    layer, _ = layer_and_weights()
    layer.moe_config.moe_backend = backend
    current = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp))
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: current)

    def probe():
        assert backend == "aiter" and tp == 8
        return arch

    monkeypatch.setattr(int8_experts, "_device_architecture", probe)
    monkeypatch.setattr(dsv4_aiter, "V4AiterTP8Method", lambda moe, cfg: "aiter")
    monkeypatch.setattr(dsv4_slimquant, "HcuDSV4SlimQuantMoEMethod", lambda moe, cfg: "hipc")
    assert config().get_quant_method(layer, "model.layers.0.ffn.experts") == expected


def load_expert(layer, expert):
    for shard in ("w1", "w3", "w2"):
        stem = "w2" if shard == "w2" else "w13"
        channels, width = (512, 128) if shard == "w2" else (256, 256)
        for suffix, dtype, shape in (("weight", torch.int8, (channels, width)),
                                     ("weight_scale", torch.float32, (channels, 1))):
            name = stem + "_" + suffix
            parameter = getattr(layer, name)
            value = 3 if shard == "w1" else 5 if shard == "w3" else 7
            data = torch.full(shape, value, dtype=dtype)
            parameter.weight_loader(parameter, data, name, shard, expert)


@pytest.mark.parametrize("rank", range(8))
def test_core_loader_and_pack_preserve_signed_bytes_and_raw_scales(rank):
    layer, weights = layer_and_weights(rank)
    for expert in range(8):
        load_expert(layer, expert)
    assert len(weights.loaded) == 6
    assert torch.all(layer.w13_weight[0, :256] == 3)
    assert torch.all(layer.w13_weight[0, 256:] == 5)
    assert torch.all(layer.w2_weight_scale == 7)
    raw_scales = layer.w13_weight_scale.clone(), layer.w2_weight_scale.clone()
    ops = SimpleNamespace(pack=lambda tensor: tensor,
                          view_n32=lambda tensor: tensor.view(
                              1, tensor.shape[2] // 32, tensor.shape[1] // 32, 4, 32, 8))
    weights.pack(ops)
    assert weights.state == "ready"
    torch.testing.assert_close(layer.w13_weight_scale, raw_scales[0], rtol=0, atol=0)
    torch.testing.assert_close(layer.w2_weight_scale, raw_scales[1], rtol=0, atol=0)
    weights.bundle.validate(layer.w13_weight, layer.w2_weight,
                            layer.w13_weight_scale, layer.w2_weight_scale)
    with pytest.raises(RuntimeError, match="reload"):
        load_expert(layer, rank)


def test_tp8_prepare_preserves_raw_scales_and_single_packed_owner():
    from hcu_vllm_das.moe.dsv4_aiter import V4AiterTP8Method

    layer, weights = layer_and_weights()
    load_expert(layer, 0)
    method = V4AiterTP8Method.__new__(V4AiterTP8Method)
    method._weights = weights
    method._failed = False
    method._plan = lambda tokens: tokens
    calls = []

    def prepare(w1, w2, plan):
        assert w1 is layer.w13_weight and w2 is layer.w2_weight
        assert w1[0, 0, 0] == 3 and w2[0, 0, 0] == 7
        calls.append(plan)
        return w1.clone().view(torch.uint8), w2.clone().view(torch.uint8)

    method._api = SimpleNamespace(prepare=prepare)
    method.process_weights_after_loading(layer)
    method.process_weights_after_loading(layer)
    assert calls == [1]
    assert weights.state == "ready"
    assert weights.views[0].data_ptr() == layer.w13_weight.data_ptr()
    assert weights.views[1].data_ptr() == layer.w2_weight.data_ptr()
    assert torch.all(layer.w13_weight_scale[0, :256] == 3)
    assert torch.all(layer.w13_weight_scale[0, 256:] == 5)
    assert torch.all(layer.w2_weight_scale == 7)
    with pytest.raises(RuntimeError, match="reload"):
        load_expert(layer, 0)


def test_core_reload_metadata_does_not_retain_packed_layers():
    import gc
    import weakref
    from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading

    def build():
        layer, weights = layer_and_weights()
        layer.quant_method._weights = weights
        record_metadata_for_reloading(layer)
        load_expert(layer, 0)
        weights.pack(SimpleNamespace(pack=lambda tensor: tensor,
                                    view_n32=lambda tensor: tensor.view(
                                        1, tensor.shape[2] // 32, tensor.shape[1] // 32, 4, 32, 8)))
        return weakref.ref(layer), weakref.ref(layer.w13_weight)

    refs = [build() for _ in range(4)]
    gc.collect()
    assert all(reference() is None for pair in refs for reference in pair)


def test_legacy_core_rejected_before_provider_or_packing(monkeypatch):
    from hcu_adapter.bridges import vllm_model_load
    from hcu_vllm_das.moe.dsv4_slimquant import HcuDSV4SlimQuantMoEMethod

    monkeypatch.delattr(vllm_model_load, 'validate_model_weight_update')
    with pytest.raises(RuntimeError, match='weight update preflight'):
        HcuDSV4SlimQuantMoEMethod(None, None)


@pytest.mark.parametrize('operation', ['checkpoint_reload', 'kernel_reload', 'weight_transfer'])
def test_preflight_rejects_updates_before_parameter_replacement(operation):
    from hcu_adapter.bridges.vllm_model_load import validate_model_weight_update
    from hcu_vllm_das.moe.dsv4_slimquant import HcuDSV4SlimQuantMoEMethod

    layer, weights = layer_and_weights()
    layer.quant_method = object.__new__(HcuDSV4SlimQuantMoEMethod)
    layer.quant_method._weights = weights
    load_expert(layer, 0)
    weights.pack(SimpleNamespace(pack=lambda tensor: tensor,
                                view_n32=lambda tensor: tensor.view(
                                    1, tensor.shape[2] // 32, tensor.shape[1] // 32, 4, 32, 8)))
    method = layer.quant_method
    method._failed = False
    method._pro_tp16 = False
    method._backend = 'allgather_reducescatter'
    method.moe = SimpleNamespace(max_num_tokens=1)
    method.moe_kernel = SimpleNamespace(apply=lambda **args: args['w1'].float().sum() + args['w2'].float().sum())
    target = SimpleNamespace(**dict(layer.named_parameters()), activation=None, expert_map=None,
                             global_num_experts=8, apply_router_weight_on_input=False)
    expected = method.apply(target, torch.ones(1, 512), None, None, None, None)
    before = {name: (param, param.clone(), param.data_ptr(), param._version)
              for name, param in layer.named_parameters()}
    with pytest.raises(RuntimeError, match=operation):
        validate_model_weight_update(layer, operation=operation)
    for name, (param, data, pointer, version) in before.items():
        assert getattr(layer, name) is param and param.device == data.device
        assert param.data_ptr() == pointer and param._version == version
        assert torch.equal(param, data)
    weights.bundle.validate(layer.w13_weight, layer.w2_weight,
                            layer.w13_weight_scale, layer.w2_weight_scale)
    assert torch.equal(expected, method.apply(target, torch.ones(1, 512), None, None, None, None))


def test_incomplete_checkpoint_cannot_pack():
    _, weights = layer_and_weights()
    with pytest.raises(ValueError, match="missing"):
        weights.pack(None)


@pytest.mark.parametrize("dtype,shape", [(torch.float32, (256, 256)), (torch.int8, (256, 128))])
def test_wrong_checkpoint_geometry_or_dtype_is_rejected(dtype, shape):
    layer, _ = layer_and_weights()
    with pytest.raises(ValueError, match="requires"):
        layer.w13_weight.weight_loader(layer.w13_weight, torch.ones(shape, dtype=dtype),
                                       "w13_weight", "w1", 0)


def test_tp8_ep8_admission_uses_core_local_experts():
    from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from hcu_vllm_das.moe.dsv4_slimquant import _is_tp8_ep8

    parallel = FusedMoEParallelConfig(
        tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0, dp_size=1, dp_rank=0,
        ep_size=8, ep_rank=0, sp_size=1, use_ep=True,
        all2all_backend="allgather_reducescatter", enable_eplb=False,
    )
    target = SimpleNamespace(tensor_parallel_size=8, data_parallel_size=1)
    assert _is_tp8_ep8(parallel, target)
    prepare = maybe_make_prepare_finalize(
        moe=SimpleNamespace(moe_parallel_config=parallel), quant_config=None,
        allow_new_interface=True,
    )
    assert prepare.num_dispatchers() == 1
    assert not prepare.output_is_reduced()
    from dataclasses import replace
    for change in (dict(dp_size=8), dict(ep_size=4), dict(sp_size=8),
                   dict(pcp_size=2), dict(all2all_backend="deepep_auto")):
        assert not _is_tp8_ep8(replace(parallel, **change), target)


@pytest.mark.parametrize("rank", [0, 7, 15])
def test_pro_tp16_packed_shards_and_replicated_down_scale(rank, monkeypatch):
    import sys
    from hcu_vllm_das.moe.dsv4_slimquant import HcuDSV4SlimQuantMoEMethod

    layer, _ = layer_and_weights()
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        delattr(layer, name)
    layer.moe_config.tp_rank = rank
    layer.moe_config.moe_parallel_config.tp_size = 16
    weights = SlimQuantWeights(layer, 1, 512, 192, layer.weight_loader, {}, tp_size=16)
    for shard, base in (("w1", 1), ("w3", 21), ("w2", 41)):
        stem = "w2" if shard == "w2" else "w13"
        for scale in (False, True):
            name = stem + ("_weight_scale" if scale else "_weight")
            p = getattr(layer, name)
            if shard == "w2":
                shape = (512, 1 if scale else 96)
            else:
                shape = (192, 1 if scale else 256)
            parts = [torch.full(shape, base+i, dtype=p.dtype) for i in range(16)]
            full = parts[0] if shard == "w2" and scale else torch.cat(parts, dim=int(shard == "w2"))
            p.weight_loader(p, full, name, shard, 0)
            actual = p[0] if shard == "w2" else p[0].chunk(2)[int(shard == "w3")]
            torch.testing.assert_close(actual, parts[0 if shard == "w2" and scale else rank])
    scales = (layer.w13_weight_scale, layer.w2_weight_scale)
    expected = [s * 16.0 for s in scales]
    pointers = [s.data_ptr() for s in scales]
    method = object.__new__(HcuDSV4SlimQuantMoEMethod)
    method._weights = weights
    method._failed = False
    method._pro_tp16 = True
    method.moe = SimpleNamespace(max_num_tokens=32)
    method.process_weights_after_loading(layer)
    method.process_weights_after_loading(layer)
    assert weights.state == "ready"
    assert weights.bundle.w1 is layer.w13_weight

    def fused(x, w1, w2, scores, ids, *, w1_scale, w2_scale, **kwargs):
        assert w1_scale is scales[0] and w2_scale is scales[1]
        assert (ids == 0).all()  # One local expert in this fixture.
        assert torch.isfinite(x).all()
        assert scores[-1].item() == 0
        assert (scores[:-1] == 1).all()
        return x

    monkeypatch.setitem(sys.modules, "boltops.fused_moe", SimpleNamespace(fused_experts=fused))
    for rows in (1, 1, 4, 32):
        x = torch.ones(rows, 512)
        ids = torch.zeros(rows, 1, dtype=torch.int32)
        scores = torch.ones(rows, 1)
        x[-1] = torch.nan
        ids[-1] = -1
        scores[-1] = 0
        actual = method.apply(layer, x, scores, ids, None, None)
        torch.testing.assert_close(actual, x.nan_to_num())
        assert ids[-1].item() == -1 and torch.isnan(x[-1]).all()
    for actual, reference, ptr in zip(scales, expected, pointers):
        assert actual.data_ptr() == ptr
        torch.testing.assert_close(actual, reference)
    layer.w2_weight_scale = torch.nn.Parameter(scales[1].clone(), requires_grad=False)
    with pytest.raises(RuntimeError, match="parameters changed"):
        method.process_weights_after_loading(layer)


def _assert_pro_routes(prepared, x, weights, ids):
    hidden, scores, experts = prepared
    valid = ids >= 0
    torch.testing.assert_close(hidden, torch.where(valid.any(-1, keepdim=True), x, 0))
    torch.testing.assert_close(scores, torch.where(valid, weights, 0))
    torch.testing.assert_close(experts[valid], ids[valid])
    assert ((experts >= 0) & (experts < 384)).all()
    assert (experts.sort(-1).values.diff(dim=-1) > 0).all()


def test_pro_routes_preserve_partial_rows_and_unused_experts():
    from hcu_vllm_das.slimquant_routes import prepare_packed_provider_inputs

    ids = torch.tensor([[0, -1, 2, 383, -1, 1], [-1] * 6, [5, 4, 3, 2, 1, 0]],
                       dtype=torch.int32)
    x = torch.ones(3, 7168, dtype=torch.bfloat16)
    x[1] = torch.nan
    weights = torch.arange(18, dtype=torch.float32).view_as(ids)
    _assert_pro_routes(prepare_packed_provider_inputs(x, weights, ids), x, weights, ids)


@pytest.mark.hcu
def test_pro_padding_changes_on_graph_replay():
    from hcu_vllm_das.slimquant_routes import prepare_packed_provider_inputs

    ids = torch.full((256, 6), -1, device="cuda", dtype=torch.int32)
    x = torch.full((256, 7168), torch.nan, device="cuda", dtype=torch.bfloat16)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare_packed_provider_inputs(x, weights, ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prepared = prepare_packed_provider_inputs(x, weights, ids)
    for row in ([0, -1, 2, 383, -1, 1], [383, 7, 23, 0, 1, 2], [-1] * 6):
        ids[0] = torch.tensor(row, device=ids.device)
        weights[0].fill_(1)
        x[0].fill_(1 if row[0] >= 0 else torch.nan)
        graph.replay()
        _assert_pro_routes(prepared, x, weights, ids)
