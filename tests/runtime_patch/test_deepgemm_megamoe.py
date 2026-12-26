"""CPU contracts for standard MegaMoE integration and TP token ownership."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _packed_layer(limit=None):
    return NS(swiglu_limit=limit, w13_weight=object(), w2_weight=object(),
              w13_weight_scale=torch.ones(1, 16, 1), w2_weight_scale=torch.ones(1, 8, 1))


@pytest.fixture
def adapter(monkeypatch):
    class Base:
        def __init__(self, moe):
            self.moe = moe
    for name, symbols in {
        "vllm.config": {"get_current_vllm_config": lambda: None},
        "vllm.distributed": {"get_ep_group": lambda: None, "get_tp_group": lambda: None},
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base": {"FusedMoEMethodBase": Base},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(symbols)
        monkeypatch.setitem(sys.modules, name, module)
    path = ROOT / "vllm_hcu/model_executor/layers/fused_moe/deepgemm_megamoe.py"
    spec = importlib.util.spec_from_file_location("_standard_mega_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("rows", [0, 1, 3, 4, 5, 16, 64, 256])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("clamp", [0., None])
def test_tp_slices_preserve_every_row_and_empty_ranks_participate(adapter, monkeypatch, rows, decode, clamp):
    mega = NS()
    package = ModuleType("deepgemm")
    package.mega = mega
    monkeypatch.setitem(sys.modules, "deepgemm", package)
    x = torch.arange(rows * 8, dtype=torch.bfloat16).reshape(rows, 8)
    ids = torch.zeros(rows, 2, dtype=torch.int64)
    weights = torch.ones(rows, 2)
    results, calls = [], []
    chunks = (rows + 3) // 4
    # Poison the local output so missing zero-fill cannot pass by chance.
    empty = torch.empty

    def empty_output(*args, **kwargs):
        tensor = empty(*args, **kwargs)
        if tensor.shape == (chunks, 8) and tensor.dtype == torch.bfloat16:
            tensor.fill_(float("nan"))
        return tensor

    monkeypatch.setattr(torch, "empty", empty_output)
    for rank in range(4):
        method = adapter.DeepGemmMegaMoEMethod(
            NS(experts_per_token=2, activation="swiglustep" if decode else "silu", hidden_dim=8), None
        )
        method._capacity, method._tp_size, method._tp_rank = 64, 4, rank
        method._buffer = NS(decode=decode, topk_idx=torch.ones(64, 2, dtype=torch.int64),
                            topk_weights=torch.ones(64, 2))
        state = {}
        def preprocess(local, local_ids, local_weights, buffer, valid):
            assert local_ids.shape == local_weights.shape == (valid, 2)
            state["x"] = local.clone()
            if not decode:
                assert (buffer.topk_idx[valid:] == -1).all()
                assert (buffer.topk_weights[valid:] == 0).all()
        def run(output, *args, **kwargs):
            calls.append((rank, len(output)))
            expected = {"activation_clamp": 7. if decode else float("inf"),
                        "fast_math": True, "tokens_all_ranks": -1}
            if clamp is not None:
                expected["activation_clamp"] = clamp
            if decode:
                expected["clamp_after_silu"] = True
            assert kwargs == expected
            output.copy_(state["x"])
        mega.mega_moe_preprocess, mega.fp8_mega_moe = preprocess, run
        def gather(tensors, sizes):
            assert sizes == [chunks] * 4
            # Inspect the full send buffer before apply trims the gather.
            assert tensors[0].shape == (chunks, 8)
            results.append(tensors[0].clone())
            # Supply the other ranks from the reference and the current
            # rank from the real local buffer, including its padding.
            gathered = x.new_zeros(chunks * 4, 8)
            gathered[:rows].copy_(x)
            gathered[rank * chunks:(rank + 1) * chunks].copy_(tensors[0])
            return [gathered]
        method._gather = NS(gather=gather)
        output = method.apply(_packed_layer(clamp), x, weights, ids)
        torch.testing.assert_close(output, x)
    assert len(calls) == 4
    padding = torch.cat(results)[rows:]
    assert padding.shape == (chunks * 4 - rows, 8)
    assert (padding == 0).all()


@pytest.mark.parametrize("layout", [
    "dense", "strided", "offset", "offset8", "external8", "aligned_view", "fp16_router",
])
def test_preprocess_sees_dense_aligned_rows_and_typed_routes(adapter, monkeypatch, layout):
    # Match the pinned HIP preprocess ABI: loads are linear, with no strides.
    x = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    ids = torch.arange(8, dtype=torch.int32).reshape(4, 2)
    weights = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    if layout == "strided":
        x, ids, weights = [t.T.contiguous().T for t in (x, ids, weights)]
    if layout in ("offset", "offset8", "external8", "aligned_view"):
        offset = {"offset": 1, "offset8": 4, "external8": 4, "aligned_view": 8}[layout]
        x = torch.cat((x.new_zeros(offset), x.flatten()))[offset:].view_as(x)
        if layout == "external8":
            x = torch.from_dlpack(x)
            assert x.storage_offset() == 0
        assert x.is_contiguous() and x.data_ptr() % 16 == offset * 2 % 16
    if layout == "fp16_router":
        weights = weights.half()
    method = adapter.DeepGemmMegaMoEMethod(NS(experts_per_token=2, hidden_dim=8), None)
    method._capacity, method._tp_size, method._tp_rank = 4, 1, 0
    method._buffer = NS(decode=True, topk_idx=ids)

    def preprocess(local, indices, scores, buffer, valid):
        assert valid == 4
        assert local.data_ptr() % 16 == 0
        assert scores.dtype == torch.float32
        for actual, expected in zip((local, indices, scores), (x, ids, weights.float())):
            flat_read = actual.as_strided((actual.numel(),), (1,))
            assert torch.equal(flat_read, expected.flatten())
            if layout in ("dense", "aligned_view"):
                assert actual.data_ptr() == expected.data_ptr()

    mega = NS(mega_moe_preprocess=preprocess, fp8_mega_moe=Mock())
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    method.apply(_packed_layer(), x, weights, ids)
    mega.fp8_mega_moe.assert_called_once()


def test_invalid_layout_fails_before_preprocess(adapter, monkeypatch):
    method = adapter.DeepGemmMegaMoEMethod(NS(experts_per_token=2, hidden_dim=8), None)
    method._capacity, method._tp_size, method._tp_rank = 2, 1, 0
    ids = torch.zeros(2, 2, dtype=torch.int64)
    weights = torch.ones(2, 2)
    x = torch.zeros(2, 8, dtype=torch.bfloat16)
    method._buffer = NS(decode=True, topk_idx=ids)
    mega = Mock()
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    for args in [(x[:, :4], weights, ids), (x, weights, ids.short()),
                 (x, weights.int(), ids), (x, weights.to("meta"), ids)]:
        with pytest.raises(ValueError):
            method.apply(NS(), *args)
    mega.mega_moe_preprocess.assert_not_called()
    mega.fp8_mega_moe.assert_not_called()


def test_legacy_unified_buffer_clears_tail_without_decode_attribute(adapter, monkeypatch):
    mega = Mock()
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    method = adapter.DeepGemmMegaMoEMethod(NS(experts_per_token=2, hidden_dim=8, activation="silu"), None)
    method._capacity, method._tp_size, method._tp_rank = 4, 1, 0
    buffer = method._buffer = NS(topk_idx=torch.ones(4, 2, dtype=torch.int64),
                                 topk_weights=torch.ones(4, 2))
    method.apply(_packed_layer(), torch.zeros(2, 8, dtype=torch.bfloat16),
                 torch.ones(2, 2), torch.zeros(2, 2, dtype=torch.int64))
    assert buffer.topk_idx[2:].eq(-1).all() and buffer.topk_weights[2:].eq(0).all()
    assert "clamp_after_silu" not in mega.fp8_mega_moe.call_args.kwargs


@pytest.mark.parametrize("failure", ["gather", "buffer"])
def test_release_retries_from_first_failed_resource(adapter, monkeypatch, failure):
    gathers, buffers = [Mock() for _ in range(3)], [Mock() for _ in range(3)]
    tp = NS(_hcu_deepgemm_mega_gathers=dict(enumerate(gathers)))
    ep = NS(_hcu_deepgemm_mega_buffers=dict(enumerate(buffers)))
    monkeypatch.setattr(adapter, "get_ep_group", lambda: ep)
    monkeypatch.setattr(adapter, "get_tp_group", lambda: tp)
    failing = gathers[1].close if failure == "gather" else buffers[1].destroy
    failing.side_effect = [RuntimeError("IPC failure"), None]
    with pytest.raises(RuntimeError, match="IPC failure"):
        adapter.release_buffers()
    if failure == "gather":
        assert list(tp._hcu_deepgemm_mega_gathers) == [1, 2]
        assert len(ep._hcu_deepgemm_mega_buffers) == 3
    else:
        assert not tp._hcu_deepgemm_mega_gathers
        assert list(ep._hcu_deepgemm_mega_buffers) == [1, 2]
    adapter.release_buffers()
    adapter.release_buffers()
    for call in [g.close for g in gathers] + [b.destroy for b in buffers]:
        assert call.call_count == (2 if call is failing else 1)


def test_source_capacity_rejected_before_collective(adapter):
    method = adapter.DeepGemmMegaMoEMethod(NS(experts_per_token=2), None)
    method._buffer, method._capacity, method._tp_size = object(), 1, 4
    package = ModuleType("deepgemm")
    package.mega = NS()
    previous = sys.modules.get("deepgemm")
    sys.modules["deepgemm"] = package
    try:
        with pytest.raises(ValueError, match="capacity"):
            method.apply(NS(), torch.zeros(5, 8, dtype=torch.bfloat16),
                         torch.ones(5, 2), torch.zeros(5, 2, dtype=torch.int64))
    finally:
        if previous is None:
            sys.modules.pop("deepgemm", None)
        else:
            sys.modules["deepgemm"] = previous


@pytest.mark.parametrize("layout", [(2, 4), (4, 2)])
@pytest.mark.parametrize("experts,hidden,intermediate", [(352, 4096, 1536), (256, 4096, 2048)])
def test_weight_preparation_uses_public_api_and_releases_canonical_storage(
    adapter, monkeypatch, experts, hidden, intermediate, layout,
):
    # Tiny canonical tensors; model geometry is independently passed to factory.
    layer = NS(w13_weight=torch.nn.Parameter(torch.zeros(1, 4, 4, dtype=torch.float8_e4m3fn), requires_grad=False),
               w2_weight=torch.nn.Parameter(torch.zeros(1, 4, 2, dtype=torch.float8_e4m3fn), requires_grad=False),
               w13_weight_scale=torch.ones(1, 2 * intermediate, 1),
               w2_weight_scale=torch.ones(1, hidden, 1), swiglu_limit=7.)
    packed = ((torch.zeros(1, 1, 1, *layout, 1, 1, dtype=torch.float8_e4m3fn), torch.ones(1, 2 * intermediate)),
              (torch.zeros(1, 1, 1, *layout, 1, 1, dtype=torch.float8_e4m3fn), torch.ones(1, hidden)))
    mega = NS(transform_weights_for_mega_moe=Mock(return_value=packed),
              get_symm_buffer_for_mega_moe=Mock(return_value=object()))
    events = []

    def pack(*args):
        events.append("pack")
        return packed

    if layout == (4, 2):
        mega.set_megamoe_w8a8_decode_opt_max_tokens = events.append
        mega.transform_weights_for_mega_moe.side_effect = pack
    package = ModuleType("deepgemm")
    package.mega = mega
    monkeypatch.setitem(sys.modules, "deepgemm", package)
    ep = NS(world_size=8, rank_in_group=0, cpu_group=object())
    tp = NS(world_size=4, rank_in_group=0, cpu_group=object())
    monkeypatch.setitem(sys.modules, "vllm_hcu.distributed.device_communicators.ipc_all_gather",
                        NS(IpcAllGather=Mock()))
    monkeypatch.setattr(adapter, "get_ep_group", lambda: ep)
    monkeypatch.setattr(adapter, "get_tp_group", lambda: tp)
    monkeypatch.setattr(adapter.DeepGemmMegaMoEMethod, "get_fused_moe_quant_config", lambda *args: object())
    moe = NS(num_experts=experts, hidden_dim=hidden, intermediate_size_per_partition=intermediate,
             max_num_tokens=253, experts_per_token=8)
    method = adapter.DeepGemmMegaMoEMethod(moe, None)
    layer.expert_map = torch.full((experts,), -1, dtype=torch.int32)
    layer.expert_map[:experts // 8] = torch.arange(experts // 8)
    same_node = Mock(return_value=[True] * 8)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state",
                        NS(in_the_same_node_as=same_node))
    with torch.device("meta"):
        method.process_weights_after_loading(layer)
    mega.transform_weights_for_mega_moe.assert_called_once()
    for prefix, (weight, scale) in zip(("w13", "w2"), packed):
        assert getattr(layer, prefix + "_weight").shape == weight.shape
        assert getattr(layer, prefix + "_weight").data_ptr() == weight.data_ptr()
        assert getattr(layer, prefix + "_weight_scale").data_ptr() == scale.data_ptr()
    # Later layers share the IPC allocation and must not repeat the collective.
    second = NS(**vars(layer))
    second.w13_weight = torch.zeros(1, 4, 4, dtype=torch.float8_e4m3fn)
    second.w2_weight = torch.zeros(1, 4, 2, dtype=torch.float8_e4m3fn)
    adapter.DeepGemmMegaMoEMethod(moe, None).process_weights_after_loading(second)
    # A mixed model can reuse a unified buffer from an ordinary SiLU layer.
    # Reject it before replacing any SWIGLUSTEP parameters.
    moe.activation = "swiglu_step"
    previous = second.w13_weight = torch.zeros(1, 4, 4, dtype=torch.float8_e4m3fn)
    second.w2_weight = torch.zeros(1, 4, 2, dtype=torch.float8_e4m3fn)
    with pytest.raises(RuntimeError, match="pair32 decode"):
        adapter.DeepGemmMegaMoEMethod(moe, None).process_weights_after_loading(second)
    assert second.w13_weight is previous and second.w13_weight.ndim == 3
    same_node.assert_called_once_with(ep.cpu_group, source_rank=0)
    mega.get_symm_buffer_for_mega_moe.assert_called_once()
    assert mega.transform_weights_for_mega_moe.call_count == 3
    if layout == (4, 2):
        assert events == [64, "pack"] * 3
    assert mega.transform_weights_for_mega_moe.call_args.kwargs == {}
    assert mega.get_symm_buffer_for_mega_moe.call_args.args == (ep.cpu_group, experts, 64, 8, hidden, intermediate)
    assert mega.get_symm_buffer_for_mega_moe.call_args.kwargs == {
        "use_fp8_dispatch": True, "activation": "swiglu", "peer_memory_mode": "ipc"}


@pytest.mark.parametrize("w6_projection", [0, 1])
def test_swiglustep_rejects_w6_before_replacing_weights(adapter, monkeypatch, w6_projection):
    ep = NS(world_size=1, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr(adapter, "get_ep_group", lambda: ep)
    monkeypatch.setattr(adapter, "get_tp_group", lambda: ep)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state",
                        NS(in_the_same_node_as=lambda *a, **kw: [True]))
    layer = NS(w13_weight=torch.zeros(1, 4, 4, dtype=torch.float8_e4m3fn),
               w2_weight=torch.zeros(1, 4, 2, dtype=torch.float8_e4m3fn),
               w13_weight_scale=torch.ones(1, 4), w2_weight_scale=torch.ones(1, 4))
    mega = Mock()
    mega.transform_weights_for_mega_moe.return_value = tuple(
        (torch.empty([1] * (6 if i == w6_projection else 7)), None) for i in range(2)
    )
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    moe = NS(num_experts=1, hidden_dim=4, intermediate_size_per_partition=2,
             max_num_tokens=64, experts_per_token=1, activation="swiglustep")
    with pytest.raises(RuntimeError, match="pair32 decode weights"):
        adapter.DeepGemmMegaMoEMethod(moe, None).process_weights_after_loading(layer)
    assert layer.w13_weight.ndim == layer.w2_weight.ndim == 3
    mega.get_symm_buffer_for_mega_moe.assert_not_called()


def test_multi_node_ep_rejected_before_weight_packing(adapter, monkeypatch):
    ep = NS(world_size=8, rank_in_group=0, cpu_group=object())
    monkeypatch.setattr(adapter, "get_ep_group", lambda: ep)
    monkeypatch.setattr(adapter, "get_tp_group", lambda: NS(world_size=1))
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state",
                        NS(in_the_same_node_as=lambda *a, **kw: [True] * 4 + [False] * 4))
    mega = Mock()
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    moe = NS(num_experts=8, hidden_dim=4096, intermediate_size_per_partition=1536,
             max_num_tokens=64, experts_per_token=2)
    layer = NS(w13_weight=torch.zeros(1, 4, 4, dtype=torch.float8_e4m3fn),
               w2_weight=torch.zeros(1, 4, 2, dtype=torch.float8_e4m3fn),
               w13_weight_scale=torch.ones(1, 3072), w2_weight_scale=torch.ones(1, 4096))
    with pytest.raises(ValueError, match="single node"):
        adapter.DeepGemmMegaMoEMethod(moe, None).process_weights_after_loading(layer)
    mega.transform_weights_for_mega_moe.assert_not_called()
    mega.get_symm_buffer_for_mega_moe.assert_not_called()


def test_old_production_entry_is_removed():
    files = [ROOT / "vllm_hcu/model_executor/layers/fused_moe/moe_runner.py",
             ROOT / "vllm_hcu/forward_context_runtime.py"]
    for path in files:
        source = path.read_text(encoding="utf-8")
        assert "HCU_PAIR32_MEGAMOE_DECODE" not in source
        assert "step5_pair32_megamoe" not in source


@pytest.mark.parametrize("activation,layer_limit,config_limit,expected", [
    ("swiglustep", None, None, 7.),
    ("swiglu_step", None, None, 7.),
    (NS(value="swiglustep"), None, None, 7.),
    ("silu", None, None, float("inf")),
    ("silu", None, 5., 5.),
    ("swiglustep", 9., 5., 9.),
    ("silu", 0., None, 0.),
])
def test_intrinsic_and_explicit_activation_clamps(adapter, activation, layer_limit, config_limit, expected):
    # SWIGLUSTEP is a distinct activation with its own limit even when
    # FusedMoEFactory leaves the separate optional swiglu_limit unset.
    moe = NS(activation=activation, swiglu_limit=config_limit)
    assert adapter.activation_clamp(moe, NS(swiglu_limit=layer_limit)) == expected


def test_swiglustep_limit_reaches_quant_metadata(adapter, monkeypatch):
    config = ModuleType("vllm.model_executor.layers.fused_moe.config")
    config.FusedMoEQuantConfig = NS(make=Mock(return_value=object()))
    monkeypatch.setitem(sys.modules, config.__name__, config)
    method = adapter.DeepGemmMegaMoEMethod(NS(activation="swiglustep", swiglu_limit=None), None)
    method.get_fused_moe_quant_config(NS(swiglu_limit=None, w13_weight_scale=object(), w2_weight_scale=object()))
    assert config.FusedMoEQuantConfig.make.call_args.kwargs["gemm1_clamp_limit"] == 7.
    assert config.FusedMoEQuantConfig.make.call_args.kwargs["per_out_ch_quant"]


@pytest.mark.parametrize("weight_bits,activation_bits,exception", [
    (8, 8, None), (4, 8, None), (8, 4, None),
    (8, 8, "ignored"), (8, 8, "wildcard"), (8, 8, "int8"), (8, 8, "regex"),
])
def test_channel_fp8_resolves_all_logical_experts(
    monkeypatch, request, weight_bits, activation_bits, exception,
):
    # Import Core before the isolated adapter fixture stubs vLLM modules.
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    class RoutedExperts(torch.nn.Module):
        layer_name = "model.layers.0.mlp.experts"
        expert_map_manager = NS(num_fused_shared_experts=0)

    def scheme(target, kind, wbits, abits):
        return {
            "targets": [target],
            "format": "float-quantized" if kind == "float" else "int-quantized",
            "weights": dict(num_bits=wbits, type=kind, strategy="channel",
                            symmetric=True, dynamic=False),
            "input_activations": dict(num_bits=abits, type=kind, strategy="token",
                                      symmetric=True, dynamic=True),
        }

    name = RoutedExperts.layer_name + ".1.down_proj"
    groups = {"default": scheme("Linear", "float", weight_bits, activation_bits)}
    if exception == "int8":
        groups["override"] = scheme(name, "int", 8, 8)
    if exception == "regex":
        groups["override"] = scheme(r"re:.*\.experts\.1\.down_proj$", "int", 8, 8)
    ignore = {"ignored": [name], "wildcard": ["*.experts.1.down_proj"]}
    quant = CompressedTensorsConfig.from_config({
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "float-quantized",
        "config_groups": groups,
        "ignore": ignore.get(exception, []),
    })
    adapter = request.getfixturevalue("adapter")
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=Mock(fp8_mega_moe=lambda *, clamp_after_silu: None)))
    config = NS(model_config=NS(enable_sleep_mode=False), parallel_config=NS(
        enable_expert_parallel=True, enable_eplb=False, enable_dbo=False))
    monkeypatch.setattr(adapter, "get_current_vllm_config", lambda: config)
    moe = NS(has_bias=False, is_lora_enabled=False, pcp_size=1, is_sequence_parallel=False,
             num_experts=2, num_logical_experts=2, num_local_experts=1,
             experts_per_token=8, hidden_dim=4096, intermediate_size_per_partition=1536,
             in_dtype=torch.bfloat16, skip_final_all_reduce=False, activation="swiglustep")
    layer = RoutedExperts()
    if (weight_bits, activation_bits) != (8, 8):
        with pytest.raises(ValueError, match=r"experts\.0\.gate_proj"):
            adapter.select_method(layer, quant, moe)
    elif exception:
        with pytest.raises(ValueError, match=r"experts\.1\.down_proj"):
            adapter.select_method(layer, quant, moe)
    else:
        assert isinstance(adapter.select_method(layer, quant, moe), adapter.DeepGemmMegaMoEMethod)


@pytest.mark.parametrize("model_type", ["step5", "deepseek_v4", "future_model"])
def test_selection_uses_quantization_contract_not_model_name(adapter, monkeypatch, model_type):
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=Mock(fp8_mega_moe=lambda *, clamp_after_silu: None)))
    strategy = NS(CHANNEL="channel", TOKEN="token")
    for name, fields in {
        "compressed_tensors.quantization": {"QuantizationStrategy": strategy},
        "vllm.model_executor.layers.quantization.compressed_tensors.utils": {
            "should_ignore_layer": lambda *args, **kwargs: False},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(fields)
        monkeypatch.setitem(sys.modules, name, module)
    config = NS(model_config=NS(hf_config=NS(model_type=model_type)),
                parallel_config=NS(enable_expert_parallel=True, enable_eplb=False, enable_dbo=False))
    monkeypatch.setattr(adapter, "get_current_vllm_config", lambda: config)
    weight = NS(num_bits=8, strategy="channel", dynamic=False, symmetric=True)
    scheme = {"weights": weight,
              "input_activations": NS(num_bits=8, strategy="token", dynamic=True, symmetric=True)}
    quant = NS(get_name=lambda: "compressed-tensors", ignore=[], packed_modules_mapping={},
               _add_fused_moe_to_target_scheme_map=lambda: None,
               get_scheme_dict=lambda *args: scheme, _is_fp8_w8a8=lambda *args: True)
    layer = NS(layer_name="layers.0.experts", expert_map_manager=NS(num_fused_shared_experts=0))
    moe = NS(has_bias=False, is_lora_enabled=False, pcp_size=1, is_sequence_parallel=False,
             experts_per_token=8, hidden_dim=4096, intermediate_size_per_partition=1536,
             num_logical_experts=2, in_dtype=torch.bfloat16, skip_final_all_reduce=False, activation="swiglustep")
    assert isinstance(adapter.select_method(layer, quant, moe), adapter.DeepGemmMegaMoEMethod)
    # Explicit microbatching activates Core's UBatchRunner even with DBO off.
    config.parallel_config.use_ubatching = True
    with pytest.raises(ValueError, match="ubatching"):
        adapter.select_method(layer, quant, moe)
    config.parallel_config.use_ubatching = False
    config.parallel_config.enable_eplb = True
    with pytest.raises(ValueError, match="EPLB"):
        adapter.select_method(layer, quant, moe)
