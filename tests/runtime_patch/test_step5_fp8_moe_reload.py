# SPDX-License-Identifier: Apache-2.0
"""Exercise native checkpoint reload followed by kernel-format updates on CPU."""
import gc
import sys
import weakref
from types import SimpleNamespace as NS

import pytest
import torch


def _layer():
    layer = torch.nn.Module()
    layer.weight_block_size = None
    for name, shape in (("w13_weight", (1, 128, 64)), ("w2_weight", (1, 64, 64)),
                        ("w13_weight_scale", (1, 128, 1)), ("w2_weight_scale", (1, 64, 1))):
        dtype = torch.float32 if "scale" in name else torch.float8_e4m3fn
        param = torch.nn.Parameter(torch.ones(shape).to(dtype), requires_grad=False)
        param.weight_loader = _load
        layer.register_parameter(name, param)
    return layer


def _load(param, loaded_weight):
    param.data.copy_(loaded_weight)


def _pack(weight):
    e, n, k = weight.shape
    return weight.clone().view(e, k // 64, n // 32, 2, 4, 16, 16)


@pytest.mark.parametrize("layout", ["pair32", "w6", "deepep_ll"])
def test_native_reload_keeps_graph_and_eager_on_the_same_parameters(monkeypatch, layout):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.model_loader.reload import layerwise as native
    from vllm_hcu.model_executor.layers.fused_moe import deepgemm_megamoe as adapter
    from vllm_hcu.model_executor.layers.fused_moe.experts import dpsk_v4_deep_gemm_moe as ep

    layer = _layer()
    moe = NS(num_experts=1, hidden_dim=64, intermediate_size_per_partition=64,
             experts_per_token=1, max_num_tokens=4,
             activation="silu" if layout == "w6" else "swiglustep")
    group = NS(rank_in_group=0, world_size=1, cpu_group=object())
    monkeypatch.setattr(adapter, "get_ep_group", lambda: group)
    monkeypatch.setattr(adapter, "get_tp_group", lambda: group)
    monkeypatch.setattr("vllm.distributed.parallel_state.in_the_same_node_as", lambda *a, **kw: [True])
    ids = torch.zeros(1, 1, dtype=torch.int64)
    seen = []
    packed_refs = []

    def transform(first, second):
        (w1, s1), (w2, s2) = first, second
        if layout == "w6":
            # W6 owns a reordered scale allocation, unlike the pair32 view.
            result = ((w1.clone().view(1, 1, 8, 4, 16, 16), s1.flip(1)),
                      (w2.clone().view(1, 1, 4, 4, 16, 16), s2))
        else:
            result = (_pack(w1), s1), (_pack(w2), s2)
        packed_refs.extend(weakref.ref(t) for pair in result for t in pair)
        return result

    def consume(output, first, second, *args, **kw):
        assert kw.get("clamp_after_silu", False) is (layout == "pair32")
        seen.extend((first[0], second[0], first[1], second[1]))

    mega = NS(transform_weights_for_mega_moe=transform,
              get_symm_buffer_for_mega_moe=lambda *a, **kw: NS(
                  decode=layout == "pair32", topk_idx=ids, topk_weights=ids.float()),
              mega_moe_preprocess=lambda *a: None, fp8_mega_moe=consume)
    monkeypatch.setitem(sys.modules, "deepgemm", NS(mega=mega))
    method = adapter.DeepGemmMegaMoEMethod(moe, None)
    if layout == "deepep_ll":
        monkeypatch.setattr(ep, "marlin_fp8_masked_weight", _pack)

        def process(layer):
            # The channel FP8 loader rebuilds the modular experts on each load.
            expert = object.__new__(ep.DeepEPDeepGemmMaskedExperts)
            expert._step5_ll = True
            expert.quant_config = FusedMoEQuantConfig.make(
                torch.float8_e4m3fn, per_act_token_quant=True, per_out_ch_quant=True,
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale)
            expert.process_weights_after_loading(layer)
            method.expert = expert

        monkeypatch.setattr(method, "process_weights_after_loading", process)
    layer.quant_method = method
    native.record_metadata_for_reloading(layer)
    canonical = {name: param.detach().clone() for name, param in layer.named_parameters()}
    method.process_weights_after_loading(layer)
    packed_refs.clear()
    owners = dict(layer.named_parameters())
    captured = {name: param.detach() for name, param in owners.items()}
    native.initialize_layerwise_reload(layer)
    for name, original in canonical.items():
        value = torch.full(original.shape, 2.).to(original.dtype)
        if name == "w13_weight_scale":
            value[:, 0] = 5.
        param = getattr(layer, name)
        param.weight_loader(param, value)
    del param
    native.finalize_layerwise_reload(layer, None)
    gc.collect()
    assert all(ref() is None for ref in packed_refs)
    assert captured["w13_weight_scale"][0, -1 if layout == "w6" else 0, 0] == 5.
    for name, param in owners.items():
        assert getattr(layer, name) is param
        assert captured[name].data_ptr() == param.data_ptr()
        # The kernel-format loader updates registered parameters in place.
        param.data.copy_(torch.full(param.shape, 3.).to(param.dtype))
    if layout == "deepep_ll":
        expert = method.expert
        seen.extend((expert._deepgemm_w13, expert._deepgemm_w2, expert.w1_scale, expert.w2_scale))
    else:
        config = method.get_fused_moe_quant_config(layer)
        assert config.w1_scale is layer.w13_weight_scale
        assert config.w2_scale is layer.w2_weight_scale
        with torch.inference_mode():
            method.apply(layer, torch.ones(1, 64, dtype=torch.bfloat16), ids.float(), ids)
    assert len(seen) == len(captured)
    for eager, graph in zip(seen, captured.values()):
        assert eager.data_ptr() == graph.data_ptr()
        assert (eager.float() == 3.).all()
