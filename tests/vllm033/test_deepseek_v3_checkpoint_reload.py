"""Exercise DeepSeek packing against real Core retained checkpoint storage."""

from types import SimpleNamespace

import torch

from hcu_vllm_das.moe import aiter_fp8 as native
from hcu_vllm_das.quantization import deepseek_v3_fp8 as owner
from vllm.model_executor.model_loader.reload.layerwise import (
    _copy_and_restore_kernel_tensors,
    get_layerwise_info,
)


def test_repacking_preserves_core_retained_parameters(monkeypatch):
    names = ('w13_weight', 'w2_weight', 'w13_weight_scale', 'w2_weight_scale')
    layer = torch.nn.Module()
    for index, name in enumerate(names):
        layer.register_parameter(name, torch.nn.Parameter(
            torch.full((2, 2), float(index)), requires_grad=False,
        ))
    layer.apply_router_weight_on_input = False
    layer.expert_map = None
    layer._expert_routing_tables = lambda: None
    method = object.__new__(owner.DeepseekV3ChannelMethod)
    method.prepared = None
    method.moe = SimpleNamespace()
    method.experts_cls = owner.DeepseekV3ChannelExperts
    method.fp8_backend = owner.Fp8MoeBackend.AITER
    monkeypatch.setattr(owner, 'is_hcu_gfx938', lambda: True)
    monkeypatch.setattr(owner.policy, 'check_health', lambda: None)
    selected = object()
    monkeypatch.setattr(native, 'get_config', lambda *args, **kwargs: selected)
    generations = []

    def pack(*args):
        raw = args[:4]
        generations.append(tuple(tensor.clone() for tensor in raw))
        packed = tuple(tensor.flip(-1) + 10 for tensor in raw)
        return native.PreparedWeights(
            *packed, ('test',), tuple(native._version(tensor) for tensor in packed),
            tuple(native._storage(tensor) for tensor in packed),
        )

    monkeypatch.setattr(native, 'prepare_weights', pack)
    monkeypatch.setattr(method, 'get_fused_moe_quant_config', lambda target: SimpleNamespace(
        w1_scale=target.w13_weight_scale, w2_scale=target.w2_weight_scale,
    ))
    monkeypatch.setattr(owner, 'make_fp8_moe_kernel', lambda *args, **kwargs:
                        SimpleNamespace(fused_experts=SimpleNamespace()))
    with torch.no_grad():
        method.process_weights_after_loading(layer)
        original = {name: getattr(layer, name) for name in names}
        pointers = [tensor.data_ptr() for tensor in original.values()]
        info = get_layerwise_info(layer)
        info.kernel_tensors = (original, {})
        info.kernel_non_persistent_buffers = set()
        info.restore_metadata = ({}, {})
        for generation in (1, 2):
            for index, name in enumerate(names):
                layer.register_parameter(name, torch.nn.Parameter(
                    torch.arange(4.).reshape(2, 2) + generation * 100 + index,
                    requires_grad=False,
                ))
            method.process_weights_after_loading(layer)
            _copy_and_restore_kernel_tensors(layer, info)
            tensors = tuple(getattr(layer, name) for name in names)
            assert [tensor.data_ptr() for tensor in tensors] == pointers
            method.prepared.validate_bindings(tensors)
            assert method.moe_kernel.fused_experts.prepared is method.prepared
            assert method.moe_quant_config.w1_scale is original['w13_weight_scale']
            for actual, raw in zip(tensors, generations[-1]):
                assert torch.equal(actual, raw.flip(-1) + 10)
        method.process_weights_after_loading(layer)
        assert len(generations) == 3
