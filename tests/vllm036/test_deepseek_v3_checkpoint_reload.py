"""Exercise DeepSeek packing against real Core retained checkpoint storage."""

from types import SimpleNamespace

import pytest
import torch
from hcu_adapter.bridges import vllm_model_load, vllm_worker

from hcu_vllm_das.moe import aiter_plans
from hcu_vllm_das.moe import aiter_fp8 as native
from hcu_vllm_das.quantization import deepseek_v3_fp8 as owner
from vllm.model_executor.model_loader.reload.layerwise import (
    _copy_and_restore_kernel_tensors,
    get_layerwise_info,
)


@pytest.fixture(autouse=True)
def clear_configs():
    for cache in aiter_plans._CACHES.values():
        cache.cache_clear()
    yield
    for cache in aiter_plans._CACHES.values():
        cache.cache_clear()


def test_shared_config_is_bounded_and_device_specific(monkeypatch):
    calls = []
    def lookup(*args, **kwargs):
        calls.append(args)
        return True, SimpleNamespace(
            solution_type="triton", quant_type=args[8], dtype=args[7],
            need_shuffle=False, need_shuffle_scale=False, config={"BLOCK_SIZE_M": 16},
        )

    vendor = SimpleNamespace(get_aiter_moe_config=lookup,
                             MoeQuantType=SimpleNamespace(FP8_W8A8="fp8_w8a8"))
    monkeypatch.setattr(native, "_vendor", lambda: vendor)
    for _ in range(58):
        for tokens in range(1, 257):
            owner._config(torch.device('cuda:0'), owner.problem(tokens))
    assert len(calls) == 256
    owner._config(torch.device('cuda:1'), owner.problem(1))
    owner._config(torch.device('cuda:0'), owner.problem(1), use_shuffle=False)
    assert len(calls) == 258
    for tokens in range(257, 769):
        owner._config(torch.device('cuda:0'), owner.problem(tokens))
    assert aiter_plans._CACHES["fp8"].cache_info().currsize == 512


def test_repacking_preserves_core_retained_parameters(monkeypatch):
    from contextlib import nullcontext
    import vllm.config

    # Core 0.36 has module validators. Packed quant methods are checked by
    # Worker before passing any iterator to Core, with format information.
    cfg = SimpleNamespace(parallel_config=SimpleNamespace(
        worker_cls=vllm_model_load.POST_MODEL_LOAD_WORKER,
        distributed_executor_backend='mp', enable_elastic_ep=False))
    monkeypatch.setattr(vllm.config, 'get_current_vllm_config_or_none', lambda: cfg)
    monkeypatch.setattr(vllm_worker, 'set_current_vllm_config', lambda config: nullcontext())
    monkeypatch.setattr(vllm_worker, '_check_optimized_owners', lambda: None)
    monkeypatch.setattr(vllm_worker, 'dispatch_model_mutation', lambda *a, **kw: None)
    owner.require_update_preflight()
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
    layer.quant_method = method
    method.moe = SimpleNamespace()
    method.experts_cls = owner.DeepseekV3ChannelExperts
    method.fp8_backend = owner.Fp8MoeBackend.AITER
    monkeypatch.setattr(owner, 'is_hcu_gfx938', lambda: True)
    monkeypatch.setattr(owner.policy, 'check_health', lambda: None)
    selected = object()
    monkeypatch.setattr(native, 'shared_config', lambda *args, **kwargs: selected)
    runs = []
    monkeypatch.setattr(native, 'run', lambda *args, **kwargs: runs.append(args[3]))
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
        versions = [tensor._version for tensor in original.values()]
        snapshots = {name: tensor.clone() for name, tensor in original.items()}
        updates = iter((name, tensor + 1) for name, tensor in original.items())
        with pytest.raises(RuntimeError, match='checkpoint reload'):
            worker = object.__new__(vllm_worker.Worker)
            worker.vllm_config = cfg
            worker.model_runner = SimpleNamespace(get_model=lambda: layer)
            worker.reload_weights(updates, None, is_checkpoint_format=False)
        assert next(updates)[0] == names[0]
        for name, tensor in original.items():
            assert getattr(layer, name) is tensor
            assert torch.equal(tensor, snapshots[name])
        assert pointers == [tensor.data_ptr() for tensor in original.values()]
        assert versions == [tensor._version for tensor in original.values()]
        method.prepared.validate_bindings(tuple(original.values()))
        vllm_model_load.validate_model_weight_update(layer, operation='checkpoint_reload')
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
            experts = method.moe_kernel.fused_experts
            experts.quant_config = method.moe_quant_config
            owner.DeepseekV3ChannelExperts.apply(
                experts, None, torch.ones(1, 2), *tensors[:2], None, None,
                owner.MoEActivation.SILU, 256, None, None, None, None, None, None, False,
            )
            assert runs[-1] is method.prepared
            assert method.moe_kernel.fused_experts.prepared is method.prepared
            assert method.moe_quant_config.w1_scale is original['w13_weight_scale']
            for actual, raw in zip(tensors, generations[-1]):
                assert torch.equal(actual, raw.flip(-1) + 10)
        method.process_weights_after_loading(layer)
        assert len(generations) == 3
