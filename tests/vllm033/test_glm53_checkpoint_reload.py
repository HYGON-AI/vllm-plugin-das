"""Production dispatch and Core checkpoint reload storage contracts; CPU only."""
from types import SimpleNamespace as NS
import pytest
import torch
from hcu_vllm_das import glm53_fp8_moe as owner

def test_checkpoint_repacking_binds_core_retained_parameters(monkeypatch):
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info, _copy_and_restore_kernel_tensors
    from hcu_vllm_das.moe.aiter_fp8 import PreparedWeights,_version,_storage
    names=('w13_weight','w2_weight','w13_weight_scale','w2_weight_scale')
    layer=torch.nn.Module()
    for i,name in enumerate(names):
        layer.register_parameter(name,torch.nn.Parameter(torch.full((2,2),float(i)),requires_grad=False))
    layer.apply_router_weight_on_input=False
    layer.expert_map=None
    layer._expert_routing_tables=lambda:None
    method=object.__new__(owner.Glm53ChannelMethod)
    method.prepared=None;method.moe=NS();method.experts_cls=owner.Glm53ChannelExperts
    method.fp8_backend=owner.Fp8MoeBackend.AITER
    monkeypatch.setattr(owner,'is_hcu_gfx938',lambda:True)
    selected=object()
    def select(problem, *, use_shuffle, solution_type):
        assert problem == owner.problem(1)
        assert use_shuffle is True and solution_type is None
        return selected

    monkeypatch.setattr(owner.common, 'shared_config', select)
    generations=[]
    def pack(*args):
        assert args[4] is selected
        raw=args[:4]
        generations.append(tuple(x.clone() for x in raw))
        packed=tuple(x.flip(-1)+10 for x in raw)
        return PreparedWeights(*packed,('test',),tuple(_version(x) for x in packed),tuple(_storage(x) for x in packed))
    monkeypatch.setattr(owner.common,'prepare_weights',pack)
    monkeypatch.setattr(method,'get_fused_moe_quant_config',lambda l:NS(w1_scale=l.w13_weight_scale,w2_scale=l.w2_weight_scale))
    monkeypatch.setattr(owner,'make_fp8_moe_kernel',lambda *a,**kw:NS(fused_experts=NS()))
    with torch.no_grad():
        method.process_weights_after_loading(layer)
        original={name:getattr(layer,name) for name in names}
        pointers=[x.data_ptr() for x in original.values()]
        info=get_layerwise_info(layer)
        info.kernel_tensors=(original,{})
        info.kernel_non_persistent_buffers=set()
        info.restore_metadata=({}, {})
        for generation in (1,2):
            for i,name in enumerate(names):
                layer.register_parameter(name,torch.nn.Parameter(torch.arange(4.).reshape(2,2)+generation*100+i,requires_grad=False))
            method.process_weights_after_loading(layer)
            _copy_and_restore_kernel_tensors(layer,info)
            tensors=tuple(getattr(layer,name) for name in names)
            assert [x.data_ptr() for x in tensors]==pointers
            method.prepared.validate_bindings(tensors)
            assert method.moe_kernel.fused_experts.prepared is method.prepared
            assert method.moe_quant_config.w1_scale is original['w13_weight_scale']
            for actual,raw in zip(tensors,generations[-1]):
                assert torch.equal(actual,raw.flip(-1)+10)
        method.process_weights_after_loading(layer)
        assert len(generations)==3
