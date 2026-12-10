"""CPU contracts using real Core parameter loaders, not copied sharding."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import pytest
from hcu_vllm_das.glm4_nn import pack_linear,nn_gemm
from vllm.model_executor import parameter as pm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

def param(data,rank,tp):
    with patch.object(pm,"get_tensor_model_parallel_rank",return_value=rank), patch.object(pm,"get_tensor_model_parallel_world_size",return_value=tp):
        return pm.ModelWeightParameter(data=data,input_dim=1,output_dim=0,weight_loader=lambda *args: None)

def layer(p):
    m=torch.nn.Module();m.weight=p;m.quant_method=UnquantizedLinearMethod()
    return m

def test_core_qkv_loader_before_and_after_nn():
    torch.manual_seed(7)
    q=torch.randn(192,24,dtype=torch.bfloat16);k=torch.randn(8,24,dtype=torch.bfloat16);v=k*0.5
    for tp in (2,8):
      for rank in range(tp):
        nq=192//tp;nk=8//min(tp,2);rep=max(tp//2,1)
        p=param(torch.empty(nq+2*nk,24,dtype=torch.bfloat16),rank,tp)
        m=layer(p)
        for scale in (1,0.5):
          for name,src,off,sz in (("q",q,0,nq),("k",k,nq,nk),("v",v,nq+nk,nk)):
            p.load_qkv_weight(src*scale,shard_id=name,shard_offset=off,shard_size=sz,num_heads=rep)
          expected=torch.cat((q[rank*nq:(rank+1)*nq],k[(rank//rep)*nk:(rank//rep+1)*nk],v[(rank//rep)*nk:(rank//rep+1)*nk]))*scale
          assert torch.equal(p,expected)
          original_id=id(p);pack_linear(m)
          assert id(m.weight)==original_id and m.weight.input_dim==1 and m.weight.output_dim==0
          x=torch.randn(3,24,dtype=torch.bfloat16)*0.1
          torch.testing.assert_close(m.quant_method.apply(m,x),torch.nn.functional.linear(x,expected),rtol=0.02,atol=0.02)

def test_core_merged_and_row_loaders_after_nn():
    torch.manual_seed(8)
    gate=torch.randn(32,24,dtype=torch.bfloat16);up=gate*0.5
    row=torch.randn(12,32,dtype=torch.bfloat16)
    for tp in (2,8):
      for rank in range(tp):
        n=32//tp
        p=param(torch.empty(2*n,24,dtype=torch.bfloat16),rank,tp);m=layer(p)
        # Loading after packing must preserve original Core dimensional metadata.
        pack_linear(m)
        p.load_merged_column_weight(gate,shard_offset=0,shard_size=n)
        p.load_merged_column_weight(up,shard_offset=n,shard_size=n)
        assert torch.equal(p,torch.cat((gate[rank*n:(rank+1)*n],up[rank*n:(rank+1)*n])))
        p=param(torch.empty(12,n,dtype=torch.bfloat16),rank,tp);m=layer(p);pack_linear(m)
        p.load_row_parallel_weight(row)
        assert torch.equal(p,row[:,rank*n:(rank+1)*n])
        x=torch.randn(3,n,dtype=torch.bfloat16)*0.1
        torch.testing.assert_close(m.quant_method.apply(m,x),torch.nn.functional.linear(x,row[:,rank*n:(rank+1)*n]),rtol=0.02,atol=0.02)


@pytest.mark.parametrize("introspecting_saver", [False, True])
def test_worker_sharded_export_and_core_reload_preserve_live_nn_weights(
    tmp_path, monkeypatch, introspecting_saver,
):
    from hcu_vllm_das.glm4_nn import _install_sharded_state_export
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader import ShardedStateLoader
    from vllm.v1.worker.gpu_worker import Worker

    torch.manual_seed(14)
    expected = torch.randn(6, 4, dtype=torch.bfloat16)
    bias = torch.randn(6, dtype=torch.bfloat16)
    model = torch.nn.Module()
    model.projection = layer(param(expected.clone(), 0, 1))
    model.projection.bias = torch.nn.Parameter(bias.clone())
    if introspecting_saver:
        original_save = ShardedStateLoader.save_model

        def save_after_qwen_selection(exported_model, path, pattern=None, max_size=None):
            parameters = dict(exported_model.named_parameters(remove_duplicate=False))
            assert parameters == dict(model.named_parameters(remove_duplicate=False))
            assert not any(getattr(parameter, "_hcu_qwen2_nn_layout", False)
                           for parameter in parameters.values())
            return original_save(exported_model, path, pattern, max_size)

        monkeypatch.setattr(ShardedStateLoader, "save_model", staticmethod(save_after_qwen_selection))
    pack_linear(model.projection)
    weight = model.projection.weight
    pointer, loader = weight.data_ptr(), weight.weight_loader
    worker = object.__new__(Worker)
    worker.model_runner = NS(model=model)
    _install_sharded_state_export(worker)
    exporter = worker.save_sharded_state.__func__
    _install_sharded_state_export(worker)
    assert worker.save_sharded_state.__func__ is exporter
    monkeypatch.setattr(ShardedStateLoader, "_render_default_pattern", staticmethod(
        lambda pattern=None, *, part: f"model-rank-0-part-{part}.safetensors",
    ))

    worker.save_sharded_state(str(tmp_path), max_size=expected.numel() * expected.element_size())

    assert model.projection.weight is weight
    assert weight.data_ptr() == pointer and weight.stride() == (1, 6)
    assert weight.weight_loader is loader
    assert model.state_dict()["projection.weight"].data_ptr() == pointer
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    restored = torch.nn.Module()
    restored.projection = layer(param(torch.empty_like(expected), 0, 1))
    restored.projection.bias = torch.nn.Parameter(torch.empty_like(bias))
    checkpoint_loader = ShardedStateLoader(LoadConfig(load_format="sharded_state"))
    checkpoint_loader.load_weights(restored, NS(model=str(tmp_path), model_weights=None))
    torch.testing.assert_close(restored.projection.weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.projection.bias, bias, rtol=0, atol=0)
    pack_linear(restored.projection)
    inputs = torch.randn(3, 4, dtype=torch.bfloat16)
    torch.testing.assert_close(
        restored.projection.quant_method.apply(restored.projection, inputs, bias),
        torch.nn.functional.linear(inputs, expected, bias), rtol=0.02, atol=0.02,
    )


def test_checkpoint_view_does_not_replace_live_state_dict_tensors():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    model = torch.nn.Module()
    model.projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    pack_linear(model.projection)
    weight = model.projection.weight
    snapshot = _LogicalCheckpoint(model).state_dict()["projection.weight"]
    assert snapshot.is_contiguous() and snapshot.device.type == "cpu"
    assert snapshot.data_ptr() != weight.data_ptr()
    torch.testing.assert_close(snapshot, weight, rtol=0, atol=0)
    replacement = torch.randn_like(weight)
    with torch.no_grad():
        model.state_dict()["projection.weight"].copy_(replacement)
    torch.testing.assert_close(weight, replacement, rtol=0, atol=0)
    assert weight.stride() == (1, 6)


def test_checkpoint_view_preserves_named_parameter_options_and_aliases():
    from hcu_vllm_das.glm4_nn import _LogicalCheckpoint

    model = torch.nn.Module()
    model.projection = layer(param(torch.randn(6, 4, dtype=torch.bfloat16), 0, 1))
    model.alias = model.projection
    pack_linear(model.projection)
    checkpoint = _LogicalCheckpoint(model)
    for recurse in (False, True):
        for remove_duplicate in (False, True):
            options = dict(prefix="model", recurse=recurse, remove_duplicate=remove_duplicate)
            expected = dict(model.named_parameters(**options))
            actual = dict(checkpoint.named_parameters(**options))
            assert actual.keys() == expected.keys()
            assert all(actual[name] is parameter for name, parameter in expected.items())


def test_sharded_export_refuses_foreign_instance_override():
    from hcu_vllm_das.glm4_nn import _install_sharded_state_export

    worker = NS(save_sharded_state=lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="foreign sharded-state exporter"):
        _install_sharded_state_export(worker)
