"""CPU contracts using real Core parameter loaders, not copied sharding."""
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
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
