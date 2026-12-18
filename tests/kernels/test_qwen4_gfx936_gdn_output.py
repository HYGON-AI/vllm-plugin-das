# SPDX-License-Identifier: Apache-2.0
"""GPU wrapper/dispatch tests; these are not formal inference benchmarks."""
import importlib
from types import SimpleNamespace
import pytest
import torch
from vllm.triton_utils import triton
from hcu_vllm_das.qwen4 import low_latency_gfx936_gdn_output as candidate

om=importlib.import_module('vllm.third_party.flash_linear_attention.ops.chunk_o')
original=om.chunk_fwd_kernel_o
raw=original
while not isinstance(raw,triton.runtime.jit.JITFunction):raw=raw.fn


def inputs(rows,offset=7):
    nreq=16;lengths=[rows//nreq]*nreq;lengths[0]-=offset;lengths[-1]+=offset
    bounds=[0]
    for n in lengths:bounds.append(bounds[-1]+n)
    ci=torch.tensor([(i,j) for i,n in enumerate(lengths) for j in range(triton.cdiv(n,64))],dtype=torch.int32,device='cuda')
    cu=torch.tensor(bounds,dtype=torch.int32,device='cuda')
    q=torch.randn((1,rows,16,128),device='cuda',dtype=torch.bfloat16)
    k=torch.randn_like(q);v=torch.randn((1,rows,32,128),device='cuda',dtype=torch.bfloat16)
    h=torch.randn((1,len(ci),32,128,128),device='cuda',dtype=torch.bfloat16)
    g=torch.cat([torch.arange(n,device='cuda')%64 for n in lengths]).float()
    g=(-g*.03)[None,:,None].expand(1,rows,32).contiguous()
    return q,k,v,h,g,cu,ci


def direct(values,out):
    q,k,v,h,g,cu,ci=values
    return raw[(2,len(ci),32)](q,k,v,h,g,out,cu,ci,128**-.5,
        T=q.shape[1],H=32,Hg=16,K=128,V=128,BT=64,BK=64,BV=64,
        USE_G=True,IS_VARLEN=True,num_warps=4,num_stages=2)


@pytest.fixture
def profile():
    obj=candidate.ChunkOLaunch(original)
    cache=dict(obj.autotuner.cache)
    # Explicitly seed the qualified policy in this isolated test process only.
    key=(32,128,128,64,*[str(x) for x in [torch.bfloat16]*4+[torch.float32,torch.bfloat16,torch.int32,torch.int32]])
    obj.autotuner.cache[key]=triton.Config({'BK':64,'BV':64},num_warps=4,num_stages=2)
    yield obj
    obj.autotuner.cache.clear();obj.autotuner.cache.update(cache)


@pytest.mark.parametrize('rows',[1024,2048,8192])
def test_native_wrapper_exact_and_external_output(rows,profile,monkeypatch):
    torch.manual_seed(rows);values=inputs(rows);q,k,v,h,g,cu,ci=values
    expected=torch.empty_like(v);direct(values,expected)
    storage=torch.full((v.numel()+31,),17.,device='cuda',dtype=v.dtype)
    monkeypatch.setattr(om,'chunk_fwd_kernel_o',profile)
    got=om.chunk_fwd_o(q,k,v,h,g=g,cu_seqlens=cu,chunk_indices=ci,core_attn_out=storage)
    torch.cuda.synchronize()
    assert got.data_ptr()==storage.data_ptr()
    assert bool((storage[v.numel():]==17.).all())
    assert torch.equal(got,expected)
    assert candidate.audit()['enabled']
    assert candidate.audit()['counts']['native_body_128x128']>0
    assert candidate.audit()['extra_persistent_gpu_bytes']==0


@pytest.mark.parametrize('rows',[1024,8192])
def test_metadata_and_input_changes_graph_exact(rows,profile,monkeypatch):
    values=inputs(rows);q,k,v,h,g,cu,ci=values
    out=torch.empty_like(v);expected=torch.empty_like(v)
    monkeypatch.setattr(om,'chunk_fwd_kernel_o',profile)
    def call():return om.chunk_fwd_o(q,k,v,h,g=g,cu_seqlens=cu,chunk_indices=ci,core_attn_out=out.view(-1))
    for _ in range(3):call()
    torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):captured=call()
    for salt,offset in enumerate([3,5,9]):
        torch.manual_seed(salt);new=inputs(rows,offset=offset)
        assert new[6].shape==ci.shape
        for x,y in zip(values,new):x.copy_(y)
        direct(values,expected);out.fill_(float('nan'));graph.replay();torch.cuda.synchronize()
        assert captured.data_ptr()==out.data_ptr()
        assert torch.equal(out,expected) and bool(torch.isfinite(out).all())


class SpyOriginal:
    def __init__(self):self.fn=original;self.calls=[]
    def __getitem__(self,grid):
        def launch(*args,**kwargs):self.calls.append((grid,args,kwargs));return 'delegated'
        return launch


def test_cache_and_layout_fallbacks_preserve_arguments(profile):
    values=inputs(1024);q,k,v,h,g,cu,ci=values;out=torch.empty_like(v)
    spy=SpyOriginal();obj=candidate.ChunkOLaunch(spy)
    cache=obj.autotuner.cache
    calls=[dict(T=1024,H=32,Hg=16,K=128,V=128,BT=64,USE_G=False),dict(T=1024,H=32,Hg=16,K=128,V=128,BT=64,num_stages=3)]
    for options in calls:
        assert obj[(2,len(ci),32)](q,k,v,h,g,out,cu,ci,128**-.5,**options)=='delegated'
        assert spy.calls[-1][2]==options
    cache.clear()
    assert obj[(2,len(ci),32)](q,k,v,h,g,out,cu,ci,128**-.5,T=1024,H=32,Hg=16,K=128,V=128,BT=64)=='delegated'
    assert len(spy.calls)==3


def config(tp=1):
    from hcu_vllm_das.qwen4.ct_w4a8 import Qwen4CTW4A8Config
    return SimpleNamespace(quant_config=Qwen4CTW4A8Config.__new__(Qwen4CTW4A8Config),lora_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp,enable_expert_parallel=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=['Qwen4ExpForConditionalGeneration'])))


def test_enable_is_gated_and_idempotent(monkeypatch):
    import vllm.config
    monkeypatch.setattr(om,'chunk_fwd_kernel_o',original)
    monkeypatch.setenv('HCU_QWEN4_GFX936_GDN_OUTPUT','0')
    assert candidate.enable(torch.nn.Module(),torch.bfloat16) is False
    assert om.chunk_fwd_kernel_o is original
    monkeypatch.setenv('HCU_QWEN4_GFX936_GDN_OUTPUT','1')
    monkeypatch.setattr(vllm.config,'get_current_vllm_config_or_none',lambda:config(tp=2))
    assert candidate.enable(torch.nn.Module(),torch.bfloat16) is False
    monkeypatch.setattr(vllm.config,'get_current_vllm_config_or_none',lambda:config())
    assert candidate.enable(torch.nn.Module(),torch.bfloat16) is True
    first=om.chunk_fwd_kernel_o
    assert isinstance(first,candidate.ChunkOLaunch)
    assert candidate.enable(torch.nn.Module(),torch.bfloat16) is True
    assert om.chunk_fwd_kernel_o is first
