# SPDX-License-Identifier: Apache-2.0
"""Native FA wrapper output identity, live metadata, and graph integration."""
import importlib.util
from pathlib import Path
import sys
import types
import pytest
import torch

BASE=Path(__file__).resolve().parents[2]/'adapter_extension/src/hcu_vllm_das/qwen4'
pkg=types.ModuleType('_qsa_flash_qualified');pkg.__path__=[str(BASE)];sys.modules[pkg.__name__]=pkg
import importlib
module=importlib.import_module(pkg.__name__+'.low_latency_gfx936_qsa_flash_attn')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU required')

def inputs(rows,heads):
    torch.manual_seed(615+rows)
    kv=heads//8;pages=8;page=64;dim=256;nreq=4
    storage=torch.randn((pages,page,kv*2,dim),device='cuda',dtype=torch.bfloat16).mul_(.3).to(torch.float8_e4m3fn)
    k=storage[:,:,:kv,:];v=storage[:,:,kv:,:]
    qbuf=torch.randn((rows*2,heads,dim),device='cuda',dtype=torch.bfloat16).mul_(.3)
    q=qbuf[::2];idx=torch.randint(0,page*5,(rows,2051),device='cuda',dtype=torch.int32)
    idx[:,70:100]=-1;idx[:,100:110]=2**31-1;idx[0,:]=-1
    table=torch.randint(0,pages,(nreq,4),device='cuda',dtype=torch.int32);table[2,1]=-1;table[3,2]=pages
    req=torch.arange(rows,device='cuda',dtype=torch.int32)%nreq
    if rows>4:req[3]=-1;req[4]=nreq
    obuf=torch.empty_like(qbuf);out=obuf[::2]
    return q,k,v,idx,table,req,out

@pytest.mark.parametrize('rows',[1,3,17,1024])
@pytest.mark.parametrize('heads',[8,16])
def test_native_wrapper_exact_changed_replay(rows,heads):
    from flash_attn import sparse_gqa_paged_attn_fp8_func as native
    runner=module.FlashPagedAttention()
    q,k,v,idx,table,req,out=inputs(rows,heads)
    ref=torch.empty_like(q)
    def reference():
        return native(q,k,v,idx,table,req,out=ref,k_scale=runner.scale,v_scale=runner.scale,kv_cache_dtype='fp8_e4m3')
    assert runner(q,k,v,idx,table,req,out=out) is out
    reference();torch.testing.assert_close(out,ref,atol=0,rtol=0)
    allocated=runner(q,k,v,idx,table,req)
    assert allocated.shape==q.shape and allocated.dtype==q.dtype
    torch.testing.assert_close(allocated,ref,atol=0,rtol=0)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):runner(q,k,v,idx,table,req,out)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):runner(q,k,v,idx,table,req,out)
    for salt in [1,2,3]:
        q.copy_(torch.randn_like(q)*(.2+salt*.1));req.copy_(req.roll(1));table.copy_(table.roll(1,1));idx.copy_(idx.roll(47,1))
        if rows>1:idx[1,:]=-1 if salt==1 else 0
        runner.scale.fill_(.5 if salt==2 else 1.)
        reference();graph.replay();torch.cuda.synchronize()
        torch.testing.assert_close(out,ref,atol=0,rtol=0)
        assert torch.isfinite(out).all()


def test_dispatch_guard_and_default_unchanged(monkeypatch):
    from vllm.models.qwen4_exp.amd.ops import qsa
    profile=importlib.import_module(pkg.__name__+'.low_latency_gfx936')
    calls=[]
    sentinel=object()
    def original(*args,**kwargs):calls.append(1);return sentinel
    monkeypatch.setenv('HCU_QWEN4_GFX936_QSA_PROFILE','bf16')
    monkeypatch.setenv('HCU_QWEN4_GFX936_QSA_INDEXER_BUCKET','0')
    monkeypatch.setenv('HCU_QWEN4_GFX936_QSA_FLASH_ATTN','1')
    monkeypatch.setattr(qsa,'qsa_sparse_paged_attention',original,raising=False)
    profile.enable_qsa_profile()
    dispatch=qsa.qsa_sparse_paged_attention
    q,k,v,idx,table,req,out=inputs(17,16)
    assert dispatch(q,k,v,idx,table,req,out) is out
    assert not calls
    assert dispatch(q.float(),k,v,idx,table,req,None) is sentinel
    assert len(calls)==1
    assert module.audit()['counts']['native_calls']>0
