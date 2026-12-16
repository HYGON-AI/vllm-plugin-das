"""Check the candidate leaf loaded beside the installed package, with isolated GPU graphs."""
from probe_fp8 import *
import gc, importlib.util, sys, os
from types import SimpleNamespace as S
from pathlib import Path
from hcu_vllm_das.models.hy_v4_flash.swa import FlashWindowIndexer,window_indices
from hcu_vllm_das.models.hy_v4_flash.flashmla_ops import FlashMLAOps

name='hcu_vllm_das.models.hy_v4_flash._h32_candidate'
spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash' / 'sparse_backend.py')
m=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=m
spec.loader.exec_module(m)
assert props.multi_processor_count==64,props
print('Candidate file',m.__file__,flush=True)
for flag in ('HCU_HY4_FLASH_P_H32','HCU_HY4_FLASH_D_H32','HCU_HY4_FLASH_D_SWA_K512'):
    os.environ[flag]='1'

def config(d):
    return S(additional_config={'hy4_flash_supernode16':True},
        parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1,enable_expert_parallel=True,
                          prefill_context_parallel_size=1 if d else 16,
                          decode_context_parallel_size=1,data_parallel_size=16 if d else 1),
        kv_transfer_config=S(kv_role='kv_consumer' if d else 'kv_producer'),
        attention_config=S(hisparse_config=None),
        speculative_config=S(method='dfly',num_speculative_tokens=5) if d else None)

@torch.inference_mode()
def check(rows,window):
    d=rows<=128
    heads=64 if window else 32
    pages=512
    cache=cache_pages(pages).squeeze(-2)
    qbuf=torch.randn(1,rows,64,576,dtype=torch.bfloat16,device=device)*0.125
    q=qbuf[:,:,:heads]
    sink=torch.linspace(-1,1,heads,dtype=torch.float32,device=device)
    buffer=torch.full((rows,2048),-1,dtype=torch.int32,device=device)
    owner=FlashWindowIndexer(512,buffer,'probe') if window else None
    def activity(update):
        if not window:
            mat=make_indices(rows,pages)
            if update:
                mat[0,0]=torch.arange(2048,device=device)
            return mat
        pos=torch.arange(rows,dtype=torch.int64,device=device)+1024
        edge=([-1,0,1,511,512,513,2047,4095] if not update else [3000,-1,511,4000,0,1,8192])[:rows]
        pos[:len(edge)] = torch.tensor(edge,device=device)
        logical=window_indices(pos,512,2048)
        buffer.copy_(logical)
        return torch.where(logical>=0, ((logical//64*17+3)%pages)*64+logical%64,-1).unsqueeze(0)
    ids=activity(False)
    def make_impl(active):
        impl=m.FlashSparseImpl.__new__(m.FlashSparseImpl)
        impl._hcu_ops=FlashMLAOps(vendor.flash_mla_sparse_fwd,vendor.flash_mla_with_kvcache,vendor.get_mla_metadata,vendor.__name__,False)
        impl._hcu_window_device=impl._hcu_small_head_device=device
        impl._hcu_pcp_swa_k512=False
        impl._hcu_p_h32=impl._hcu_d_h32=impl._hcu_d_swa_k512=False
        impl.num_heads=heads
        impl.kv_cache_dtype='fp8_ds_mla'
        impl._indexer=owner
        impl.fp8_decode_padded_heads=64
        impl.softmax_scale=576**-.5
        impl.sinks=sink
        if active:
            impl._configure_supernode_fp8(config(d),not d)
        assert impl._use_window_fp8_prefix(q,cache,ids)==(window and active)
        assert impl._use_fp8_small_heads(q,cache,ids)==(not window and active)
        return impl
    old,new=make_impl(False),make_impl(True)
    md=m.FlashMLASparseMetadata.FP8KernelMetadata(scheduler_metadata=vendor.get_mla_metadata()[0],
          dummy_block_table=torch.empty((1,1),dtype=torch.int32,device=device),
          cache_lens=torch.full((1,),327680,dtype=torch.int32,device=device))
    def call(impl):
        return impl._fp8_flash_mla_kernel(q,cache,ids,md)
    def compare(left,right):
        results={}
        for key,u,v in zip(('out','lse'),left,right):
            assert u.shape==v.shape
            torch.testing.assert_close(u,v,rtol=.01,atol=.001,equal_nan=False)
            results[key]=dict(exact=bool(torch.equal(u,v)),max_abs=float((u.float()-v.float()).abs().masked_fill(~torch.isfinite(u),0.).max()))
        return results
    orig=ids.clone()
    eager=compare(call(old),call(new))
    assert torch.equal(orig,ids)
    assert md.scheduler_metadata.config.topk==2048
    if d:
        graphs={}
        for impl in [old,new]:
            for _ in range(3):
                call(impl)
            torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outputs=call(impl)
            graphs[impl]=(g,outputs)
        gc.collect()
        ids.copy_(activity(True))
        qbuf.mul_(-.5)
        sink.add_(.75)
        orig=ids.clone()
        ref=call(old)
        replay=[]
        for impl in [old,new]:
            g,out=graphs[impl]
            g.replay()
            replay.append(compare(ref,out))
        assert torch.equal(orig,ids)
        assert md.scheduler_metadata.config.topk==2048
        perf=measure({'old':graphs[old][0].replay,'new':graphs[new][0].replay})
    else:
        replay=None
        perf=measure({'old':lambda:call(old),'new':lambda:call(new)})
    print('RESULT',json.dumps(dict(T=rows,layer='swa' if window else 'dsa',
            eager=eager,graph_replay=replay,ms=perf,speedup=round(perf['old']/perf['new'],4))),flush=True)

for rows in a.sizes:
    check(rows,False)
    if rows<=128:
        check(rows,True)
