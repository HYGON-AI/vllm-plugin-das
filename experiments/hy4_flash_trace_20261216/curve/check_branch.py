"""Check the candidate leaf loaded beside the installed package, with isolated GPU graphs."""
from probe_fp8 import *
import gc, importlib.util, sys, os
from types import SimpleNamespace as S
from pathlib import Path
from hcu_vllm_das.models.hy_v4_flash.swa import FlashWindowIndexer,window_indices
from hcu_vllm_das.models.hy_v4_flash.flashmla_ops import FlashMLAOps

name='hcu_vllm_das.models.hy_v4_flash._h32_candidate'
spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[3] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/sparse_backend.py')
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

assert torch.cuda.device_count()==1
FLAG='HCU_HY4_FLASH_D_SPLIT66'
@torch.inference_mode()
def check(pages,rows,heads,consumer=True):
    cache=cache_pages(pages).squeeze(-2)
    qbuf=torch.randn((1,rows,64,576),dtype=torch.bfloat16,device=device)*.125
    q=qbuf[:,:,:heads]
    sink=torch.linspace(-1.,1.,heads,device=device,dtype=torch.float32)
    ids=make_indices(rows,pages)
    orig=ids.clone()
    shared=vendor.get_mla_metadata()[0]
    md=m.FlashMLASparseMetadata.FP8KernelMetadata(scheduler_metadata=shared,
          dummy_block_table=torch.empty((1,1),dtype=torch.int32,device=device),
          cache_lens=torch.full((1,),pages*64,dtype=torch.int32,device=device))
    calls=[]
    def audited(**kw):
        calls.append((kw['q'].shape[1],kw['tile_scheduler_metadata']))
        return vendor.flash_mla_with_kvcache(**kw)
    def make(enabled):
        if enabled:os.environ[FLAG]='1'
        else:os.environ.pop(FLAG,None)
        obj=m.FlashSparseImpl.__new__(m.FlashSparseImpl)
        obj._hcu_ops=FlashMLAOps(vendor.flash_mla_sparse_fwd,audited,vendor.get_mla_metadata,vendor.__name__,False)
        obj._hcu_window_device=obj._hcu_small_head_device=device
        obj._hcu_pcp_swa_k512=False
        obj._hcu_p_h32=obj._hcu_d_h32=obj._hcu_d_swa_k512=False
        obj.num_heads=heads
        obj.kv_cache_dtype='fp8_ds_mla'
        obj._indexer=None
        obj.fp8_decode_padded_heads=64
        obj.softmax_scale=576**-.5
        obj.sinks=sink
        obj._configure_supernode_fp8(config(consumer),not consumer)
        assert obj._use_fp8_small_heads(q,cache,ids)==(heads==32)
        assert getattr(obj,'_hcu_d_split66',False)==(enabled and consumer and heads==32)
        return obj
    old,new=make(False),make(True)
    def call(impl):
        calls.clear()
        y=impl._fp8_flash_mla_kernel(q,cache,ids,md)
        active=impl is new and consumer and heads==32 and rows==66
        assert [x for x,_ in calls]==([64,2] if active else [rows])
        if heads==32:assert all(meta is not shared for _,meta in calls)
        if active:assert calls[0][1] is not calls[1][1]
        return y
    errs=[0.,0.]
    exact=[True,True]
    def compare(a0,b0):
        for j,(x,y) in enumerate(zip(a0,b0)):
            assert x.shape==y.shape
            torch.testing.assert_close(x,y,rtol=.01,atol=.001,equal_nan=False)
            exact[j]&=torch.equal(x,y)
            errs[j]=max(errs[j],float((x.float()-y.float()).abs().masked_fill(~x.isfinite(),0.).max()))
    compare(call(old),call(new))
    assert torch.equal(orig,ids)
    graphs={}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for label,impl in [('off',old),('on',new)]:
            for _ in range(3):call(impl)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):out=call(impl)
            graphs[label]=(g,out)
    torch.cuda.current_stream().wait_stream(stream)
    calls.clear()
    gc.collect()
    for i in range(6):
        qbuf.normal_(0,.125)
        ids.copy_(make_indices(rows,pages))
        sink.uniform_(-1.,1.)
        if i%2:
            ids[:,-2,:]=-1
            ids[:,-1,1:]=-1
            ids[:,-3,509:]=-1
            sink[::2]=-torch.inf
        orig=ids.clone()
        ref=call(old)
        for g,out in graphs.values():
            g.replay()
            compare(ref,out)
        assert torch.equal(orig,ids)
    # Time normal workload after exercising empty rows, not a padded 2-row tail.
    sink.uniform_(-1.,1.)
    ids.copy_(make_indices(rows,pages))
    orig=ids.clone()
    times=measure({k:g.replay for k,(g,_) in graphs.items()})
    assert torch.equal(orig,ids)
    print('RESULT',json.dumps(dict(pages=pages,rows=rows,heads=heads,D=consumer,page_step=a.page_step,
          exact=exact,max_abs=errs,median_ms=times)),flush=True)

for pages in (1664,4864):
    check(pages,66,32)
for rows,heads,d in [(60,32,True),(66,64,True),(66,32,False)]:check(512,rows,heads,d)
