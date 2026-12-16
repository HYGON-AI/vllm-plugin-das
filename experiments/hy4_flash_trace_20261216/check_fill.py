"""Isolated D graph benchmark. Use real FlashWindowIndexer and existing fused producer."""
import os
os.environ.setdefault('HCU_ADAPTER_HOST','vllm')
os.environ.setdefault('VLLM_PLUGINS','hcu_adapter')
from probe_fp8 import *
import importlib.util,os,sys
from types import SimpleNamespace as S
from pathlib import Path
from hcu_vllm_das.models.hy_v4_flash.fused_swa import try_fill_window_indices
name='hcu_vllm_das.models.hy_v4_flash._swa_candidate'
spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash' / 'swa.py')
m=importlib.util.module_from_spec(spec)
sys.modules[name]=m
spec.loader.exec_module(m)
cfg=S(additional_config={'hy4_flash_supernode16':True},
       parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=1,enable_expert_parallel=True,
                         prefill_context_parallel_size=1, decode_context_parallel_size=1,data_parallel_size=16),
       kv_transfer_config=S(kv_role='kv_consumer'),attention_config=S(hisparse_config=None),
       cache_config=S(cache_dtype='fp8_ds_mla'),speculative_config=S(method='dfly',num_speculative_tokens=5))
m.get_current_vllm_config_or_none=lambda:cfg
from vllm.platforms import current_platform
print("platform",type(current_platform).__module__,m.is_hcu_platform(),props.multi_processor_count,flush=True)
@torch.inference_mode()
def test(T):
    assert T>=6 and T%6==0
    slots=T//6
    starts=torch.arange(0,T+1,6,dtype=torch.int32,device=device)
    lens=torch.full((slots,),309249,dtype=torch.int32,device=device)
    hidden=torch.empty((T,1),dtype=torch.bfloat16,device=device)
    md=S(num_actual_tokens=T,query_start_loc=starts,seq_lens=lens)
    m.get_forward_context=lambda:S(attn_metadata={'probe':md})
    buffers=[torch.empty((T,2048),dtype=torch.int32,device=device) for _ in range(2)]
    graph=[]
    for i in range(2):
        os.environ['HCU_HY4_FLASH_D_FUSED_SWA']=str(i)
        producer=m.FlashWindowIndexer(512,buffers[i],'probe')
        if i:
            assert producer._fill_window is try_fill_window_indices, 'D producer gate did not admit the test config'
            assert try_fill_window_indices(buffers[i],starts,lens,T,512)
        else:
            assert producer._fill_window is None
        for _ in range(4):
            producer(hidden,None,None)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            producer(hidden,None,None)
        graph.append(g)
    tests=0
    for offset in range(7):
        # Exercise empty slots, graph padding beyond starts[-1], and partial windows.
        batch=[max(0,6-((i+offset)%7)) for i in range(slots)] if offset else [6]*slots
        seq=[x+(0,1,500,510,512,513,105985,309249)[(i+offset)%8] for i,x in enumerate(batch)]
        starts[1:].copy_(torch.tensor(batch,device=device,dtype=torch.int32).cumsum(0,dtype=torch.int32))
        lens.copy_(torch.tensor(seq,device=device,dtype=torch.int32))
        for i in range(2):
            buffers[i].fill_(-88-i)
            graph[i].replay()
        assert torch.equal(*buffers), (T,offset)
        assert torch.all(buffers[1][:,512:]==-1).item()
        tests+=1
    starts.copy_(torch.arange(0,T+1,6,dtype=torch.int32,device=device))
    lens.fill_(309249)
    perf=measure({'torch':graph[0].replay,'triton':graph[1].replay})
    print('RESULT',json.dumps(dict(T=T,tests=tests,exact=True,median_ms=perf,speedup=round(perf['torch']/perf['triton'],3))),flush=True)
for n in a.sizes:
    test(n)
