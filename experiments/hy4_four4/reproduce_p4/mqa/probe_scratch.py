# SPDX-License-Identifier: Apache-2.0
"""Run next to a staged day29_scratch directory, on an isolated gfx938."""
import json
import os
import statistics
import time
import torch
from deepgemm import get_paged_mqa_logits_metadata
from day29_scratch.indexpool_prefix_plan import score_plan, plan_pages
from day29_scratch.mqa_rank_top511 import _FAST4_COUNTS


@torch.inference_mode()
def case(width, sizes, chunk):
    pages = width // 64
    rows = sum(sizes)
    dev = 'cuda'
    raw = torch.zeros((pages+1,8448),device=dev,dtype=torch.uint8)
    keys = torch.randn(pages,64,128,device=dev).to(torch.float8_e4m3fn)
    raw[1:,:8192].copy_(keys.view(torch.uint8).reshape(pages,8192))
    scales = torch.linspace(.005,.03,width,device=dev).reshape(pages,64)
    raw[1:,8192:].copy_(scales.view(torch.uint8).reshape(pages,256))
    cache = raw.view(pages+1,64,132)
    table = torch.arange(1,pages+1,device=dev,dtype=torch.int32)[None,:].repeat(len(sizes),1)
    for i in range(1,len(sizes)):
        table[i] = table[i].roll(i)
    owner = torch.repeat_interleave(torch.arange(len(sizes),device=dev),torch.tensor(sizes,device=dev),output_size=rows)
    q = torch.randn(rows,1,16,128,device=dev).to(torch.float8_e4m3fn)
    weights = torch.rand(rows,16,device=dev)*.1
    upper = torch.randint(width-1600,width+1,(rows,),device=dev,dtype=torch.int32)
    upper[:10] = torch.tensor([0,1,15,16,63,64,510,511,512,width], device=dev)
    plan = tuple(plan_pages(table,owner,upper,pages+1,torch.arange(pages,device=dev,dtype=torch.int32)))
    def run():
        return score_plan((get_paged_mqa_logits_metadata,None),q,cache,weights,upper,width,chunk,None,plan)
    timings = {m:[] for m in ('off','meta','reuse')}
    for rep in range(4):
        if rep == 2:
            weights.neg_()
        os.environ['HY4_MQA_SCRATCH']='off'
        ref, calls = run()
        for mode in list(timings)[::1 if rep%2==0 else -1]:
            os.environ['HY4_MQA_SCRATCH']=mode
            for _ in range(2):
                got, n = run()
                assert n == calls and torch.equal(got,ref), (mode,rep,n,calls)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for _ in range(10):
                run()
            torch.cuda.synchronize()
            timings[mode].append([round(100*(time.perf_counter()-start),4),round((torch.cuda.max_memory_allocated()-begin)/2**20,2)])
    assert _FAST4_COUNTS
    print(json.dumps(dict(width=width,sizes=sizes,chunk=chunk,calls=calls,exact=True,ms_mib=timings,
                          median_ms={m:statistics.median(i[0] for i in t) for m,t in timings.items()})))


if __name__=='__main__':
    assert torch.cuda.device_count()==1 and os.environ['HCU_HY4_FLASH_MQA_RANK_EPILOGUE']=='1'
    torch.manual_seed(1229)
    case(25920,[1168,1176,1186,587,303],1294)
    case(25472,[123,1153,1298,519,1801],1294)
    case(76672,[437,121,1203],437)
