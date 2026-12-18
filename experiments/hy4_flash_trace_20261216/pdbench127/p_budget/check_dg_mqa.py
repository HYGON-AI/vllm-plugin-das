"""GFX938 differential check for p4dmap, for use on a reserved, idle device."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import random
import statistics
import time

import torch


def benchmark(paths, repeats):
    for _ in range(3):
        for run in paths.values():
            run()
    torch.cuda.synchronize()
    samples={name:[] for name in paths}
    rng=random.Random(2601)
    for _ in range(repeats):
        for name in rng.sample(list(paths),len(paths)):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start=time.perf_counter()
            a.record()
            paths[name]()
            b.record()
            b.synchronize()
            samples[name].append(dict(wall_ms=(time.perf_counter()-start)*1000,
                                      gpu_span_ms=a.elapsed_time(b)))
    return {k:dict(samples=v,wall_median_ms=statistics.median(x['wall_ms'] for x in v))
            for k,v in samples.items()}


@torch.inference_mode()
def case(mod, api, reference, select, rows, width, requests, stride, repeats):
    device=torch.device('cuda', torch.cuda.current_device())
    cols=width//64
    private=(cols+15)//16
    pages=1+cols+(requests-1)*private
    if torch.cuda.mem_get_info()[0] < (pages+1)*stride+(2<<30):
        raise RuntimeError('insufficient free memory')
    raw=torch.empty((pages+1,stride),device=device,dtype=torch.uint8)[1:,:8448]
    cache=raw.view(pages,64,132)
    raw[:,:8192].copy_((torch.randn((pages,8192),device=device)*0.5).to(torch.float8_e4m3fn).view(torch.uint8))
    raw[:,8192:].copy_((torch.rand((pages,64),device=device)*0.25+0.1).view(torch.uint8))
    table=torch.arange(cols,dtype=torch.int32,device=device).repeat(requests,1)
    table[:,-private:]+=torch.arange(requests,dtype=torch.int32,device=device)[:,None]*private
    table=1+torch.randperm(pages-1,device=device,dtype=torch.int32)[table]
    table=torch.nn.functional.pad(table,(0,1280-cols),value=-1)[:,:cols]
    owner=torch.arange(rows,device=device)*requests//rows
    upper=width-1-torch.arange(rows,device=device,dtype=torch.int32)%min(width//4,1500)
    q=(torch.randn(rows,1,16,128,device=device)*0.25).to(torch.float8_e4m3fn)
    weights=torch.randn(rows,16,device=device)*0.01
    chunk=(1<<25)//width

    def stock():
        q32=torch.nn.functional.pad(q.view(torch.uint8),(0,0,0,16)).view(q.dtype)
        w32=torch.nn.functional.pad(weights,(0,16))
        out=[]
        for start in range(0,rows,chunk):
            sl=slice(start,start+chunk)
            lens=upper[sl].clamp_min(1)[:,None].contiguous()
            logits=reference((q32[sl],None),cache.unsqueeze(2),w32[sl],lens,table[owner[sl]],None,width)
            groups=select(logits,upper[sl],511)
            if groups is None:
                raise RuntimeError('native Top511 unavailable')
            out.append(groups)
            del logits
        return torch.cat(out)

    def candidate(mapping):
        result,calls=mod.score_deepgemm(api,q,cache,weights,mapping,owner,upper,width,chunk,select)
        if calls==0:
            raise RuntimeError('no DeepGEMM launches')
        return result

    def verify(mapping):
        ref=stock()
        result=candidate(mapping)
        if not torch.equal(ref,result):
            different=(ref!=result).any(1)
            raise RuntimeError(f'Top511 mismatch in {different.sum().item()}/{rows} rows, '
                               f'first row {different.nonzero()[0].item()}')
    verify(table)
    timings=benchmark({'aiter':stock,'dg_prefix':lambda:candidate(table)}, repeats)
    # Keep the original valid reference table while poisoning the test path.
    upper[owner==0]//=2
    upper[:9]=torch.tensor([0,1,63,64,65,510,511,512,513],device=device)
    upper[-1]=width
    maxima=upper.new_zeros(requests)
    maxima.scatter_reduce_(0,owner,upper,reduce='amax',include_self=True)
    invalid=torch.arange(cols,device=device)[None,:]*64>=maxima[:,None]
    verify(table.masked_fill(invalid,-1))
    verify(table.masked_fill(invalid,pages+123))
    return dict(rows=rows,width=width,requests=requests,stride=stride,exact_top511=True,
                timings=timings,seed=8345)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='staged indexpool_deepgemm.py')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--repeat',type=int,default=7)
    args=p.parse_args()
    torch.cuda.set_device(args.device)
    props=torch.cuda.get_device_properties(args.device)
    version=importlib.metadata.version('deepgemm')
    if version!='2.1.0+dtk2610.torch2130.2612161609.gef0832' or props.gcnArchName.split(':')[0]!='gfx938':
        raise RuntimeError('check wheel and GPU')
    import deepgemm
    from hcu_adapter.kernels.indexer_topk_lightop import select_indexpool_groups
    from hcu_adapter.kernels.vllm_paged_mqa_aiter import fp32_paged_mqa_logits
    api=(deepgemm.get_paged_mqa_logits_metadata,deepgemm.fp8_fp4_paged_mqa_logits)
    spec=importlib.util.spec_from_file_location('dg_mqa',args.source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(json.dumps(dict(torch=torch.__version__,deepgemm=version,arch=props.gcnArchName,
                         sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())),flush=True)
    for rows,width,n in [(298,25920,1),(1482,25920,5),(1112,76672,1),(2562,76672,3)]:
        torch.manual_seed(8345)
        print(json.dumps(case(mod,api,fp32_paged_mqa_logits,select_indexpool_groups,rows,
                              width,n,2015232,args.repeat)),flush=True)


if __name__=='__main__':
    main()
