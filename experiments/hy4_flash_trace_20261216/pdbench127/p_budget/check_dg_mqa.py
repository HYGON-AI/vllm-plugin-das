"""GFX938 differential check for p4dmap, for use on a reserved, idle device."""
import argparse
from contextlib import redirect_stdout
import sys
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import time

import torch

if __package__:
    from .mqa_module import load_scorer
else:
    from mqa_module import load_scorer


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
def case(mod, api, reference, select, rows, width, requests, stride, repeats, *, control=None,
         step_type=None, device=None):
    if device is None:
        device=torch.device('cuda', torch.cuda.current_device())
    cols=width//64
    private=(cols+15)//16
    pages=1+cols+(requests-1)*private
    if device.type=='cuda' and torch.cuda.mem_get_info()[0] < (pages+1)*stride+(2<<30):
        raise RuntimeError('insufficient free memory')
    raw=torch.empty((pages+1,stride),device=device,dtype=torch.uint8)[1:,:8448]
    cache=raw.view(pages,64,132)
    raw[:,:8192].copy_((torch.randn((pages,8192),device=device)*0.5).to(torch.float8_e4m3fn).view(torch.uint8))
    raw[:,8192:].copy_((torch.rand((pages,64),device=device)*0.25+0.1).view(torch.uint8))
    table=torch.arange(cols,dtype=torch.int32,device=device).repeat(requests,1)
    table[:,-private:]+=torch.arange(requests,dtype=torch.int32,device=device)[:,None]*private
    table=1+torch.randperm(pages-1,device=device,dtype=torch.int32)[table]
    segments=requests
    if control is not None:
        if step_type is None:
            raise ValueError('need both staged step implementations')
        table=table.repeat_interleave(2,dim=0)
        segments*=2
    table=torch.nn.functional.pad(table,(0,1280-cols),value=-1)[:,:cols]
    owner=torch.arange(rows,device=device)*segments//rows
    if control is not None and (rows,width,requests)==(2562,76672,3):
        # Two whole requests and one partial in a 40960-token step. Equal
        # thirds would incorrectly make every half fit the 437-row chunk.
        sizes=[556,556,556,556,169,169]
        owner=torch.tensor([i for i,n in enumerate(sizes) for _ in range(n)],device=device)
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

    options={'dg_prefix':mod} if control is None else {'dg_split':control,'dg_joined':mod}

    def candidate(name,mapping,step=None):
        kw={} if step is None else {'step':step}
        result,calls=options[name].score_deepgemm(
            api,q,cache,weights,mapping,owner,upper,width,chunk,select,**kw)
        if calls==0:
            raise RuntimeError('no DeepGEMM launches')
        return result,calls

    def verify(mapping):
        ref=stock()
        outputs={}
        launches={}
        for name in options:
            outputs[name],launches[name]=candidate(name,mapping)
        for name,result in outputs.items():
            if not torch.equal(ref,result):
                different=(ref!=result).any(1)
                first=different.nonzero()[0].item()
                print(json.dumps(dict(error='Top511 mismatch',rows=rows,width=width,
                      path=name,first=first,upper=upper[first].item(),owner=owner[first].item(),
                      differing_rows=different.sum().item(),calls=launches,
                      split_equals_joined=(torch.equal(outputs['dg_split'],outputs['dg_joined'])
                                           if control is not None else None),
                      aiter=ref[first].tolist(),candidate=result[first].tolist())),flush=True)
                raise RuntimeError(f'{name} Top511 mismatch, first row {first}')
        return ref,launches

    expected,launches=verify(table)
    paths={'aiter':stock}
    for name in options:
        paths[name]=lambda key=name: candidate(key,table)[0]
        if step_type is not None:
            state=step_type(upper,object(),0,lambda x,m:x)
            reused=lambda key=name,step=state: candidate(key,table,step)[0]
            if not torch.equal(reused(),expected) or not torch.equal(reused(),expected):
                raise RuntimeError('cached step does not match AITER')
            paths[name+'_reused']=reused
    if control is not None and launches['dg_joined'] >= launches['dg_split']:
        raise RuntimeError('paired PCP layout did not reduce scoring launches')
    timings=benchmark(paths,repeats)
    # Keep the original valid reference table while poisoning the test path.
    upper[owner==0]//=2
    upper[:9]=torch.tensor([0,1,63,64,65,510,511,512,513],device=device)
    upper[-1]=width
    maxima=upper.new_zeros(segments)
    maxima.scatter_reduce_(0,owner,upper,reduce='amax',include_self=True)
    invalid=torch.arange(cols,device=device)[None,:]*64>=maxima[:,None]
    verify(table.masked_fill(invalid,-1))
    verify(table.masked_fill(invalid,pages+123))
    return dict(rows=rows,width=width,requests=requests,stride=stride,exact_top511=True,
                timings=timings,segments=segments,launches=launches,seed=8345)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path,help='staged indexpool_deepgemm.py')
    p.add_argument('--paired-control',type=Path,help='compare p4jmap against p4drmap with two segments per request')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--repeat',type=int,default=7)
    args=p.parse_args()
    if args.repeat<1:
        p.error('repeat must be positive')
    torch.cuda.set_device(args.device)
    props=torch.cuda.get_device_properties(args.device)
    version=importlib.metadata.version('deepgemm')
    if version!='2.1.0+dtk2610.torch2130.2612161609.gef0832' or props.gcnArchName.split(':')[0]!='gfx938':
        raise RuntimeError('check wheel and GPU')
    import aiter
    if getattr(getattr(aiter,'paged_mqa_logits',None),'supports_page_stride',False) is not True:
        raise RuntimeError('AITER reference would fall back for strided KV pages')
    import deepgemm
    from hcu_adapter.kernels.indexer_topk_lightop import select_indexpool_groups
    from hcu_adapter.kernels.vllm_paged_mqa_aiter import fp32_paged_mqa_logits
    api=(deepgemm.get_paged_mqa_logits_metadata,deepgemm.fp8_fp4_paged_mqa_logits)
    mod=load_scorer(args.source)
    control=step_type=None
    checksums={str(args.source):hashlib.sha256(args.source.read_bytes()).hexdigest()}
    if args.paired_control:
        ctrl=args.paired_control
        child=args.source.with_name('indexpool_prefix_plan.py')
        step=ctrl.with_name('pcp_index_step.py')
        if (not child.is_file() or not hasattr(mod,'score_plan') or
                args.source.with_name(step.name).read_bytes()!=step.read_bytes()):
            raise RuntimeError('expected p4jmap and p4drmap with matching step code')
        for path in (ctrl,child,step):
            checksums[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        control=load_scorer(ctrl)
        if hasattr(control,'score_plan'):
            raise RuntimeError('expected separate-segment control')
        step_type=load_scorer(step).IndexStep
    print(json.dumps(dict(torch=torch.__version__,files=checksums,deepgemm=version,arch=props.gcnArchName,
                         sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())),flush=True)
    for rows,width,n in [(298,25920,1),(1482,25920,5),(1112,76672,1),(2562,76672,3)]:
        torch.manual_seed(8345)
        with redirect_stdout(sys.stderr):
            result=case(mod,api,fp32_paged_mqa_logits,select_indexpool_groups,rows,
                        width,n,2015232,args.repeat,control=control,step_type=step_type)
        print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
