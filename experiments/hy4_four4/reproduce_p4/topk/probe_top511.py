#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device, offline benchmark for rank-encoded Top512 -> sorted Top511."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
sys.dont_write_bytecode=True
import torch
from top511_single import _encoded_top511_single
from lightop.fuse_topk_transform import topk_transform_ragged_v2

ROOT=Path(__file__).resolve().parent
MODEL=Path('hcu_vllm_das/models/hy_v4_flash')
SHA='cc5b521876e3aa13f8bd7a9fdf9297da26fcab83cc250bda921e6df189f5122d'


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def reference(src):
    path=src/MODEL/'mqa_rank_top511.py'
    if digest(path)!=SHA:
        raise ValueError('Baseline mqa_rank_top511 differs')
    spec=importlib.util.spec_from_file_location('isolated_mqa_reference',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def run_candidates(ref,x,lens,ids,s0,s1):
    n,width=x.shape
    tail=(width,x.stride(0))
    def base():
        return ref._encoded_top511[(n,)](x,ids,lens,s0,*tail,num_warps=4)
    def cand(mode,warps):
        return lambda: _encoded_top511_single[(n,)](x,ids,lens,s1,*tail,mode,num_warps=warps)
    return {'base':base,**{'m%dw%d'%(m,w):cand(m,w) for m in (0,1) for w in (1,2,4)}}


def check(fn,ref,out):
    out.fill_(-17)
    compiled=fn()
    return dict(diff=int((ref!=out).count_nonzero().item()),
                regs=getattr(compiled,'n_regs',None),spill=getattr(compiled,'n_spills',None))


def edge(ref):
    # Represent encoded bits directly. Includes raw NaN->+inf, raw +inf,
    # encoded -0 for original 0, encoded +0 for original +min-subnormal.
    n,width=32,576
    x=torch.zeros((n,width+5),device='cuda',dtype=torch.float32)[:,:width]
    i=x.view(torch.int32)
    i[0,:].fill_(-2147483648)
    i[0,511]=0
    i[1,:].fill_(-2147483648)
    i[1,511]=0
    i[2,:].fill_(-1-2147483647)
    i[2,0]=0
    i[3,:].fill_(1)
    x[4].fill_(-float('inf'))
    x[5].fill_(float('inf'))
    x[6,:].fill_(-3.25)
    x[7:, :]=torch.randint(-4,5,(n-7,width),device='cuda').float()
    i[8:,:8]=torch.tensor([0x7f800000,0x7f7fffff,-8388608,-2147483648,0,1,
                            -2147483647,-8388609],device='cuda',dtype=torch.int32)
    raw_lens=torch.tensor([512,576,512,576,576,576,576,-1,0,1,510,511,512,513,580,575]*2,
                          device='cuda',dtype=torch.int32)
    lens=raw_lens.clamp(min=0,max=width)
    ids=torch.empty((n,512),device='cuda',dtype=torch.int32)
    s0=torch.empty((n,511),device='cuda',dtype=torch.int32)
    s1=torch.empty_like(s0)
    fns=run_candidates(ref,x,lens,ids,s0,s1)
    tests={}
    topk_transform_ragged_v2(x,lens,out_offsets=torch.zeros_like(lens),out_indices=ids)
    for kind in ('lightop','permuted','duplicates','mixed'):
        if kind=='permuted':
            ids[:]=torch.arange(511,-1,-1,device='cuda',dtype=torch.int32)
        if kind=='duplicates':
            ids[:,1::2]=ids[:,::2].clone()
        if kind=='mixed':
            ids[:]=torch.randint(-128,width+128,ids.shape,device='cuda',dtype=torch.int32)
        fns['base']()
        if kind=='lightop':
            exact=ref.select_rank_encoded(x,raw_lens,producer_encoded=True)
            if not torch.equal(s0,exact):
                raise RuntimeError('LightOp selection changed between two calls')
        if kind=='permuted':
            assert 511 in s0[0].tolist() and 510 not in s0[0].tolist()
            assert 511 not in s0[2].tolist() and 0 in s0[2].tolist()
            assert int((s0[4]!=-1).sum().item())==0
        tests[kind]={}
        for key,fn in fns.items():
            if key=='base':
                continue
            try:
                tests[kind][key]=check(fn,s0,s1)
            except Exception as exc:
                tests[kind][key]={'error':repr(exc)[:500]}
        print('edge',kind,tests[kind],flush=True)
    return tests


def capture(fn,stream):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        fn()
    return g


def time_ms(g,count):
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    g.replay()
    start.record()
    for _ in range(count):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)/count


def bench(ref,stream,n,width,passed,ties):
    x=torch.randn((n,width),device='cuda',dtype=torch.float32)
    if ties:
        x.mul_(3).round_()
    lens=torch.arange(n,dtype=torch.int32,device='cuda')
    lens=width-(lens%257)
    offsets=torch.zeros_like(lens)
    ids=torch.empty((n,512),device='cuda',dtype=torch.int32)
    s0=torch.empty((n,511),device='cuda',dtype=torch.int32)
    s1=torch.empty_like(s0)
    def top():
        topk_transform_ragged_v2(x,lens,out_offsets=offsets,out_indices=ids)
    top()
    fns=run_candidates(ref,x,lens,ids,s0,s1)
    fns['base']()
    checks={k:check(fns[k],s0,s1) for k in passed}
    graphs={k:capture(fn,stream) for k,fn in fns.items()
            if k=='base' or (k in checks and checks[k]['diff']==0)}
    graphs['adaptive_only']=capture(top,stream)
    # Change inputs after graph capture and require matching outputs again.
    for turn in (0,1):
        x[:,:64].mul_(-1.0)
        if turn:
            lens.sub_(17)
        graphs['adaptive_only'].replay()
        graphs['base'].replay()
        for k,g in graphs.items():
            if k in checks:
                s1.fill_(-27)
                g.replay()
                checks[k]['replay%d'%turn]=int((s1!=s0).count_nonzero().item())
    samples={k:[] for k in graphs}
    for i in range(5):
        keys=list(graphs)
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            samples[k].append(time_ms(graphs[k],10 if k=='adaptive_only' else 40))
    elapsed={k:median(v) for k,v in samples.items()}
    print('n',n,'width',width,'ties',ties,'ms',elapsed,'bad',
          [k for k,c in checks.items() if c['diff'] or c.get('replay0') or c.get('replay1')],flush=True)
    return dict(rows=n,width=width,ties=ties,checks=checks,elapsed_ms=elapsed,samples_ms=samples)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if args.out.exists():
        raise ValueError('Expected new output')
    if torch.cuda.device_count()!=1:
        raise ValueError('Expose exactly one isolated device')
    prop=torch.cuda.get_device_properties(0)
    assert prop.gcnArchName.split(':')[0]=='gfx938' and prop.multi_processor_count==64
    torch.manual_seed(512)
    ref=reference(args.src)
    data=dict(src=str(args.src),control_sha=SHA,kernel_sha=digest(ROOT/'top511_single.py'),
              torch=str(torch.__version__),arch=prop.gcnArchName,complete=False,cases=[])
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),torch.inference_mode():
        data['edges']=edge(ref)
        passed=[k for k in data['edges']['lightop']
                if all(v[k].get('diff',-1)==0 for v in data['edges'].values())]
        args.out.write_text(json.dumps(data,indent=2))
        if not passed:
            raise RuntimeError('All candidates failed')
        for n,width,ties in ((118,26112,False),(1168,26112,False),(1172,25920,True),
                             (928,76672,True),(1750,76800,False)):
            data['cases'].append(bench(ref,stream,n,width,passed,ties))
            args.out.write_text(json.dumps(data,indent=2))
    data['complete']=True
    args.out.write_text(json.dumps(data,indent=2))


if __name__=='__main__':
    main()
