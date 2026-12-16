"""D16 LL1536 activation replay. Isolated single-card script. No service imports."""
import os
import json
import argparse
import random
from pathlib import Path
from statistics import median


def workloads(path):
    # 16 DP replicas, top-16 over 512. 60 or 24 verifier tokens per replica
    # correspond to 30 or 12 routed rows per expert at uniform placement.
    def shaped(total,first):
        n=32-len(first)
        q,r=divmod(total-sum(first),n)
        return first+[q+1]*r+[q]*(n-r)
    out={
        'uniform_12':[12]*32,
        'uniform_30':[30]*32,
        'near_uniform_30':[22,28,29,31,30,32,34,34]*4,
        'skew1_96':shaped(960,[96]),
        'skew1_192':shaped(960,[192]),
        'skew1_384':shaped(960,[384]),
        'skew1_768':shaped(960,[768]),
        'skew4_192':shaped(960,[192]*4),
        'skew_rank_2x':shaped(1920,[256,192,192,128]),
        'skew_rank_4x':shaped(3840,[768,640,576,448]),
        'all_hot_16x960':[960]*16+[0]*16,
    }
    if path:
        rows=json.loads(Path(path).read_text())
        if isinstance(rows,list):
            if rows and type(rows[0]) is int:rows=[rows]
            rows={str(i):row for i,row in enumerate(rows)}
        if not isinstance(rows,dict) or not rows:raise ValueError('provide 32 per-expert live counts per dispatch')
        out.update({'external_'+k:v for k,v in rows.items()})
    for name,row in out.items():
        if not (isinstance(row,list) and len(row)==32 and all(type(c)==int and 0<=c<=2048 for c in row)):
            raise ValueError(name+' must contain 32 live counts between 0 and 2048')
    return out


def run(args):
    import torch
    from hcu_vllm_das.models.hy_v4_flash.deepep1536_ll_rows import _activate_quantize_native as native
    if args.no_y:
        from bench_no_y import no_y
    assert __debug__ and torch.cuda.is_available() and torch.cuda.device_count()==1,'bind one free card'
    torch.cuda.set_device(0)
    torch.manual_seed(68)
    cases=workloads(args.counts)
    workers=[('native64',native,64,4),('native128',native,128,4)]
    if args.no_y:
        workers.extend([('noY64',no_y,64,4),('noY128',no_y,128,4)])
        if args.warp2:workers.extend([('noY64w2',no_y,64,2),('noY128w2',no_y,128,2)])
    stream=torch.cuda.Stream()
    rng=random.Random(20261216)
    def one(meta):
        name,kernel,nw,warps=meta
        kernel[(32,nw)](x,y,q,s,c,2048,nw,num_warps=warps,enable_fp_fusion=False)
    with torch.no_grad(), torch.cuda.stream(stream):
        x=torch.randn((32,2048,3072),dtype=torch.bfloat16,device='cuda')
        x.mul_(7.5)
        x[0,0,:].zero_()
        x[0,1,:].fill_(1.e-12)
        y=torch.empty((32,2048,1536),dtype=torch.bfloat16,device='cuda')
        q=torch.empty_like(y,dtype=torch.int8)
        s=torch.empty((32,2048,1),dtype=torch.float32,device='cuda')
        ref_y,ref_q,ref_s=map(torch.empty_like,(y,q,s))
        c=torch.full((32,),30,dtype=torch.int32,device='cuda')
        graphs={}
        for meta in workers:
            for _ in range(5):one(meta)
            stream.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                for _ in range(args.layers):one(meta)
            graphs[meta[0]]=g
        # An eager reference and graph variants write the same allocated outputs;
        # compare padding as well as live rows, changing counts between replays.
        checks={'dummy':[0]*32,'edge':[0,1,2,63,64,65,127,128,129,2047,2048]+[0]*21,**cases}
        for label,row in checks.items():
            c.copy_(torch.tensor(row,dtype=torch.int32,device='cuda'))
            def reset():
                y.fill_(-39);q.fill_(-113);s.fill_(-29.)
            reset()
            one(workers[0])
            ref_y.copy_(y); ref_q.copy_(q); ref_s.copy_(s)
            live=(torch.arange(2048,device='cuda')[None,:]<c[:,None]).unsqueeze(2)
            assert torch.equal(ref_s>0,live) and torch.isfinite(ref_s).all().item(),label
            for name,g in graphs.items():
                reset()
                g.replay()
                assert torch.equal(q,ref_q),(label,name,'int8')
                assert torch.equal(s.view(torch.int32),ref_s.view(torch.int32)),(label,name,'scale')
                if name.startswith('native'):
                    assert torch.equal(y.view(torch.int16),ref_y.view(torch.int16)),(label,name,'bf16')
                else:
                    assert (y==-39).all().item(),(label,name,'unexpected write')
        print('ACT_BITS_PASS',len(checks),list(graphs),flush=True)
        beg,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        beg.record();end.record();end.synchronize()
        for label,row in cases.items():
            c.copy_(torch.tensor(row,dtype=torch.int32,device='cuda'))
            for g in graphs.values():
                for _ in range(3):g.replay()
            stream.synchronize()
            measure={n:[] for n in graphs}
            keys=list(graphs)
            for trial in range(args.rounds):
                rng.shuffle(keys)
                for name in keys:
                    g=graphs[name]
                    beg.record()
                    for _ in range(args.loops):g.replay()
                    end.record()
                    end.synchronize()
                    measure[name].append(1000*beg.elapsed_time(end)/(args.layers*args.loops))
            times={n:round(median(vals),3) for n,vals in measure.items()}
            print('ACT_BENCH',json.dumps(dict(label=label,total=sum(row),peak=max(row),median_us=times,
                speedup={k:round(times['native64']/v,4) for k,v in times.items()},samples_us=measure)),flush=True)
    stream.synchronize()
    print('ACT_ALL_PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--counts',help='JSON list of measured per-dispatch counts (32 local experts per rank per layer)')
    p.add_argument('--no-y',action='store_true',help='also test a quantized-output-only candidate')
    p.add_argument('--warp2',action='store_true')
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--layers',type=int,default=9)
    p.add_argument('--loops',type=int,default=10)
    a=p.parse_args()
    if min(a.rounds,a.layers,a.loops)<1:p.error('counts must be positive')
    run(a)
