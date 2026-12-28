# SPDX-License-Identifier: Apache-2.0
"""Isolated gfx938 INT8 activation and shared-expert SiLU measurements."""
import argparse
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from vllm import _custom_ops  # noqa: F401


@triton.jit
def _shared_silu(A, O, M, WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < M * WIDTH
    xoff = (ix // WIDTH) * WIDTH * 2 + ix % WIDTH
    g = tl.load(A + xoff, mask=valid, other=0.).to(tl.float32)
    u = tl.load(A + xoff + WIDTH, mask=valid, other=0.).to(tl.float32)
    t = g / (libdevice.exp(-g) + 1.0)
    tl.store(O + ix, t * u, mask=valid)


@triton.jit
def _dense_int8_kernel(A, Q, S, ROWS, WIDTH:tl.constexpr, BLOCK:tl.constexpr,
                       TILE:tl.constexpr, SILU:tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    i = tl.arange(0, BLOCK)
    valid = (r[:, None] < ROWS) & (i[None,:] < WIDTH)
    off = r[:,None] * WIDTH + i[None,:]
    if SILU:
        ix = r[:,None] * WIDTH * 2 + i[None,:]
        g = tl.load(A + ix, mask=valid, other=0.).to(tl.float32)
        u = tl.load(A + ix + WIDTH, mask=valid, other=0.).to(tl.float32)
        val = ((g / (libdevice.exp(-g) + 1.0)) * u).to(tl.bfloat16).to(tl.float32)
    else:
        val = tl.load(A + off, mask=valid, other=0.).to(tl.float32)
    amax = tl.max(tl.abs(val), axis=1)
    denom = tl.where(amax == 0.0, 1.0, amax)
    tl.store(Q + off, libdevice.nearbyint(val * (127.0 / denom)[:,None]).to(tl.int8), mask=valid)
    tl.store(S + r, amax / 127.0, mask=r < ROWS)


def probe(n, k, silu):
    a = torch.randn((n,k*(2 if silu else 1)),device='cuda',dtype=torch.bfloat16)
    a[:1].zero_()
    a[1,:].fill_(1e-11)
    a[2,:].mul_(100)
    a[3,:].mul_(8)
    tmp = torch.empty((n,k),device='cuda',dtype=torch.bfloat16) if silu else a
    rq = torch.empty_like(tmp,dtype=torch.int8)
    rs = torch.empty((n,1),device='cuda',dtype=torch.float32)
    q,s = torch.empty_like(rq), torch.empty_like(rs)
    def native():
        if silu:
            _shared_silu[(triton.cdiv(n*k,4096),)](a,tmp,n,k,4096,num_warps=4,num_stages=1)
        torch.ops._C.dynamic_scaled_int8_quant.default(rq,tmp,rs,None)
    native()
    fns={'vllm':native}
    if not silu and k<=8192:
        from lightop import op
        smooth=torch.ones(k,device='cuda',dtype=torch.float32)
        fns['lightop']=lambda:op.per_token_dynamic_quant_int8(q,a,s,smooth,False,-1.0)
    for tw in ((1,1),(1,2),(1,4),(2,2),(2,4),(4,4),(4,8)):
        t,w=tw
        if k*t>16384 or ((k*t)//w)>8192:
            continue
        def fused(tile=t,warps=w):
            return _dense_int8_kernel[(triton.cdiv(n,tile),)](a,q,s,n,k,triton.next_power_of_2(k),tile,silu,
                                                             num_warps=warps,num_stages=1, enable_fp_fusion=True)
        fns['t%dw%d'%(t,w)]=fused
    graphs={}
    checks={}
    for name,fn in fns.items():
        kobj=fn()
        if name!='vllm':
            checks[name]=dict(diff_codes=int((q!=rq).sum().item()),diff_scales=int((s!=rs).sum().item()),
                              regs=getattr(kobj,'n_regs',None),spill=getattr(kobj,'n_spills',None))
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            fn()
        graphs[name]=graph
    times={name:[] for name in fns}
    keys=list(graphs)
    for i in range(5):
        for name in keys[i:]+keys[:i]:
            g=graphs[name]
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            g.replay()
            start.record()
            for _ in range(25):
                g.replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end)/25)
    p50={key:statistics.median(times[key]) for key in keys}
    exact={k for k,v in checks.items() if v['diff_codes']==0 and v['diff_scales']==0}
    win=min(exact|{'vllm'},key=p50.get)
    print('n={} k={} silu={} vllm={:.5f} ms winner={} {:.5f} ms saving={:.5f} ms failed={}'.format(
        n,k,silu,p50['vllm'],win,p50[win],p50['vllm']-p50[win],set(checks)-exact),flush=True)
    return dict(rows=n,width=k,silu=silu,checks=checks,elapsed_ms=p50,elapsed_samples=times,winner=win)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--rows',type=int,nargs='+',default=[10220,10210])
    args=p.parse_args()
    assert not args.out.exists()
    assert torch.cuda.device_count()==1
    prop=torch.cuda.get_device_properties(0)
    assert prop.gcnArchName.split(':')[0]=='gfx938' and prop.multi_processor_count==64
    torch.manual_seed(216632)
    torch.set_num_threads(1)
    report=dict(device=prop.name,torch=torch.__version__,scope='isolated diagnostic',results=[],complete=False)
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        for n in args.rows:
            for width,silu in ((1024,False),(1536,False),(3072,False),(1536,True)):
                report['results'].append(probe(n,width,silu))
                args.out.write_text(json.dumps(report,indent=2))
    report['complete']=True
    args.out.write_text(json.dumps(report,indent=2))
