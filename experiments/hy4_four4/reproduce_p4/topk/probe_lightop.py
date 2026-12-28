#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare installed LightOp with HIP source variants, retaining exact ties."""
import argparse
import ctypes
import hashlib
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import sys
sys.dont_write_bytecode=True
import torch
from lightop.fuse_topk_transform import topk_transform_ragged_v2
from top511_single import _encoded_top511_single

BASE_SHA='cc5b521876e3aa13f8bd7a9fdf9297da26fcab83cc250bda921e6df189f5122d'
HEADER_SHA='762ea996c15fa230391cee8be258e53d80a86947019ca17c9505fdc78314a5ff'
MODES={'coarse':0,'adaptive':1,'source_fast':2,'fast4':3,'fast1':4}
CAPACITY=3072


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(src,folder):
    path=src/'hcu_vllm_das/models/hy_v4_flash/mqa_rank_top511.py'
    if sha(path)!=BASE_SHA:
        raise ValueError('Wrong consumer')
    spec=importlib.util.spec_from_file_location('isolated_mqa_reference',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    record=json.loads((folder/'build.json').read_text())
    so=folder/'libtopk.so'
    if record['rc']!=0 or record['header_sha']!=HEADER_SHA or record['library_sha']!=sha(so):
        raise ValueError('Build mismatch')
    lib=ctypes.CDLL(str(so.resolve()))
    fn=lib.hy4_topk
    vp=ctypes.c_void_p
    fn.argtypes=[ctypes.c_int,vp,ctypes.c_int64,ctypes.c_int,ctypes.c_int,vp,vp,vp,vp,vp]
    fn.restype=ctypes.c_int
    return lib,fn,mod,record


def capture(fn,stream):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        fn()
    return g


def elapsed(g):
    t0,t1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    g.replay()
    t0.record()
    for _ in range(12): g.replay()
    t1.record()
    t1.synchronize()
    return t0.elapsed_time(t1)/12


def scores_for(n,width,kind):
    x=torch.randn((n,width),device='cuda',dtype=torch.float32)
    lens=width-(torch.arange(n,dtype=torch.int32,device='cuda')%257)
    if kind=='banded':
        x.mul_(.04).add_(3.0)
        x[:,::127].add_(1.)
    if kind=='ties':
        x.mul_(2.).round_()
        x[::5].fill_(0.)
    if kind=='edge':
        x.mul_(2.).round_()
        lens[:17]=torch.tensor([0,1,510,511,512,513,3071,3072,3073,4095,4096,32767,32768,
                                32769,width,width-1,width-3],device='cuda',dtype=torch.int32).clamp_max(width)
        x[::7,:].fill_(float('-inf'))
        x[1::7,:].fill_(float('inf'))
        x[2::7,:].fill_(0.)
        x[3::7,:].fill_(-3.)
        x[4::7,:].fill_(1.)
        x.view(torch.int32)[2::7,::2]=-2147483648
        x.view(torch.int32)[:,:7]=torch.tensor([0x7f800000,0x7f7fffff,-8388608,-2147483648,
                                                0,1,-2147483647],device='cuda',dtype=torch.int32)
        x.masked_fill_(torch.arange(width,device='cuda')[None,:]>=lens[:,None],float('inf'))
    return x,lens


def compare(mod,x,lens,base,cand):
    n,w=x.shape
    out=torch.empty((n,511),device=x.device,dtype=torch.int32)
    ref=torch.empty_like(out)
    mod._encoded_top511[(n,)](x,base,lens,ref,w,x.stride(0),num_warps=4)
    _encoded_top511_single[(n,)](x,cand,lens,out,w,x.stride(0),1,num_warps=4)
    diff511=int((out!=ref).count_nonzero().item())
    diff512=int((base.sort(dim=-1).values!=cand.sort(dim=-1).values).count_nonzero().item())
    return dict(diff511=diff511,diff512=diff512)


def bench(fn,mod,stream,n,width,kind,active):
    x,lens=scores_for(n,width,kind)
    offsets=torch.zeros_like(lens)
    ref=torch.empty((n,512),device='cuda',dtype=torch.int32)
    ids=torch.empty_like(ref)
    work=torch.empty((n,CAPACITY*2+3),device='cuda',dtype=torch.int32)
    def installed():
        topk_transform_ragged_v2(x,lens,out_offsets=offsets,out_indices=ref)
    def variant(mode):
        def call():
            code=fn(mode,x.data_ptr(),x.stride(0),n,width,lens.data_ptr(),offsets.data_ptr(),
                    ids.data_ptr(),work.data_ptr(),torch.cuda.current_stream().cuda_stream)
            if code!=0: raise RuntimeError('hy4_topk status %d'%code)
        return call
    graphs={'installed':capture(installed,stream)}
    for name in sorted(active):
        graphs[name]=capture(variant(MODES[name]),stream)
    checks={k:[] for k in active}
    for it in range(3):
        if it>=1:
            lens.sub_(7).clamp_(min=0)
            x[:,:128].mul_(-1.)
        graphs['installed'].replay()
        for name in sorted(active):
            ids.fill_(-23)
            graphs[name].replay()
            checks[name].append(compare(mod,x,lens,ref,ids))
    failed=[k for k,v in checks.items() if any(c['diff511'] or c['diff512'] for c in v)]
    for name in failed:
        del graphs[name]
    samples={k:[] for k in graphs}
    if kind!='edge':
        for i in range(5):
            keys=list(graphs)
            for name in keys[i%len(keys):]+keys[:i%len(keys)]:
                samples[name].append(elapsed(graphs[name]))
    times={k:median(v) for k,v in samples.items() if v}
    print('n',n,'width',width,'kind',kind,'ms',times,'failed',failed,flush=True)
    return dict(n=n,width=width,kind=kind,checks=checks,failed=failed,ms=times,samples=samples)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('build',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    if args.out.exists(): raise ValueError('Require new output')
    if torch.cuda.device_count()!=1: raise ValueError('Expose one isolated device')
    props=torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(':')[0]!='gfx938' or props.multi_processor_count!=64:
        raise ValueError('Require 64-CU gfx938')
    torch.manual_seed(512)
    lib,fn,mod,record=load(args.src,args.build)
    report=dict(source=str(args.src),control=BASE_SHA,lightop=version('lightop'),torch=str(torch.__version__),
                arch=props.gcnArchName,build=record,complete=False,cases=[])
    stream=torch.cuda.Stream()
    active={'fast4'}
    with torch.inference_mode(),torch.cuda.stream(stream):
        for n,w,kind in ((35,576,'edge'),(53,26112,'edge'),(63,76800,'edge'),
                         (118,26112,'rand'),(1168,26112,'rand'),(1172,25920,'banded'),
                         (1168,26112,'ties'),(928,76672,'rand'),(1750,76800,'rand'),
                         (1750,76800,'banded'),(928,76672,'ties')):
            result=bench(fn,mod,stream,n,w,kind,active)
            report['cases'].append(result)
            active-=set(result['failed'])
            args.out.write_text(json.dumps(report,indent=2))
            if not active: raise RuntimeError('No candidate retained strict tie parity')
    report.update(complete=True,exact=sorted(active))
    args.out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
