# SPDX-License-Identifier: Apache-2.0
"""Verify the 16-head FWHT tail on one idle gfx938. Staging accepts only full reports."""
import argparse
import ast
from pathlib import Path
import math
import json
import sys
import os
import shutil
import statistics
from types import ModuleType
from settings import MODEL, require, sha
FILE = MODEL / 'indexpool_triton.py'
ORIG = '048b6723feedb39483e1078fb4663b2d8314d5b5ec6329197a28e94f600a0131'
EXTRA = tuple(range(163376, 163841, 16))
FLAG = 'HCU_HY4_FLASH_FWHT_EXTRA29'
OLD = 'HCU_HY4_FLASH_FWHT_TUNED'


def patch(src):
    p=src/FILE
    require(p.resolve()==src.resolve()/FILE and sha(p)==ORIG, 'Check reference source')
    t=p.read_text()
    old='_HY4_GFX938_FWHT = os.getenv("HCU_HY4_FLASH_FWHT_TUNED") == "1"'
    guard='and 10000 <= rows <= 163360'
    require(t.count(old)==1 and t.count(guard)==1, 'Reference changed')
    t=t.replace(old,old+'\n_HY4_FWHT_EXTRA29 = os.getenv("'+FLAG+'") == "1"')
    t=t.replace(guard,'''and (
                           10000 <= rows <= 163360
                           or (_HY4_FWHT_EXTRA29 and 163376 <= rows <= 163840
                               and rows % 16 == 0 and vectors.dtype == torch.bfloat16
                               and vectors.ndim == 2 and vectors.shape[1] == 128)
                       )''')
    ast.parse(t)
    return t


def load(src):
    import importlib.util
    import triton
    import triton.language as tl
    patch(src)
    shim=sys.modules['vllm.triton_utils']=ModuleType('vllm.triton_utils')
    shim.triton,shim.tl=triton,tl
    spec=importlib.util.spec_from_file_location('indexpool29_local',src/FILE)
    m=sys.modules[spec.name]=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def verify(src,out):
    require(not out.exists() and not out.is_symlink(),'use fresh output')
    require(not os.environ.get('TRITON_INTERPRET'),'unset TRITON_INTERPRET')
    import torch
    import triton
    require(torch.cuda.device_count()==1,'expose a single idle device')
    props=torch.cuda.get_device_properties(0)
    arch=props.gcnArchName.split(':')[0]
    require(arch=='gfx938' and props.multi_processor_count==64,'expected gfx938 64CU')
    torch.manual_seed(1229)
    m=load(src)
    info=dict(source=ORIG,script=sha(Path(__file__)),device=arch,cu=props.multi_processor_count,
              torch=torch.__version__,triton=triton.__version__,cases=[],complete=False)
    stream=torch.cuda.Stream()
    with out.open('x') as f:json.dump(info,f)
    def one(n):
        x=torch.randn((n,128),dtype=torch.bfloat16,device='cuda')
        def special():
            x[0].zero_()
            x[1].fill_(1.)
            x[2].mul_(1.e-10)
            x[3].mul_(1.e6)
            x[4].mul_(-3.5)
            x[5,0]=float("nan")
            x[6,0]=float("inf")
            x[7,:2]=float("-inf")
            x[8].fill_(0.)
            x[8,0]=448.
        def outbuf():
            return (torch.full((n+2,128),127,device='cuda',dtype=torch.uint8),
                    torch.full((n+8,),-1.,device='cuda',dtype=torch.float32))
        a,b=outbuf(),outbuf()
        def run(w,pair):
            q,s=pair
            return m._fwht_quantize[(n,)](x,q[1:n+1].view(torch.float8_e4m3fn),s[4:n+4],
                                            x.stride(0),x.stride(1),num_warps=w,enable_fp_fusion=False)
        def equal():
            for q,s in (a,b):
                require(bool(q[0].eq(127).all() & q[-1].eq(127).all() &
                             s[:4].eq(-1.).all() & s[-4:].eq(-1.).all()),'canary failed')
            for l,r in zip(a,b):require(torch.equal(l.view(torch.uint8),r.view(torch.uint8)),'byte mismatch')
        special()
        for _ in range(3):run(4,a);run(1,b)
        equal()
        torch.cuda.synchronize()
        graphs={}
        for w,pair in ((4,a),(1,b)):
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):run(w,pair)
            graphs[str(w)]=g
        x.normal_()
        for v in (b[0][1:n+1],b[1][4:n+4]):v.zero_()
        run(4,a)
        graphs['1'].replay()
        equal()
        x.normal_()
        run(1,b)
        graphs['4'].replay()
        equal()
        ms={'4':[],'1':[]}
        for i in range(5):
            for k in ('14' if i%2 else '41'):
                g=graphs[k]
                s=torch.cuda.Event(enable_timing=True)
                e=torch.cuda.Event(enable_timing=True)
                g.replay()
                s.record()
                for _ in range(8):g.replay()
                e.record()
                e.synchronize()
                ms[k].append(s.elapsed_time(e)/8)
        print(n, 'w4/w1 ms', *(round(statistics.median(ms[k]),5) for k in '41'),flush=True)
        return dict(rows=n,byte_checks=3,guard=True,samples_ms=ms)
    with torch.inference_mode(),torch.cuda.stream(stream):
        for n in EXTRA:
            info['cases'].append(one(n))
            out.write_text(json.dumps(info,indent=2)+'\n')
    info['complete']=True
    out.write_text(json.dumps(info,indent=2)+'\n')
    print('worst w1/w4 ratio',review(info))


def review(info):
    require(info['complete'] and info['source']==ORIG and info['script']==sha(Path(__file__))
            and info['device']=='gfx938' and info['cu']==64,'Check provenance')
    require([v['rows'] for v in info['cases']]==list(EXTRA),'Missing shapes')
    ratios=[]
    for v in info['cases']:
        require(v['byte_checks']==3 and v['guard'] is True,'missing guards or exactness checks')
        ms=v['samples_ms']
        for k in '41':
            require(len(ms[k])==5 and all(t>0 and math.isfinite(t) for t in ms[k]),'bad timing')
        ratios.append(statistics.median(ms['1'])/statistics.median(ms['4']))
    require(max(ratios)<=.95,'not faster at every shape')
    return max(ratios)


def stage(src,out,dst):
    src=src.resolve()
    require(not dst.exists() and not dst.is_symlink() and src not in dst.resolve().parents,'use new destination')
    data=patch(src)
    ratio=review(json.loads(out.read_text()))
    shutil.copytree(src,dst,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (dst/FILE).write_text(data)
    print(json.dumps(dict(adapter_src=str(dst),sha=sha(dst/FILE),worst_ratio=ratio,environment={OLD:'1',FLAG:'1'}),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stage',type=Path)
    a=p.parse_args()
    if a.stage:stage(a.src,a.out,a.stage)
    else:verify(a.src,a.out)
