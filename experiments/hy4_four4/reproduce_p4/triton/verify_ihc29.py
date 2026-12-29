# SPDX-License-Identifier: Apache-2.0
"""Differential operator check. Interpreter mode requires CPU tensors only."""
import argparse
import json
import importlib.util
import os
from pathlib import Path
import sys
import statistics
import random
from types import ModuleType

from settings import CANDIDATE, CODE, CONFIG, REFERENCE, ROWS, key, sha, validate, require


def original(src):
    validate(src)
    pkg = ModuleType("ihc29_local")
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    ref = pkg.__name__ + '.ihc_pre_gfx938'
    shim = sys.modules[ref] = ModuleType(ref)
    def unexpected(*args, **kwargs):
        raise RuntimeError("Unexpected fallback during differential check")
    shim.tuned_pre = unexpected
    name = pkg.__name__ + '.ihc_pre_norm_gfx938'
    spec = importlib.util.spec_from_file_location(name, src/CODE)
    mod = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(torch, triton, ref, opt, n, path, *, device, stream=None, loops=6, reps=5):
    bf = dict(device=device,dtype=torch.bfloat16)
    fp = dict(device=device,dtype=torch.float32)
    width=3072
    post=path=='post'
    rows=torch.randn((n,4,width),**bf)
    x=torch.randn((n,width),**bf)
    gates=torch.rand((n,4),**fp)*2.
    weight=torch.randn((8,12288),**fp)*.02
    w=ref.build_gemm_weight(weight)
    norm=(1+torch.randn((width,),**fp)*.025).to(torch.bfloat16)
    scale=torch.tensor([.1,.2],**fp)
    base=torch.randn((8,),**fp)*.2
    # Distinct tails, sign and small finite values.
    x[0].zero_()
    rows[1].fill_(-.5)
    rows[-1].mul_(2**-16)
    gates[1].fill_(.25)

    def outputs():
        # Aligned row sentinels detect a write from the masked tail.
        mix=torch.full((n+65,16), -333.,**fp)
        ss=torch.full((n+80,), -333.,**fp)
        res=torch.full((n+65,4,width), -332.,**bf) if post else None
        out=torch.empty((n,width),**bf)
        newgate=torch.empty((n,4),**fp)
        return mix,ss,res,out,newgate

    def guard(buf):
        mix,ss,res=buf[:3]
        for t,offset,expected in [(mix,1,-333.), (ss,16,-333.),(res,1,-332.)]:
            if t is not None:
                require(bool((t[:offset]==expected).all()) and bool((t[offset+n:]==expected).all()),
                        'tail canary changed')
    def unpack(buf):
        mix,ss,res,out,newgate=buf
        return mix[1:n+1], ss[16:16+n], res[1:n+1] if post else rows,out,newgate

    def run(buf, cfg=None, full=False):
        mix,ss,res,out,newgate=unpack(buf)
        bm, bn, warps=cfg if cfg else (32 if post else 64, 32,4)
        common=dict(BLOCK_M=bm,num_warps=warps,num_stages=2,enable_fp_fusion=False)
        grid=(triton.cdiv(n,bm),)
        inp=(x,rows,gates,w,res,mix,ss,n) if post else (rows,w,mix,ss,n)
        if cfg:
            kernel=opt._ihc29_post_pre if post else opt._ihc29_pre
            launch=kernel[grid](*inp,**common,BLOCK_N=bn)
        elif post:
            launch=ref._post_pre_stage1_gemm_mix[grid](
                *inp,**common,HIDDEN_SIZE=3072,K_TOTAL=12288,HC_MULT=4,BLOCK_K=128)
        else:
            launch=ref._pre_stage1_gemm_mix[grid](*inp,**common,K_TOTAL=12288,BLOCK_K=64)
        if full:
            ref._fused_pre_norm_stage2[(n,)](
                res,mix,ss,scale,base,norm,out,newgate,
                HIDDEN_SIZE=3072,K_TOTAL=12288,HC_MULT=4,HC_POW2=4,BLOCK_D=4096,
                MAGNITUDE=2.,PRE_NORM_EPS=1.e-5,POST_NORM_EPS=1.e-5,HC_EPS=1.e-6,
                num_warps=2,enable_fp_fusion=False)
        return launch
    def equal():
        for label,l,r in zip(('mix','sum_sq','residual','output','post_gates'),unpack(a),unpack(b)):
            if not torch.equal(l.view(torch.uint8),r.view(torch.uint8)):
                return label
        return None
    def mutate():
        x.add_(.125)
        rows.mul_(-.5)
        gates.add_(.125)
    a=outputs()
    b=outputs()
    allowed={'ref':None,**{key(cfg):cfg for cfg in CONFIG[path]}}
    tests={}
    for _ in range(2):
        run(a,full=True)
        guard(a)
        for tag,cfg in list(allowed.items()):
            # Initializing a fresh sentinel inside the compared region catches
            # result reuse when a masked launch does not actually store.
            for i,v in enumerate(unpack(b)):
                if i!=2 or post:v.fill_(-17.)
            meta=run(b,cfg,True)
            guard(b)
            problem=equal()
            d=tests.setdefault(tag,dict(matches=0,guard=True,regs=getattr(meta,'n_regs',None),
                                        spills=getattr(meta,'n_spills',None)))
            if problem:
                d['first_mismatch']=problem
                require(tag!='ref', 'inconsistent control')
                del allowed[tag]
            else:
                d['matches']+=1
        mutate()
    row=dict(path=path,rows=n,tests=tests)
    if device=='cpu':
        require(len(allowed)==1+len(CONFIG[path]), 'interpreter mismatch '+str(tests))
        print(path,n,'CPU interpreter passed',len(tests)-1,'candidates, 2 inputs',flush=True)
        return row

    def elapsed(graph):
        s=torch.cuda.Event(enable_timing=True)
        e=torch.cuda.Event(enable_timing=True)
        graph.replay()
        s.record()
        for _ in range(loops):graph.replay()
        e.record()
        e.synchronize()
        return s.elapsed_time(e)/loops
    graphs={}
    for tag,cfg in allowed.items():
        for _ in range(3):run(b,cfg)
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):run(b,cfg)
        graphs[tag]=g
    run(a,full=True)
    for tag,graph in graphs.items():
        for i,v in enumerate(unpack(b)):
            if i!=2 or post:v.fill_(-17.)
        graph.replay()
        # graph measures stage1, not stage2
        for i in range(3):
            l,r=unpack(a)[i],unpack(b)[i]
            require(torch.equal(l.view(torch.uint8),r.view(torch.uint8)),f'graph replay mismatch {tag}')
        guard(b)
        tests[tag]['replay']=True
    samples={tag:[] for tag in graphs}
    rng=random.Random(2903)
    for _ in range(reps):
        tags=list(graphs)
        rng.shuffle(tags)
        for tag in tags:samples[tag].append(elapsed(graphs[tag]))
    row['median_ms']={k:statistics.median(v) for k,v in samples.items()}
    row['samples_ms']=samples
    print(path,n,'median ms', {k:round(v,4) for k,v in row['median_ms'].items()},
          'excluded', {k:d['first_mismatch'] for k,d in tests.items() if 'first_mismatch' in d}, flush=True)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    opts=parser.parse_args()
    require(not opts.out.exists() and not opts.out.is_symlink(),'use new output')
    cpu=opts.device=='cpu'
    if cpu:
        os.environ.update(HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='',TRITON_INTERPRET='1')
    else:
        require(not os.environ.get('TRITON_INTERPRET'),'unset TRITON_INTERPRET')
    import torch
    import triton
    import ihc_stage29 as opt
    torch.set_num_threads(1)
    torch.manual_seed(8229)
    ref=original(opts.src)
    report=dict(device=opts.device,source=REFERENCE,candidate=CANDIDATE,script=sha(Path(__file__)),
                settings=sha(Path(__file__).with_name('settings.py')),torch=torch.__version__,triton=triton.__version__,
                complete=False,cases=[])
    if cpu:
        ns=[33]
        stream=None
    else:
        require(torch.cuda.device_count()==1,'Expose exactly one free device')
        props=torch.cuda.get_device_properties(0)
        report.update(arch=props.gcnArchName.split(':')[0],cu=props.multi_processor_count)
        require(report['arch']=='gfx938' and report['cu']==64,'Target is gfx938 64 CU')
        ns=ROWS
        stream=torch.cuda.Stream()
    with opts.out.open('x') as f:json.dump(report,f,indent=2)
    with torch.inference_mode():
        if cpu:
            for path in CONFIG:
                report['cases'].append(check(torch,triton,ref,opt,ns[0],path,device='cpu'))
        else:
            with torch.cuda.stream(stream):
                for n in ns:
                    for path in CONFIG:
                        report['cases'].append(check(torch,triton,ref,opt,n,path,device='cuda',stream=stream))
                        opts.out.write_text(json.dumps(report,indent=2)+'\n')
    if cpu:require(not torch.cuda.is_initialized(),'unexpected HCU access')
    report['complete']=True
    opts.out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
