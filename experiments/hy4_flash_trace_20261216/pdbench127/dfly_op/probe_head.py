"""Rank-local, small-row DFly5 projection study. Never overrides the running model."""
import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _draft_scores(X, W, Out, rows, pitch,
                  HIDDEN: tl.constexpr, VOCAB: tl.constexpr,
                  TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    # 1..11 proposals on TP1. Do not combine dependent draft positions.
    tile = tl.program_id(0)
    i = tl.arange(0, 16)
    n = tile * TILE_N + tl.arange(0, TILE_N)
    k = tl.arange(0, TILE_K)
    acc = tl.full((16, TILE_N), 0., tl.float32)
    for block in range(HIDDEN // TILE_K):
        col = block * TILE_K + k
        x = tl.load(X + i[:, None] * pitch + col[None, :], i[:, None] < rows, 0.)
        w = tl.load(W + n[:, None] * HIDDEN + col[None, :])
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.float32)
    tl.store(Out + i[:, None] * VOCAB + n[None, :], acc, i[:, None] < rows)


OPTIONS = [(32, 64, 1), (32, 128, 1), (64, 64, 2), (64, 128, 2),
           (128, 64, 4), (128, 128, 4)]


def launch(x, w, shape):
    n, k, warps = shape
    v, hidden = w.shape
    assert 1 <= x.shape[0] <= 11 and x.shape[1] == hidden and v % n == hidden % k == 0
    assert w.is_contiguous() and x.stride(1) == 1 and x.dtype == w.dtype == torch.bfloat16
    out = x.new_empty((x.shape[0], v), dtype=torch.float32)
    _draft_scores[(v//n,)](x,w,out,x.shape[0],x.stride(0),
                            HIDDEN=hidden,VOCAB=v,TILE_N=n,TILE_K=k,num_warps=warps)
    return out


def compile_offline():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    for n, k, warps in OPTIONS:
        sig=dict(zip(_draft_scores.arg_names, ['*bf16','*bf16','*fp32','i32','i32']+['constexpr']*4,
                     strict=True))
        src=ASTSource(_draft_scores,sig,
                      constexprs={'HIDDEN':3072, 'VOCAB':120832, 'TILE_N':n, 'TILE_K':k},
                      attrs={(0,):[['tt.divisibility',16]],(1,):[['tt.divisibility',16]],
                             (2,):[['tt.divisibility',16]],(4,):[['tt.divisibility',16]]})
        obj=triton.compile(src,target=GPUTarget('hip','gfx938',64),options={'num_warps':warps})
        print(json.dumps(dict(tile=[n,k,warps],name=obj.metadata.name,
                              shared=obj.metadata.shared,bytes=len(obj.asm['hsaco']))),flush=True)


def timers(fns):
    times={k:[] for k in fns}
    for fn in fns.values():
        for _ in range(5):
            fn()
    torch.cuda.synchronize()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for idx in range(7):
        keys=list(fns)
        for key in keys[idx:]+keys[:idx]:
            a.record()
            for it in range(25):
                fns[key]()
            b.record()
            b.synchronize()
            times[key].append(a.elapsed_time(b)*1000/25)
    return {k:round(statistics.median(v),2) for k,v in times.items()}


@torch.inference_mode()
def probe(path):
    from safetensors import safe_open
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError('Only run on one isolated HCU')
    shard=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']['lm_head.weight']
    with safe_open(path/shard,framework='pt',device='cpu') as f:
        w=f.get_tensor('lm_head.weight').cuda()
    assert tuple(w.shape)==(120832,3072) and w.dtype==torch.bfloat16
    torch.manual_seed(3194)
    for rows in (1,2,5,6,11):
        x=torch.randn(rows,3072,device='cuda',dtype=w.dtype)
        native=lambda:torch.mm(x,w.T,out_dtype=torch.float32)
        def pad():
            tmp=torch.nn.functional.pad(x,(0,0,0,16-rows))
            return torch.mm(tmp,w.T,out_dtype=torch.float32)[:rows]
        fns={'current':native, 'pad16':pad}
        for tile in OPTIONS:
            fns[str(tile)]=lambda tile=tile:launch(x,w,tile)
        diffs={k:dict(rows=0,different_argmax=0,max_abs=0.,different_logits=0)
               for k in fns}
        for j in range(24):
            x.normal_()
            if j==0:
                x[0].zero_()
            ref=native()
            for name,fn in fns.items():
                value=fn()
                assert value.isfinite().all()
                rec=diffs[name]
                rec['rows']+=rows
                rec['max_abs']=max(rec['max_abs'],(value-ref).abs().max().item())
                rec['different_logits']+=(value!=ref).sum().item()
                rec['different_argmax']+=(value.argmax(-1)!=ref.argmax(-1)).sum().item()
        forward=timers(fns)
        greedy=timers({key:lambda fn=fn:fn().argmax(-1) for key,fn in fns.items()})
        print(json.dumps(dict(rows=rows,projection_us=forward,greedy_us=greedy,diff=diffs)),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-model',type=Path,help='Run only with the reserved HCU idle')
    args=parser.parse_args()
    if args.gpu_model is None:
        compile_offline()
    else:
        probe(args.gpu_model)
