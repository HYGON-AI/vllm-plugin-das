# SPDX-License-Identifier: Apache-2.0
"""Bounded opt-in real-request MoE observer; never supplies inference inputs.

Records explicit copies into diagnostic-only buffers. Reset after graph warmup,
capture a request, then export via worker RPC. These runs are excluded from TPS.
"""
import os
from pathlib import Path
import torch
import triton
import triton.language as tl

_records={}
LIMIT=128

@triton.jit
def _record(X,I,W,C,DX,DI,DW,SX:tl.constexpr,LIMIT:tl.constexpr):
    ticket=tl.atomic_add(C,1,sem='relaxed')
    if ticket<LIMIT:
        flat=tl.arange(0,8192);row=flat//2048;col=flat%2048
        value=tl.load(X+row*SX+col,row<3,0)
        tl.store(DX+ticket*6144+flat,value,flat<6144)
        ri=tl.arange(0,32)
        ids=tl.load(I+ri,ri<24,0);weights=tl.load(W+ri,ri<24,0)
        tl.store(DI+ticket*24+ri,ids,ri<24);tl.store(DW+ticket*24+ri,weights,ri<24)

def observe(key,x,ids,weights):
    if os.getenv('HCU_QWEN4_MOE_ROUTE_CAPTURE','0')!='1' or x.shape!=(3,2048):return
    if key.startswith('mtp.'):return
    assert ids.shape==weights.shape==(3,8) and ids.is_contiguous() and weights.is_contiguous()
    if key not in _records:
        _records[key]={'counter':torch.zeros((),device=x.device,dtype=torch.int32),
                       'x':torch.empty((LIMIT,3,2048),device=x.device,dtype=x.dtype),
                       'ids':torch.empty((LIMIT,3,8),device=x.device,dtype=ids.dtype),
                       'weights':torch.empty((LIMIT,3,8),device=x.device,dtype=weights.dtype)}
    rec=_records[key]
    _record[(1,)](x,ids,weights,rec['counter'],rec['x'],rec['ids'],rec['weights'],x.stride(0),LIMIT,num_warps=4)

@torch.inference_mode()
def reset():
    for rec in _records.values():rec['counter'].zero_()
    torch.cuda.synchronize()
    return dict(enabled=os.getenv('HCU_QWEN4_MOE_ROUTE_CAPTURE','0')=='1',layers=len(_records),limit=LIMIT,scope='Diagnostic copies only; no replay/request data reused for model outputs; excluded from TPS')

@torch.inference_mode()
def export(directory):
    import hashlib,json
    base=Path('/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112').resolve()
    out=Path(directory).resolve()
    assert out.is_relative_to(base) and out!=base
    out.mkdir(parents=True,exist_ok=False);torch.cuda.synchronize();rows=[]
    for index,(key,rec) in enumerate(_records.items()):
        observed=int(rec['counter'].item());count=min(observed,LIMIT)
        values={name:rec[name][:count].cpu() for name in ['x','ids','weights']}
        values.update(key=key,observed=observed,captured=count)
        p=out/f'layer-{index:02d}.pt';torch.save(values,p)
        ids=values['ids'];unique=[len(set(v.reshape(-1).tolist())) for v in ids]
        rows.append(dict(key=key,file=p.name,observed=observed,captured=count,mean_unique_experts=sum(unique)/max(len(unique),1),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    result=dict(directory=str(out),layers=rows,scope='Real-request captured M3 hidden inputs/router expert IDs and weights. Diagnostic overhead present; not a throughput benchmark.')
    (out/'manifest.json').write_text(json.dumps(result,indent=2));return result
