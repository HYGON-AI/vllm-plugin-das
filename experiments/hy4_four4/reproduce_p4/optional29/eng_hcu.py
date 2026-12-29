# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys,types,os,time,statistics,json,hashlib
import torch
from hcu_engram import _engram_gate_residual
import triton
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0);assert p.gcnArchName.startswith('gfx938') and p.multi_processor_count==64
torch.set_num_threads(1);torch.manual_seed(20261229)
def baseline(hidden,hashes,dots,scales,value,gamma,inverse):
 gates=[]
 for d in dots:
  tmp=d*(3072**-0.5)
  gates.append((tmp.abs().clamp_min(1e-6).sqrt()*tmp.sign()).sigmoid())
 gate=torch.stack(gates,dim=1)
 signal=gamma.float()*value.float()*inverse
 result=((gate.float().unsqueeze(-1)+scales.float())*signal.unsqueeze(1)).to(hidden.dtype)
 return hidden+result.masked_fill((hashes<0).all(-1)[:,None,None],0)
def fused(hidden,hashes,dots,scales,value,gamma,inverse,r,c,w):
 result=torch.empty_like(hidden);n=hidden.shape[0]
 _engram_gate_residual[(triton.cdiv(n,r),4,triton.cdiv(3072,c))](hidden,hashes,*dots,scales,value,gamma,inverse,result,n,3072,16,*hashes.stride(),3072**-.5,r,c,enable_fp_fusion=False,num_warps=w)
 return result
@torch.inference_mode()
def run(rows):
 def rand(*args):return torch.randn(*args,device='cuda',dtype=torch.bfloat16)
 h=rand(rows,4,3072);hashes=torch.ones(rows,16,device='cuda',dtype=torch.int64);hashes[::97]=-1
 dots=[rand(rows)*53 for _ in range(4)];scales=rand(4,3072).float();v=rand(rows,3072);gamma=rand(3072).float()
 inv=(v.float().square().mean(-1,keepdim=True)+torch.finfo(torch.float32).eps).rsqrt()
 args=(h,hashes,dots,scales,v,gamma,inv)
 ref=baseline(*args)
 comp=torch.compile(baseline,dynamic=True,fullgraph=True)
 control=comp(*args);torch.cuda.synchronize()
 variants=[(8,1024,4),(1,1024,4),(1,1024,2),(2,512,4),(2,1024,4),(1,2048,4),(4,512,4),(4,1024,4),(8,512,4)]
 ops={'compiled':lambda:comp(*args)}
 for x in variants: ops[str(x)]=lambda x=x:fused(*args,*x)
 metrics={}
 for key,fn in ops.items():
  out=fn();diff=(out.float()-control.float()).abs()
  metrics[key]=dict(diff_compiled=int((out!=control).sum().item()),diff_eager=int((out!=ref).sum().item()),maxdiff=diff.max().item(),mask_ok=torch.equal(out[::97],h[::97]))
  del diff,out
 samples={k:[] for k in ops}
 for it in range(12):
  for name in (list(ops) if it%2 else list(ops)[::-1]):
   a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
   a.record();out=ops[name]();b.record();b.synchronize();del out
   if it>=4:samples[name].append(a.elapsed_time(b))
 for key in ops:
  metrics[key].update(ms=statistics.median(samples[key]))
  assert metrics[key]['diff_compiled']==0 and metrics[key]['mask_ok'], (key,metrics[key])
 print(json.dumps(dict(rows=rows,metrics=metrics,samples=samples)),flush=True)
for n in (10200,10214,40800):run(n)
