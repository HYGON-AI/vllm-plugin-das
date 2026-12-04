import os
os.environ['HIP_VISIBLE_DEVICES']='1';os.environ['HIP_GRAPH_ACCUMULATE_DISPATCH']='0'
from pathlib import Path
import json,sys,torch
from hcu_vllm_das.qwen4.low_latency_w8a8_fused import silu_quant_kernel,fused_silu_quant
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.int8_utils import per_token_quant_int8
R=Path('/pod/workspace/qwen4');root=Path((R/'logs/w8a8-bs1/latest-path.txt').read_text().strip())
torch.manual_seed(935);torch.set_num_threads(1)
def graph_us(fn):
 for _ in range(3):fn()
 torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  for _ in range(32):fn()
 a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);vals=[]
 for _ in range(5):
  a.record()
  for _ in range(10):g.replay()
  b.record();b.synchronize();vals.append(a.elapsed_time(b)*1000/320)
 return sorted(vals)[2]
rows=[]
for intermediate in [True,False]:
 for routes in [8,16,24,32]:
  x=torch.randn((routes,1024),device='cuda',dtype=torch.bfloat16)
  out=torch.empty((routes,512),device='cuda',dtype=torch.bfloat16);a=torch.empty_like(out)
  q=torch.empty_like(out,dtype=torch.int8);s=torch.empty((routes,1),device='cuda',dtype=torch.float32)
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):silu_quant_kernel[(routes,)](x,q,s,a,intermediate,True,num_warps=2,enable_fp_fusion=False)
  for state in range(12):
   x.normal_(std=10**(state%5-2))
   if state==5:x.zero_()
   if state==6:
    x[:,:512].copy_(torch.linspace(-80,80,512,device='cuda').bfloat16());x[:,512:]=1
   torch.ops._C.silu_and_mul(out,x);rq,rs=per_token_quant_int8(out)
   g.replay();torch.cuda.synchronize()
   row={'intermediate':intermediate,'routes':routes,'state':state,'activation_equal':torch.equal(a,out),'quant_equal':torch.equal(q,rq),'scales_equal':torch.equal(s,rs),'changed_activation':int((a!=out).sum()),'changed_quant':int((q!=rq).sum()),'max_scale_abs':float((s-rs).abs().max())}
   rows.append(row)
  def native():
   torch.ops._C.silu_and_mul(out,x);return per_token_quant_int8(out)
  print('TIMING',json.dumps({'intermediate':intermediate,'routes':routes,'native_us':graph_us(native),'fused_us':graph_us(lambda:fused_silu_quant(x,intermediate))}),flush=True)
  print('QUAL',intermediate,routes,[v for v in rows if v['intermediate']==intermediate and v['routes']==routes and not all(v[k] for k in ['activation_equal','quant_equal','scales_equal'])],flush=True)
(root/'fused-silu-int8-qualification.json').write_text(json.dumps(rows,indent=2))
print('FUSED_SILU_QUALIFICATION_COMPLETE',flush=True)
