import os
os.environ['HIP_VISIBLE_DEVICES']='1';os.environ['HIP_GRAPH_ACCUMULATE_DISPATCH']='0'
import torch,triton,json
from pathlib import Path
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm
from hcu_vllm_das.qwen4.low_latency_int8_packed import packed_dense
root=Path(Path('/pod/workspace/qwen4/logs/w8a8-bs1/latest-path.txt').read_text().strip())
torch.manual_seed(632);rows=[]
def timing(fn):
 for _ in range(3):fn()
 torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  for _ in range(16):fn()
 a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);ts=[]
 for _ in range(5):
  a.record()
  for _ in range(10):g.replay()
  b.record();b.synchronize();ts.append(a.elapsed_time(b)*1000/160)
 return sorted(ts)[2]
for n,k in [(1024,2048),(2048,512),(12288,2048),(9216,2048)]:
 w=torch.randint(-128,128,(n,k),device='cuda',dtype=torch.int8);ws=torch.rand((n,1),device='cuda')*.01+.001
 for m in [1,2,3,4]:
  x=torch.randn((m,k),device='cuda',dtype=torch.bfloat16);q,qs,_=ops.scaled_int8_quant(x,None,None,symmetric=True);out=torch.empty((m,n),device='cuda',dtype=x.dtype)
  for bn in [4,8,16,32]:
   for nw in [4,8]:
    fn=lambda:packed_dense[(triton.cdiv(n,bn),)](q.view(torch.int32),w.view(torch.int32),qs,ws,out,n,k,m,bn,num_warps=nw)
    fn();torch.cuda.synchronize();ref=triton_scaled_mm(q,w.t(),scale_a=qs,scale_b=ws,out_dtype=x.dtype);torch.testing.assert_close(out,ref,rtol=0,atol=0)
    row=dict(m=m,n=n,k=k,bn=bn,warps=nw,us=timing(fn));rows.append(row);print(json.dumps(row),flush=True)
  g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):packed_dense[(triton.cdiv(n,8),)](q.view(torch.int32),w.view(torch.int32),qs,ws,out,n,k,m,8,num_warps=4)
  for state in range(8):
   x.normal_(std=10**(state%4-2))
   if state==3:x.zero_()
   nq,nqs,_=ops.scaled_int8_quant(x,None,None,symmetric=True);q.copy_(nq);qs.copy_(nqs)
   g.replay();ref=triton_scaled_mm(q,w.t(),scale_a=qs,scale_b=ws,out_dtype=x.dtype);torch.cuda.synchronize();torch.testing.assert_close(out,ref,rtol=0,atol=0)
  print('GRAPH_PASSED',m,n,k,flush=True)
 (root/'packed-int8-dense-qualification.json').write_text(json.dumps(rows,indent=2))
print('PACKED_DENSE_QUALIFICATION_COMPLETE',flush=True)
