"""Test the deployed plugin class, including changed-input graph replay."""
import os,json
os.environ['HIP_VISIBLE_DEVICES']='1';os.environ['HIP_GRAPH_ACCUMULATE_DISPATCH']='0'
import torch
from pathlib import Path
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import Int8ScaledMMLinearLayerConfig
from hcu_vllm_das.qwen4.low_latency_w8a8 import Qwen4DecodeInt8Kernel
root=Path((Path('/pod/workspace/qwen4')/'logs/w8a8-bs1/latest-path.txt').read_text().strip())
config=Int8ScaledMMLinearLayerConfig(is_channelwise=True,is_static_input_scheme=False,input_symmetric=True)
names=['weight','weight_scale','input_scale','input_zero_point','azp_adj'];stock=TritonInt8ScaledMMLinearKernel(config,names);fast=Qwen4DecodeInt8Kernel(config,names)
rows=[];torch.manual_seed(470)
for n,k in [(1024,2048),(2048,512),(12288,2048),(9216,2048)]:
 layer=torch.nn.Module();layer.weight=torch.nn.Parameter(torch.randint(-128,128,(n,k),device='cuda',dtype=torch.int8).t(),requires_grad=False);layer.weight_scale=torch.nn.Parameter(torch.rand((n,1),device='cuda')*.01,requires_grad=False)
 for name in names[2:]:setattr(layer,name,None)
 for m in [1,2,3,4,8]:
  x=torch.randn((m,k*2),device='cuda',dtype=torch.bfloat16)[:,::2]
  actual=fast.apply_weights(layer,x);graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):actual=fast.apply_weights(layer,x)
  changed=0
  for it in range(8):
   x.copy_(torch.zeros_like(x) if it==0 else torch.randn_like(x)*(10**(it%4-2)))
   graph.replay();expected=stock.apply_weights(layer,x);torch.cuda.synchronize()
   d=(actual.float()-expected.float()).abs();assert torch.allclose(actual,expected,rtol=.008,atol=.03125),(m,n,k,it,d.max().item())
   assert torch.isfinite(actual).all()
   if m==1:assert torch.equal(actual,expected),'integer GEMV must match Core exactly'
   changed+=int((actual!=expected).sum())
  row=dict(m=m,n=n,k=k,graph_replays=8,changed_elements=changed,passed=True);print(json.dumps(row),flush=True);rows.append(row)
(root/'decode-candidate-qualification.json').write_text(json.dumps(rows,indent=2));print('QUALIFICATION_COMPLETE',flush=True)
