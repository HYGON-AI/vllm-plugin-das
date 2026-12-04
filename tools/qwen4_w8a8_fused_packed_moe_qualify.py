import os,sys,json
os.environ['HIP_VISIBLE_DEVICES']='1';os.environ['HIP_GRAPH_ACCUMULATE_DISPATCH']='0';os.environ['VLLM_ROCM_MOE_PADDING']='0'
import torch
from pathlib import Path
R=Path('/pod/workspace/qwen4');repo=R/'codes/vllm-plugin-das';root=Path((R/'logs/w8a8-bs1/latest-path.txt').read_text().strip());sys.path.insert(0,str(repo/'tests/vllm033'))
from test_aiter_int8_ct_graph_hcu import _layer,_load
from hcu_adapter.bridges.vllm import hcu_runtime_plugin
hcu_runtime_plugin()
from vllm.config import VllmConfig,set_current_vllm_config
from vllm.config.kernel import KernelConfig
from vllm.v1.worker.workspace import init_workspace_manager
from hcu_vllm_das.qwen4.low_latency_int8_packed import packed_int8_moe as tiny_int8_moe
init_workspace_manager(torch.device('cuda:0'));torch.manual_seed(473);torch.set_num_threads(1)
scheme=dict(quant_method='compressed-tensors',format='int-quantized',ignore=[],config_groups={'group_0':dict(targets=['Linear'],weights=dict(num_bits=8,type='int',strategy='channel',symmetric=True),input_activations=dict(num_bits=8,type='int',strategy='token',symmetric=True,dynamic=True))})
def stats(a,b):
 d=a.float()-b.float();rms=b.float().square().mean().sqrt().item();err=d.abs().max().item()
 if rms==0:assert err==0;return dict(nrmse=0,max_abs=0)
 nrmse=d.square().mean().sqrt().item()/rms;normmax=err/b.float().abs().max().item()
 assert nrmse<.01 and normmax<.025,(nrmse,normmax,err)
 return dict(nrmse=nrmse,max_abs=err,normalized_max_abs=normmax)
def timing(fn):
 for _ in range(3):y=fn()
 torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):
  for _ in range(16):y=fn()
 a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);ts=[]
 for _ in range(5):
  a.record()
  for _ in range(10):g.replay()
  b.record();b.synchronize();ts.append(a.elapsed_time(b)*1000/160)
 return sorted(ts)[2]
rows=[]
with set_current_vllm_config(VllmConfig(kernel_config=KernelConfig(moe_backend='aiter'))),torch.inference_mode():
 asm=_layer(scheme,torch.bfloat16,'aiter',256,2048,512,8);oracle=_layer(scheme,torch.bfloat16,'triton',256,2048,512,8)
 for gen in [0,1]:
  raw=(torch.randint(-128,128,(256,1024,2048),dtype=torch.int8),torch.randint(-128,128,(256,2048,512),dtype=torch.int8),torch.rand(256,1024,1)*.006+.0015,torch.rand(256,2048,1)*.006+.0015)
  _load(asm,raw);_load(oracle,raw);del raw
  for m in [1,2,3,4]:
   x=torch.randn((m,2048),device='cuda',dtype=torch.bfloat16)*.1;ids=torch.empty((m,8),device='cuda',dtype=torch.int32);weights=torch.empty((m,8),device='cuda');ids.copy_(torch.stack([torch.randperm(256,device='cuda')[:8] for _ in range(m)]));weights.copy_(torch.softmax(torch.randn_like(weights),-1))
   def fast():return tiny_int8_moe(x,asm.w13_weight,asm.w2_weight,asm.w13_weight_scale,asm.w2_weight_scale,weights,ids,fused_activation=True)
   fast();torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g):actual=fast()
   for state in range(6):
    x.copy_(torch.randn_like(x)*(.1 if state%2 else 1));ids.copy_(torch.stack([torch.randperm(256,device='cuda')[:8] for _ in range(m)]));weights.copy_(torch.softmax(torch.randn_like(weights),-1))
    if state==2:ids.copy_((torch.arange(8,device='cuda',dtype=torch.int32)+17).expand_as(ids))
    if state==3:weights[0].zero_()
    if state==4:x.zero_()
    g.replay();ref=oracle.forward_modular(x,weights,ids);native=asm.forward_modular(x,weights,ids);torch.cuda.synchronize()
    row=dict(generation=gen,m=m,state=state,vs_core=stats(actual,ref),vs_asm=stats(actual,native));assert row['vs_core']['nrmse']==0,row;rows.append(row);print(json.dumps(row),flush=True)
   for bad in [-1,256,2**30]:
    ids.fill_(bad);g.replay();torch.cuda.synchronize();assert torch.count_nonzero(actual)==0
   ids.copy_(torch.stack([torch.randperm(256,device='cuda')[:8] for _ in range(m)]));x.normal_(std=.1);weights.copy_(torch.softmax(torch.randn_like(weights),-1))
   if gen==0:
    t=dict(m=m,asm_us=timing(lambda:asm.forward_modular(x,weights,ids)),direct_us=timing(fast));rows.append(t);print('TIMING',json.dumps(t),flush=True)
(root/'fused-packed-int8-moe-qualification.json').write_text(json.dumps(rows,indent=2));print('FUSED_PACKED_MOE_QUALIFICATION_COMPLETE',flush=True)
