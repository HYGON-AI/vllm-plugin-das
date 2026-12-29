# SPDX-License-Identifier: Apache-2.0
import json,sys,statistics,os,torch
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['HY4_ADAPTER_SRC'])/'hcu_vllm_das/models/hy_v4_flash'))
from indexpool_triton import expand_groups_triton as ref
from expand29 import expand_into
assert torch.cuda.device_count()==1
torch.manual_seed(20261229)
for n in (17,10200,10214):
 for dtype in (torch.int32,torch.int64):
  g=torch.randint(0,21000,(n,511),dtype=dtype,device='cuda')
  a=torch.ones(n,dtype=torch.bool,device='cuda');p=torch.arange(n,dtype=dtype,device='cuda')+93541
  out=torch.full((n+1,2048),-56,dtype=torch.int32,device='cuda')
  for mixed in (False,True):
   if mixed:
    p[:14]=torch.tensor([-1,0,1,2,3,4,7,2043,2044,2047,2048,103679,306687,327679],device='cuda')
    a[::53]=False;g[::23,1::3]=-1;g[::19,21::5]=999999
   r=ref(g,p,4,a);ops={'ref_copy':lambda:out[:n].copy_(ref(g,p,4,a))}
   for w in (1,2,4,8):
    fn=lambda w=w:expand_into(g,p,a,out[:n],w)
    out.fill_(-56)
    torch.testing.assert_close(fn(),r,rtol=0,atol=0)
    assert (out[n]==-56).all().item()
    ops[str(w)]=fn
   if n==17:continue
   times={k:[] for k in ops}
   for i in range(15):
    for k in list(ops)[::1 if i%2 else -1]:
     start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True)
     start.record();ops[k]();stop.record();stop.synchronize()
     if i>=4:times[k].append(start.elapsed_time(stop))
   print(json.dumps(dict(n=n,type=str(dtype),mixed=mixed,ms={k:statistics.median(v) for k,v in times.items()})),flush=True)
print('PASS')
