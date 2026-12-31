"""All D79 candidates, 41 actual layer weights, changed graph input, no tolerances."""
from pathlib import Path
import os,sys,csv,json,hashlib,ctypes as C,statistics as st
import torch
from torch.nn import functional as F
from safetensors import safe_open
from roc80 import call
T=torch.cuda
root=Path('/weights')
keys=json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
def read(layer,sub):
    key=f'model.layers.{layer}.{sub}.weight'
    with safe_open(root/keys[key],framework='pt',device='cpu') as f:return f.get_tensor(key).cuda().contiguous()
def load(i):
    qa=read(i,'self_attn.q_a_proj')
    kv=read(i,'self_attn.kv_a_proj_with_mqa')
    return dict(router=read(i,'mlp.gate').float(),latent_down=read(i,'mlp.routed_expert_down_proj'),
      latent_up=read(i,'mlp.routed_expert_up_proj'),shared_gate_up=torch.cat((read(i,'mlp.shared_experts.gate_proj'),read(i,'mlp.shared_experts.up_proj'))),
      shared_down=read(i,'mlp.shared_experts.down_proj'),qa=qa,kv=kv,qkv=torch.cat((qa,kv)))
def bits(a,b):
    return torch.equal(a.view(torch.uint8),b.view(torch.uint8))
def measure(g0,g1):
    samples=[[],[]]
    for j in range(9):
        for idx in [j%2,1-j%2]:
            a,b=[T.Event(enable_timing=True) for i in (0,1)]
            g=(g0,g1)[idx]
            a.record()
            for _ in range(48):g.replay()
            b.record();b.synchronize()
            samples[idx].append(a.elapsed_time(b)*1e3/48)
    return [round(st.median(x[2:]),4) for x in samples]
def trial(item,allw):
    op=item['op'];m=int(item['m']);k=int(item['k']);n=int(item['n'])
    layout=item['layout'];solution=int(item['solution'])
    fp=op=='router';dtype=torch.float32 if fp else torch.bfloat16
    inp=torch.empty((m,k),dtype=dtype,device='cuda')
    w=torch.empty((n,k),dtype=dtype,device='cuda')
    t=w if layout=='TN' else torch.empty((k,n),dtype=dtype,device='cuda')
    opts=dict(op=op,m=m,k=k,n=n,layout=layout,solution=solution)
    def reference():
        if op=='qkv' and m not in (36,42,48,54,60,78):
            return torch.cat((F.linear(inp,w[:1024]),F.linear(inp,w[1024:])),dim=1)
        return F.linear(inp,w)
    def alt():
        return call(inp,t,n,k,layout,solution)
    def capture(fn):
        for _ in range(2):fn()
        g=T.CUDAGraph()
        with T.graph(g,stream=T.current_stream()):y=fn()
        g.replay()
        return g,y
    inp.normal_()
    w.copy_(allw[0][op])
    if layout=='NN':t.copy_(w.T)
    g0,y0=capture(reference);g1,y1=capture(alt)
    checked=0
    for layer,tensors in enumerate(allw,1):
        wr=tensors[op]
        assert wr.shape==(n,k) and wr.dtype==dtype
        w.copy_(wr)
        if layout=='NN':t.copy_(w.T)
        for j in range(4):
            z=torch.randn((m,k),device='cuda',dtype=torch.bfloat16)
            if j==1:z.mul_(.033);z[:,:32]=0
            if j==2:z.mul_(4.);z[0,::257]=45.;z[1::5]=0.
            if j==3:z[-max(1,m//3):].zero_();z[0,0]=100.
            inp.copy_(z)
            a=reference()
            g0.replay();y1.fill_(float('nan'));g1.replay()
            valid=(bits(a,y0) and bits(a,y1) and bits(a,alt()))
            if not valid:
                return dict(**opts,exact=False,checks=checked,fail_layer=layer,fail_input=j)
            checked+=1
    us=measure(g0,g1)
    return dict(**opts,exact=True,checks=checked,layers=41,old=us[0],new=us[1],delta=round(us[0]-us[1],4),gain=round(100*(1-us[1]/us[0]),3))
def main():
    assert not Path('checks80.jsonl').exists()
    assert T.get_device_properties(0).gcnArchName.split(':')[0]=='gfx938'
    torch.manual_seed(4280)
    items=list(csv.DictReader(Path('summary.csv').open()))
    assert len(items)==128
    priority=[12,18,24,6,48,42]
    items.sort(key=lambda t:(priority.index(int(t['m'])) if int(t['m']) in priority else int(t['m']),t['op']))
    stream=T.Stream();stream.wait_stream(T.current_stream())
    with torch.inference_mode(), T.stream(stream):
        weights=[load(i) for i in range(1,42)]
        print('ALL_HEADS_LOADED',len(weights),flush=True)
        for item in items:
            try:r=trial(item,weights)
            except Exception as ex:
                print('D80_FAILURE',item,type(ex).__name__,str(ex)[:180],flush=True)
                raise
            print('D80',json.dumps(r),flush=True)
            with open('checks80.jsonl','a') as f:print(json.dumps(r),file=f)
    T.synchronize()
    print('D80_PROBE_DONE',len(items),flush=True)
if __name__=='__main__':main()

