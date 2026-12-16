"""Use deployed HIP kernels, real HY4-Flash weights, synthetic bf16 residuals."""
import random, os, json, statistics as st, sys, math
from pathlib import Path
from safetensors import safe_open
import torch
from vllm.models.hy_v4.amd import triton_ihc as impl
from time import perf_counter
dev='cuda'
torch.cuda.set_device(0)
torch.manual_seed(7259)
random.seed(658)
print('DEVICE',torch.cuda.get_device_properties(0),impl.__file__)
assert impl._BLOCK_K==1024 and impl._PRE_STAGE1_WARPS==8
root=Path(os.environ['HY4_FLASH_MODEL_PATH'])
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
def load(layer,sub,part):
    key=f'model.layers.{layer}.hc_{sub}_layer.hc_pre.hc_{part}'
    with safe_open(str(root/index[key]),framework='pt',device='cpu') as f:
        t=f.get_tensor(key)
        return t.to(dev,dtype=torch.float32).contiguous()
def params(layer=0,sub='attn'):
    return [load(layer,sub,k) for k in ['fn','scale','base']]
def kernels(x,w,scale,base,k,nw,bd=1024,w2=4):
    n=x.shape[0]
    splits=(12288+k-1)//k
    out=torch.empty(n,3072,dtype=x.dtype,device=dev)
    post=torch.empty(n,4,dtype=torch.float32,device=dev)
    p=torch.empty(n,splits,9,dtype=torch.float32,device=dev)
    def stage1():
        impl._ihc_pre_stage1[(n,splits)](x,w,p,K_TOTAL=12288,HC_MULT=4,HC_POW2=4,NUM_SPLITS=splits,BLOCK_K=k,
            PARTIAL_STRIDE=9,num_warps=nw,enable_fp_fusion=False)
    def stage2():
        impl._ihc_pre_stage2[(n,(3072+bd-1)//bd)](x,p,scale,base,out,post,HIDDEN_SIZE=3072,K_TOTAL=12288,
            HC_MULT=4,HC_POW2=4,NUM_SPLITS=splits,PARTIAL_STRIDE=9,BLOCK_D=bd,MAGNITUDE=2.,NORM_EPS=1.e-5,HC_EPS=1.e-6,num_warps=w2,enable_fp_fusion=False)
    def call():
        stage1()
        stage2()
    return [stage1,stage2,call],(out,post)
def graph(fn,count):
    fn();fn()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        for _ in range(count):fn()
    return g
def measure(g,count,reps):
    e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    g.replay();e0.record()
    for _ in range(reps):g.replay()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1)*1000/(count*reps)
def run(n,options):
    x=torch.randn((n,4,3072),device=dev,dtype=torch.bfloat16)
    ws=params()
    y,g=impl.triton_ihc_pre(x,*ws,2.,1.e-6,1.e-5)
    loops=16 if n<256 else 3
    reps=6 if n<256 else 2
    data={}
    for opt in options:
        funcs,(o,b)=kernels(x,*ws,*opt)
        graphs=[graph(f,loops) for f in funcs]
        graphs[2].replay()
        delta=(o.float()-y.float()).abs()
        gate=(g-b).abs()
        stats=dict(max_gate=gate.max().item(),max_y=delta.max().item(),p_changed=(delta>0).float().mean().item(),
                   rel_l2=(delta.norm()/y.float().norm()).item())
        assert stats['rel_l2']<0.0005 and stats['max_gate']<5.e-5 and torch.isfinite(o).all(),stats
        if opt==(1024,8):assert torch.equal(o,y) and torch.equal(g,b)
        data[opt]=dict(graphs=graphs,samples=[[] for _ in funcs],stats=stats,keep=(funcs,o,b))
    for _ in range(9):
        order=list(options);random.shuffle(order)
        for opt in order:
            d=data[opt]
            for a,v in zip(d['graphs'],d['samples']):v.append(measure(a,loops,reps))
    for opt in options:
        d=data[opt]; times=[round(st.median(a),3) for a in d['samples']]
        print('IHC',json.dumps(dict(rows=n,config=opt,stage1=times[0],stage2=times[1],pre=times[2],**d['stats'])),flush=True)
    torch.cuda.synchronize()
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()),torch.inference_mode():
        for n in [int(v) for v in sys.argv[1:]] or [2320,2565,60,24,66,8192]:
            run(n,[(1024,8),(512,4),(512,8),(1024,4),(2048,4),(2048,8),(4096,4),(2048,2)])
    print('IHC_ALL_PASS',flush=True)
