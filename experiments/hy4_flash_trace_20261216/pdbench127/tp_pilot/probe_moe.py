"""No vLLM service. Compare AITER kernels against the repo's independent torch_reference."""
from pathlib import Path
import ast, sys, json, math, torch
import tp_moe
root=Path(sys.argv[1])
props=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and props.gcnArchName.split(':')[0]=='gfx938' and props.multi_processor_count==64
assert torch.cuda.mem_get_info()[0]>12*1024**3
spec=Path(__file__).parent/'qualify_flash_w4a8_native.py'
for func in ast.parse(spec.read_text()).body:
    if isinstance(func,ast.FunctionDef) and func.name in ('torch_reference','error','checked','latency'):
        exec(compile(ast.Module([func],[]),str(spec),'exec'))
from aiter.moe import get_aiter_moe_config as get, MoeSolutionType as T, MoeQuantType as Q, aiter_moe_shfl_weight, aiter_moe
def config(m):
    ok,c=get(m,512,1536,1536,1536,16,0,torch.bfloat16,Q.W4A8,activation='silu',gated=True,spec_sol_type=T.MOE_C)
    assert ok and c.need_shuffle and not c.need_shuffle_scale and c.dtype==torch.bfloat16 and c.solution_type==T.MOE_C
    return c
def pack(ct):return (((ct<<4)|(ct>>4))^0x88).contiguous().view(torch.int8)
with torch.inference_mode():
    tp_moe.generate(root,sys.argv[2])
    info=tp_moe.install(root,False)
    c=config(1)
    print('active',info,c,flush=True)
    torch.manual_seed(20261218)
    ct1=torch.randint(0,256,(512,1536,768),dtype=torch.uint8,device='cuda')
    ct2=torch.randint(0,256,(512,1536,384),dtype=torch.uint8,device='cuda')
    w1,w2=aiter_moe_shfl_weight(pack(ct1),pack(ct2),c)
    s1,s2=[(torch.rand(512,1536,1,device='cuda')*.05+.03).bfloat16() for _ in range(2)]
    q1,q2=s1.float()/16,s2.float()/16
    items=[]
    for m in [1,16,256,2048,4176,8192]:
        c=config(m)
        x=(torch.randn(m,1536,device='cuda')*2).bfloat16()
        ids=torch.randn(m,512,device='cuda').topk(16).indices.int()
        w=torch.softmax(torch.randn(m,16,device='cuda'),-1)
        def fn():
            return aiter_moe(x,w1,w2,w,ids,moe_config=c,activation='silu',w1_scale=q1,w2_scale=q2,
                    use_weight_shuffle=True,output_dtype=torch.bfloat16,gemm1_limit=10.)
        y=fn()
        torch.cuda.synchronize()
        assert bool(y.isfinite().all())
        sample=torch.linspace(0,m-1,min(m,8),device=x.device).long()
        ref,clip=torch_reference(x[sample],w[sample],ids[sample],ct1,ct2,s1,s2)
        e=checked(y[sample],ref)
        us=latency(fn)
        items.append(dict(m=m,sampled=len(sample),clip=clip,us=us,**e))
        (root/'micro.json').write_text(json.dumps(items,indent=2))
        print(items[-1],flush=True)
    (root/'passed.json').write_text(json.dumps(dict(sha256=info['sha256'],nrmse_max=max(r['nrmse'] for r in items))))
