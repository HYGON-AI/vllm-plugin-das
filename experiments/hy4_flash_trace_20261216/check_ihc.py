"""Validate real weights across the target stack with graph replay."""
from bench_ihc import *
from hcu_vllm_das.models.hy_v4_flash.ihc_pre_gfx938 import tuned_pre
@torch.inference_mode()
def run_check():
    layers=sorted(int(k.split('.')[2]) for k in index if k.endswith('hc_attn_layer.hc_pre.hc_fn') and k.startswith('model.layers.'))
    summary=[]
    for idx in layers:
        for sub in ['attn','mlp']:
            if f'model.layers.{idx}.hc_{sub}_layer.hc_pre.hc_fn' not in index:continue
            w=params(idx,sub)
            for n in (60,2320):
                x=torch.randn(n,4,3072,device=dev,dtype=torch.bfloat16)
                ref=lambda:impl.triton_ihc_pre(x,*w,2.,1e-6,1e-5)
                test=lambda:tuned_pre(x,*w,2.,1e-6,1e-5)
                y,g=ref()
                o,b=test()
                if idx==0:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        o,b=test()
                    x.mul_(0.67)
                    graph.replay()
                    y,g=ref()
                delta=(o.float()-y.float()).abs()
                vals=[float((g-b).abs().max()),float(delta.max()),float((delta>0).float().mean()),float(delta.norm()/y.float().norm())]
                assert all(map(math.isfinite,vals)),(idx,sub,n,vals)
                summary.append(vals)
    print("IHC_CHECK",len(summary),[max(col) for col in zip(*summary)],flush=True)
    assert max(r[0] for r in summary)<5.e-5 and max(r[3] for r in summary)<0.0005
    print('IHC_CHECK_PASS')
with torch.cuda.stream(torch.cuda.Stream()):
    run_check()
