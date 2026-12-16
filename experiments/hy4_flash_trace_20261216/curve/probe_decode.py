"""Use slices of a single set of inputs for the neighborhood around 64 Q rows."""
from probe_fp8 import *
@torch.inference_mode()
def check(heads):
    pages=1664
    cache=cache_pages(pages)
    q=torch.randn(1,72,heads,576,device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,heads,device=device,dtype=torch.float32)
    if heads==32:ids=make_indices(72,pages)
    else:
        last=pages*64-1-torch.arange(72,device=device)
        idx=last[:,None]-511+torch.arange(512,device=device)
        ids=(torch.randperm(pages,device=device)[idx//64]*64+idx%64).int().unsqueeze(0)
    def once(s,t):
        metadata,_=vendor.get_mla_metadata()
        return vendor.flash_mla_with_kvcache(q=q[:,s:t],k_cache=cache,block_table=None,cache_seqlens=None,head_dim_v=512,tile_scheduler_metadata=metadata,softmax_scale=576**-.5,is_fp8_kvcache=True,indices=ids[:,s:t].clone(),attn_sink=sink)
    ref=once(0,66)
    funcs={str(n):(lambda n=n:once(0,n)) for n in a.sizes}
    def split(k):
        l,lse=once(0,k)
        r,rlse=once(k,66)
        return torch.cat([l,r],1),torch.cat([lse,rlse],-1)
    for k in [60,64]:
        for x,y in zip(ref,split(k)):
            torch.testing.assert_close(x,y,rtol=0.01,atol=0.01)
        funcs[str(k)+'+'+str(66-k)]=lambda k=k:split(k)
    for i in range(3):print('RESULT',json.dumps(dict(heads=heads,repeat=i,wall_gpu_ms=measure(funcs))),flush=True)
for heads in (32,64):check(heads)
