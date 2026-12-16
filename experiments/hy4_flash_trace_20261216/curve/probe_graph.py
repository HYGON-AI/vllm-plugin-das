"""Capture a single H32 query batch with isolated native-sink scheduler instances."""
from probe_fp8 import *
@torch.inference_mode()
def check(pages):
    cache=cache_pages(pages)
    q=torch.randn((1,66,32,576),device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,32,device=device,dtype=torch.float32)
    ids=make_indices(66,pages)
    def part(s,t):
        metadata,_=vendor.get_mla_metadata()
        return vendor.flash_mla_with_kvcache(q=q[:,s:t],k_cache=cache,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=metadata,softmax_scale=576**-.5,is_fp8_kvcache=True,
            indices=ids[:,s:t].clone(),attn_sink=sink)
    def split(k):
        if k==66:return part(0,66)
        l,lse=part(0,k)
        r,rlse=part(k,66)
        return torch.cat([l,r],1),torch.cat([lse,rlse],-1)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs={}
    with torch.cuda.stream(stream):
        for size in (66,60,64):
            for _ in range(4):split(size)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):
                result=split(size)
            graphs[size]=(g,result)
    torch.cuda.current_stream().wait_stream(stream)
    exact=True
    err=[0.,0.]
    for i in range(8):
        q.normal_(0,.125)
        ids.copy_(make_indices(66,pages))
        if i%2:
            ids[:,64,:]=-1
            ids[:,65,1:]=-1
            ids[:,63,509:]=-1
            sink[::2]=-torch.inf
        else:
            sink.uniform_(-1.,1.)
        copy=ids.clone()
        ref=split(66)
        for k,(g,outs) in graphs.items():
            g.replay()
            for j,(x,y) in enumerate(zip(ref,outs)):
                torch.testing.assert_close(x,y,rtol=.01,atol=.01)
                exact=exact and torch.equal(x,y)
                err[j]=max(err[j],float(torch.where(x.isfinite(),(x-y).abs(),0.).max()))
        assert torch.equal(ids,copy)
    assert exact or max(err)<0.01
    sink.uniform_(-1.,1.)
    ids.copy_(make_indices(66,pages))
    timings=[measure({str(k):g.replay for k,(g,_) in graphs.items()}) for _ in range(3)]
    print('RESULT',json.dumps(dict(pages=pages,page_step=a.page_step,checks=24,exact=exact,max_abs=err,median_ms=timings)),flush=True)
for pages in (1664,4864):check(pages)
