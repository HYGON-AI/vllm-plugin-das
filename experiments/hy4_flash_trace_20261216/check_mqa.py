"""Production-candidate Top511 differential benchmark with poisoned unmapped pages."""
import importlib.util
from pathlib import Path
import torch, argparse, statistics, random, json
from hcu_adapter.kernels.indexer_topk_lightop import select_indexpool_groups
from hcu_adapter.kernels.vllm_paged_mqa_aiter import fp32_paged_mqa_logits
from hcu_adapter.kernels._paged_mqa_mask_triton import owned_logits_mask
import aiter

spec=importlib.util.spec_from_file_location('prefix',Path(__file__).resolve().parents[2]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/indexpool_scored_prefix.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
p=argparse.ArgumentParser()
p.add_argument('--device',type=int,default=0)
p.add_argument('--repeat',type=int,default=7)
p.add_argument('--stride',nargs='+',type=int,default=[8448,2015232])
p.add_argument('--full',action='store_true')
a=p.parse_args()
device=torch.device('cuda',a.device)
torch.cuda.set_device(device)
torch.manual_seed(8345)
assert torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]=='gfx938'
assert getattr(aiter.paged_mqa_logits,'supports_page_stride',False) is True

def time_paths(paths):
    for f in paths.values():
        for _ in range(3):
            f()
    torch.cuda.synchronize()
    samples={name:[] for name in paths}
    rng=random.Random(101)
    for _ in range(a.repeat):
        for name in rng.sample(list(paths),len(paths)):
            s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            s.record()
            paths[name]()
            e.record()
            samples[name].append((s,e))
    torch.cuda.synchronize()
    return {k:round(statistics.median(x.elapsed_time(y) for x,y in v),4) for k,v in samples.items()}

@torch.inference_mode()
def test(tokens,width,nreq,stride):
    assert stride >=8448 and stride%4==0
    cols=width//64
    private=(cols+15)//16
    pages=cols+private*(nreq-1)+1
    assert torch.cuda.mem_get_info()[0]>pages*stride+2**30
    # Include a nonzero layer storage offset, NoPE bytes and per-key scales.
    buf=torch.empty((pages+1,stride),device=device,dtype=torch.uint8)[1:,:8448]
    cache=buf.view(pages,64,132)
    buf[:,:8192].copy_((torch.randn((pages,8192),device=device)*.5).to(torch.float8_e4m3fn).view(torch.uint8))
    buf[:,8192:].copy_((torch.rand((pages,64),device=device)*.25+.1).view(torch.uint8))
    table=torch.arange(cols,dtype=torch.int32,device=device).repeat(nreq,1)
    table[:,-private:]+=torch.arange(nreq,dtype=torch.int32,device=device)[:,None]*private
    table=1+torch.randperm(pages-1,device=device,dtype=torch.int32)[table]
    # A live table can expose model-sized capacity. Only the visible prefix is mapped.
    table=torch.nn.functional.pad(table,(0,1280-cols),value=-1)
    table=table[:,:cols]
    q=torch.randn(tokens,1,32,128,device=device)*.25
    q[:,:,16:,:]=0
    q=q.to(torch.float8_e4m3fn)
    weights=torch.randn(tokens,32,device=device)*.01
    weights[:,16:]=0
    owner=torch.arange(tokens,device=device)*nreq//tokens
    upper=width-1-(torch.arange(tokens,device=device,dtype=torch.int32)%2000)
    chunk=(128*1024*1024//4)//width
    def stock():
        results=[]
        for start in range(0,tokens,chunk):
            sl=slice(start,start+chunk)
            bounds=upper[sl]
            lengths=bounds.clamp_min(1).int()[:,None].contiguous()
            logits=fp32_paged_mqa_logits((q[sl],None),cache.unsqueeze(2),weights[sl],lengths,table[owner[sl]],None,width)
            taken=select_indexpool_groups(logits,bounds,511)
            assert taken is not None
            results.append(taken)
        return torch.cat(results)
    def candidate(mode,tab,lens,select=select_indexpool_groups):
        return mod.score_prefix((mode,aiter.paged_mqa_logits,select),q,cache,weights,tab,owner,lens,width,chunk)
    paths={'stock':stock,'direct':lambda:candidate('direct',table,upper),'compact':lambda:candidate('compact',table,upper)}
    ref=stock()
    for name,func in paths.items():
        got=func()
        assert got is not None and torch.equal(got,ref), name
    times=time_paths(paths)
    # Pending rows include zero-length, partial dispatch and empty pages.
    # Poison all logically absent entries with both signed underflow and overflow.
    upper[owner==0]=0
    upper[owner==1]=upper[owner==1]//2
    upper[-9:]=torch.tensor([0,1,63,64,65,511,512,513,width],device=device)
    real_max=upper.new_zeros((nreq,))
    real_max.scatter_reduce_(0,owner,upper,reduce='amax',include_self=True)
    active=torch.arange(cols,device=device)[None,:]*64 < real_max[:,None]
    poisoned=table.masked_fill(~active,-1)
    poisoned[0]=pages+77
    ref=stock()
    for mode in ['direct','compact']:
        used=mod._validated_layout(cache,poisoned,owner,upper,width)
        assert torch.equal(used[active],table[active])
        assert bool(((used>0)&(used<pages)).all())
        got=candidate(mode,poisoned,upper)
        assert got is not None and torch.equal(got,ref),mode
        assert ((got==-1)|((got>=0)&(got<upper[:,None]))).all().item()
        assert bool((candidate(mode,poisoned,torch.zeros_like(upper))==-1).all())
        assert candidate(mode,poisoned,upper,lambda *_:None) is None
    # Narrowed candidate must never activate for the shorter bucket.
    assert mod.score_prefix(('compact',aiter.paged_mqa_logits,select_indexpool_groups),
             q,cache,weights,poisoned,owner,upper,26560,1263) is None
    bad=poisoned.clone()
    for sentinel in (0,-1,pages+1):
        bad[-1,0]=sentinel
        try:
            mod._validated_layout(cache,bad,owner,upper,width)
        except ValueError:
            pass
        else:
            raise AssertionError("active invalid page must stop before gather")
    for value in (-1,nreq):
        out_of_range=owner.clone()
        out_of_range[0]=value
        try:
            mod._validated_layout(cache,table,out_of_range,upper,width)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid owner must stop before gather")
    paths_ms={k:round(times['stock']/v,4) for k,v in times.items()}
    print('RESULT',json.dumps(dict(tokens=tokens,width=width,nreq=nreq,chunk=chunk,stride=stride,
                          exact=True,poison=True,ms=times,speedup=paths_ms)),flush=True)

for stride in a.stride:
    cases=[(2481,77376,8),(2565,77248,6),(2564,76864,8),(2564,76416,6),(2566,75456,8)]
    if a.full:
        cases=[(2564+i%3,w,6 if i%2 else 8) for i,w in enumerate(range(75456,77377,64))]
    for t,w,n in cases:
        test(t,w,n,stride)
