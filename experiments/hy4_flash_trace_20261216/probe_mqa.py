"""Measure exact IndexPool Top511 membership with real page-strided AITER MQA.
No changes to the global adapter or fallback contract. Full-layer timing includes compact copies.
"""
import argparse,json,random,statistics
import torch
from hcu_adapter.kernels.indexer_topk_lightop import select_indexpool_groups
from hcu_adapter.kernels._paged_mqa_mask_triton import owned_logits_mask
from hcu_adapter.kernels.vllm_paged_mqa_aiter import fp32_paged_mqa_logits
import aiter
p=argparse.ArgumentParser()
p.add_argument('--device',type=int,default=0)
p.add_argument('--repeat',type=int,default=7)
p.add_argument('--stride',type=int,default=2015232)
p.add_argument('--compact',action='store_true')
p.add_argument('--quick',action='store_true')
a=p.parse_args()
device=torch.device('cuda',a.device)
torch.cuda.set_device(device)
torch.manual_seed(776)
assert torch.version.hip and torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]=='gfx938'
assert a.stride>=8448 and a.stride%4==0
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
            st,en=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            st.record(); paths[name](); en.record()
            samples[name].append((st,en))
    torch.cuda.synchronize()
    return {k:round(statistics.median(a.elapsed_time(b) for a,b in v),4) for k,v in samples.items()}

def select(scores,bounds):
    val=select_indexpool_groups(scores,bounds,511)
    assert val is not None, 'Expected native Top511 path'
    return val

@torch.inference_mode()
def masked_boundary():
    rows,width=21,26560
    scores=torch.randn((rows,width),device=device,dtype=torch.float32)
    bounds=torch.tensor([0,1,4,511,512,513,1024,2047,2048,4096,4097,8191,8192,8193,
                         10333,12432,23105,25337,26558,26559,26560],device=device,dtype=torch.int32)
    scores[:,:6]=torch.tensor([0.,-0.,-float('inf'),float('nan'),float('inf'),42.],device=device)
    scores.masked_fill_(torch.arange(width,device=device)[None,:]>=bounds[:,None],float('nan'))
    out=select(owned_logits_mask(scores,bounds.clamp_min(1)),bounds)
    assert torch.equal(out,select(scores,bounds))
    assert ((out==-1)|((out>=0)&(out<bounds[:,None]))).all().item()
    print('Boundary checks passed',flush=True)

@torch.inference_mode()
def probe(rows,width,nreq):
    # One compact table per request. Physical pages are shared at the prefix.
    npages=width//64
    private=(npages+15)//16
    pages=npages+private*(nreq-1)
    assert pages*a.stride<2**32 and rows*width<2**31
    if torch.cuda.mem_get_info()[0]<pages*a.stride+2**30:
        raise RuntimeError('Insufficient headroom for isolated strided cache')
    workspace=torch.empty((pages,a.stride),device=device,dtype=torch.uint8)
    cache=workspace[:,:8448].view(pages,64,1,132)
    # Page-tail K scales following 64 * 128 FP8 bytes, not interleaved row scales.
    storage=workspace[:,:8448]
    storage[:,:8192].copy_((torch.randn((pages,8192),device=device)*.5).to(torch.float8_e4m3fn).view(torch.uint8))
    storage[:,8192:].copy_((torch.rand((pages,64),device=device)*.25+.1).view(torch.uint8))
    table=torch.arange(npages,dtype=torch.int32,device=device).repeat(nreq,1)
    table[:,-private:]+=torch.arange(nreq,dtype=torch.int32,device=device)[:,None]*private
    table=torch.randperm(pages,device=device,dtype=torch.int32)[table]
    q=torch.randn(rows,1,32,128,device=device)*.25
    q[:,:,16:,:]=0
    q=q.to(torch.float8_e4m3fn)
    weights=torch.randn(rows,32,device=device)*.01
    weights[:,16:]=0
    owner=(torch.arange(rows,device=device)*nreq//rows).int()
    upper=width-1-(torch.arange(rows,device=device,dtype=torch.int32)%2000)
    chunk=(128*1024*1024//4)//width
    def score(path):
        data,idx=cache,table
        if path=='compact':
            data=storage.index_select(0,table.reshape(-1).long()).view(-1,64,1,132)
            idx=torch.arange(table.numel(),device=device,dtype=torch.int32).reshape_as(table)
        results=[]
        for start in range(0,rows,chunk):
            sl=slice(start,start+chunk)
            bounds=upper[sl]
            lengths=bounds.clamp_min(1).int()[:,None].contiguous()
            tab=idx[owner[sl]]
            if path=='stock':
                logits=fp32_paged_mqa_logits((q[sl],None),data,weights[sl],lengths,tab,None,width)
            else:
                logits=aiter.paged_mqa_logits(q[sl],data,weights[sl],lengths.reshape(-1),tab.contiguous(),width,clean_logits=False)
            results.append(select(logits,bounds))
        return torch.cat(results)
    paths={'stock':lambda:score('stock'),'raw':lambda:score('raw')}
    if a.compact:
        paths['compact']=lambda:score('compact')
    ref=paths['stock']()
    for key,f in paths.items():
        comp=f()
        bad=int((comp!=ref).sum().item())
        assert bad==0,(key,bad)
    times=time_paths(paths)
    print('RESULT',json.dumps(dict(rows=rows,width=width,stride=cache.stride(),nreq=nreq,chunk=chunk,
                            exact=True,ms=times,speedup={k:round(times['stock']/t,4) for k,t in times.items()})),flush=True)
masked_boundary()
probe(433 if a.quick else 2491,77376,1 if a.quick else 3)
probe(1263 if a.quick else 2072,26560,1 if a.quick else 8)
