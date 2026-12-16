"""Single-card synthetic PCP16 prefill. No vLLM service, weight loads or requests.
Models two local PCP segments per request and Core's bounded BF16 workspace.
"""
import argparse, json, os, random, statistics
os.environ['FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL']='1'
os.environ.pop('FLASH_MLA_DISABLE_DSA_MLS_PREFILL',None)
os.environ.pop('FLASH_MLA_FORCE_DSA_MLS_PREFILL',None)
import torch
from torch.nn import functional as F
from vllm import _custom_ops as ops
from vllm.v1.attention.backends.utils import split_prefill_chunks
from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index as convert
from flash_mla import flash_mla_interface as fm

p=argparse.ArgumentParser()
p.add_argument('--device',type=int,default=0)
p.add_argument('--cases',nargs='+',default=['256x8','1mx3'])
p.add_argument('--repeat',type=int,default=7)
p.add_argument('--profile',action='store_true')
p.add_argument('--pitch',type=int,default=1)
p.add_argument('--block',type=int,choices=[64,256],default=256)
p.add_argument('--rank',type=int,default=0)
p.add_argument('--workspace',type=int,default=655360)
p.add_argument('--lean',action='store_true',help='also time a fused-by-request single-copy candidate')
p.add_argument('--coalesce-only',action='store_true',help='skip stock dual-row chunks to fit larger workspace')
p.add_argument('--shared',action='store_true',help='test a proven shared physical prefix')
a=p.parse_args()
assert 0<=a.rank<16 and 1<=a.pitch<=16 and 309249<=a.workspace<=1638400 and 3<=a.repeat<=31
torch.cuda.set_device(a.device)
device=torch.device('cuda',a.device)
assert torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]=='gfx938'
torch.manual_seed(3307)
print('settings',fm.__file__,vars(a),flush=True)
# Cases are synthetic FIFO slices of the actual 40960-token operating point.
# Each entry is (already completed query suffix, tokens in this scheduling step).
workloads={
    '256x8':(101376,[(0,4609)]*8),
    '256x9':(101376,[(0,4609)]*8+[(0,4088)]),
    '256tail':(101376,[(4088,521)]+[(0,4609)]*7),
    '256x1':(101376,[(0,4609)]),
    '1mx3':(292864,[(0,16385),(0,16385),(0,8190)]),
    '1mx4':(292864,[(12288,4097),(0,16385),(0,16385),(0,4093)]),
    '1mx2':(292864,[(0,16385)]*2),
    '1mx1':(292864,[(0,16385)]),
}

def measure(funcs):
    for fn in funcs.values():
        for _ in range(3): fn()
    torch.cuda.synchronize()
    pairs={k:[] for k in funcs}
    rng=random.Random(543)
    for _ in range(a.repeat):
        for k in rng.sample(list(funcs),len(funcs)):
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            funcs[k]()
            stop.record()
            pairs[k].append((start,stop))
    torch.cuda.synchronize()
    times={k:[x.elapsed_time(y) for x,y in v] for k,v in pairs.items()}
    return {k:round(statistics.median(v),5) for k,v in times.items()}, {k:[round(min(v),4),round(max(v),4)] for k,v in times.items()}

def chunks(ends,counts,table,work):
    starts=[]
    row_to_req=[]
    entries=[]
    offset=0
    for lo,hi in split_prefill_chunks(torch.tensor(ends,dtype=torch.int32),a.workspace):
        n=0
        st=[]
        left=offset
        for i in range(lo,hi):
            st.append(n)
            n+=ends[i]
            row_to_req.extend([i]*counts[i])
            offset+=counts[i]
        starts.extend(st)
        entries.append((lo,hi,slice(left,offset),n))
    starts=torch.tensor(starts,dtype=torch.int32,device=device)
    return (torch.tensor(row_to_req,dtype=torch.int32,device=device),starts,
            [(sl,table[lo:hi],starts[lo:hi],work[:n]) for lo,hi,sl,n in entries])

@torch.inference_mode()
def run(case):
    prefix,steps=workloads[case]
    b=a.block
    assert prefix%b==0 and sum(length for _,length in steps)<=40960
    segments=[]
    for req,(done,nt) in enumerate(steps):
        size=(nt+31)//32
        for idx in (a.rank,31-a.rank):
            length=min(size,nt-idx*size)
            if length>0:
                segments.append((req,prefix+done+idx*size,length))
    assert {s[0] for s in segments}==set(range(len(steps)))
    rows=sum(s[2] for s in segments)
    lengths=[s[2] for s in segments]
    ends=[s[1]+s[2] for s in segments]
    unique_ends=[max(start+count for i,start,count in segments if i==n) for n in range(len(steps))]
    unique_counts=[sum(count for i,start,count in segments if i==n) for n in range(len(steps))]
    cols=(max(ends)+b-1)//b
    shared=prefix//b
    pages=shared+(cols-shared)*len(steps)
    rowbytes=(pages-1)*a.pitch*b*656+b*656
    # Reserve at least 4 GiB beyond the cache, workspace and working copies.
    estimate=rowbytes+pages*b*656+a.workspace*1152+rows*1200000+4*1024**3
    free=torch.cuda.mem_get_info()[0]
    assert free>estimate,(free,estimate)
    torch.cuda.reset_peak_memory_stats()
    cache=torch.empty((pages,b,656),device=device,dtype=torch.uint8)
    for start in range(0,pages*b,32768):
        end=min(pages*b,start+32768)
        kc=torch.randn((end-start,512),device=device,dtype=torch.bfloat16)*.25
        rope=torch.randn((end-start,64),device=device,dtype=torch.bfloat16)*.125
        ids=torch.arange(start,end,dtype=torch.int64,device=device)
        ops.concat_and_cache_mla(kc,rope,cache.view(-1,64,656),ids,'fp8_ds_mla',torch.ones((),device=device),False)
    if a.pitch>1:
        spaced=torch.empty(((pages-1)*a.pitch+1,b,656),device=device,dtype=torch.uint8)[::a.pitch]
        spaced.copy_(cache)
        cache=spaced
    flat=cache.as_strided((((pages-1)*a.pitch+1)*(b//64),64,1,656),(64*656,656,656,1))
    order=torch.randperm(pages,device=device,dtype=torch.int32)
    tab=torch.cat([order[:shared].expand(len(steps),-1),order[shared:].view(len(steps),-1)],dim=1).contiguous()
    table=tab[torch.tensor([e[0] for e in segments],device=device)].contiguous()
    work=torch.empty((a.workspace,576),device=device,dtype=torch.bfloat16)
    padded=torch.empty((rows,64,512),device=device,dtype=torch.bfloat16)
    compact=torch.empty((rows,32,512),device=device,dtype=torch.bfloat16)
    dual=chunks(ends,lengths,table,work)
    merged=chunks(unique_ends,unique_counts,tab,work)
    q=torch.randn(rows,32,576,device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,32,device=device,dtype=torch.float32)
    scale=256**-.5
    positions=torch.cat([torch.arange(start+1,start+count+1,device=device) for _,start,count in segments])
    width=(positions//4-2)//511
    group=torch.arange(511,device=device)[None,:]*width[:,None]+(torch.rand(rows,511,device=device)*width[:,None]).long()
    logical=(group[:,:,None]*4+torch.arange(4,device=device)).reshape(rows,2044)
    logical=torch.cat((logical,positions[:,None]-4+torch.arange(4,device=device)),1)
    valid=2048-(torch.arange(rows,device=device,dtype=torch.int32)%4)
    logical.masked_fill_(torch.arange(2048,device=device)[None,:]>=valid[:,None],-1)
    logical=logical.int()
    assert ((logical<positions[:,None])&(logical>=-1)).all().item()
    def remap(plan=None):
        kwargs={} if plan is None else dict(HAS_PREFILL_WORKSPACE=True,prefill_workspace_request_ids=plan[0],
                                            prefill_workspace_starts=plan[1],return_valid_counts=True)
        return convert(dual[0],table,logical,BLOCK_SIZE=b,BLOCK_STRIDE_ROWS=b*a.pitch if b!=64 or a.pitch!=1 else None,
                       NUM_TOPK_TOKENS=2048,**kwargs)
    def fp8():
        phys=remap()
        scheduler,_=fm.get_mla_metadata()
        out,_=fm.flash_mla_with_kvcache(q=q.unsqueeze(0),k_cache=flat,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=scheduler,softmax_scale=scale,is_fp8_kvcache=True,
            indices=phys.unsqueeze(0).clone(),attn_sink=sink)
        return out[0]
    def gather(plan):
        for sl,t,s,w in plan[2]:
            ops.cp_gather_and_upconvert_fp8_kv_cache(cache,w,t,s,len(t))
    def complete(plan,lean=False):
        indices,counts=remap(plan)
        for sl,t,s,w in plan[2]:
            ops.cp_gather_and_upconvert_fp8_kv_cache(cache,w,t,s,len(t))
            x=F.pad(q[sl],(0,0,0,32))
            sk=F.pad(sink,(0,32),value=-float('inf'))
            ind=indices[sl].masked_fill(torch.arange(2048,dtype=torch.int32,device=device)[None,:]>=counts[sl,None],-1)
            out,_,_=fm.flash_mla_sparse_fwd(x,w.unsqueeze(1),ind.unsqueeze(1),scale,512,attn_sink=sk)
            if lean:
                compact[sl].copy_(out[:,:32])
            else:
                padded[sl].copy_(out)
                compact[sl].copy_(padded[sl,:32])
            del out,x,ind
        return compact
    physical=remap()
    expected=table[dual[0][:,None].long(),logical.clamp_min(0).long()//b]*(b*a.pitch)+logical%b
    assert torch.equal(physical,expected.masked_fill(logical<0,-1))
    for plan in (dual,merged):
        ix,count=remap(plan)
        assert torch.equal(count,valid)
        assert torch.equal(ix.masked_fill(logical<0,-1),(logical+plan[1][plan[0].long(),None]).masked_fill(logical<0,-1))
        for sl,t,s,w in plan[2]:
            assert int(ix[sl].max())<w.shape[0]
            ops.cp_gather_and_upconvert_fp8_kv_cache(cache,w,t,s,len(t))
            sample=torch.tensor([0,63,64,prefix//2,prefix-1],device=device)
            row=cache[t[:,sample//b].long(),sample%b].reshape(-1,656)
            ref=(row[:,:512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1,4,128)
                  *row[:,512:528].contiguous().view(torch.float32)[:,:,None]).reshape(-1,512).bfloat16()
            expected=torch.cat((ref,row[:,528:].contiguous().view(torch.bfloat16)),1)
            torch.testing.assert_close(w[(s[:,None]+sample).reshape(-1)],expected,rtol=0,atol=0)
    base=fp8()
    cand=complete(merged).clone()
    assert torch.isfinite(base).all().item() and torch.isfinite(cand).all().item()
    diff=(base.float()-cand.float()).abs()
    check=dict(maxdiff=float(diff.max()),mae=float(diff.mean()),rel_l2=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(base.float())))
    torch.testing.assert_close(base,cand,rtol=.01,atol=.01)
    funcs={'fp8_h32':fp8,'merged_gather':lambda:gather(merged),'merged_mls':lambda:complete(merged)}
    if not a.coalesce_only:
        dual_out=complete(dual)
        check['dual_vs_merged_maxdiff']=float((dual_out.float()-cand.float()).abs().max())
        torch.testing.assert_close(dual_out,cand,rtol=.01,atol=.01)
        funcs.update(dual_gather=lambda:gather(dual),dual_mls=lambda:complete(dual))
    if a.lean:
        assert torch.equal(cand,complete(merged,True))
        funcs['merged_single_copy']=lambda:complete(merged,True)
    if a.shared:
        from probe_shared_extra import shared_functions
        funcs.update(shared_functions(prefix=prefix,tab=tab,ends=unique_ends,request=merged[0],
            cache=cache,work=work,compact=compact,logical=logical,q=q,sink=sink,scale=scale,expected=cand,checks=check))
    times,ranges=measure(funcs)
    print('RESULT',json.dumps(dict(case=case,rows=rows,nreq=len(steps),nseg=len(segments),pitch=a.pitch,
          dual=[[sl.stop-sl.start,len(w)] for sl,t,s,w in dual[2]],merged=[[sl.stop-sl.start,len(w)] for sl,t,s,w in merged[2]],
          checks=check,median_ms=times,minmax_ms=ranges,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20),
          free_initial_MiB=round(free/2**20))),flush=True)
    if a.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            fp8()
            complete(merged)
            if not a.coalesce_only: complete(dual)
            if a.shared: funcs['shared_mls']()
            torch.cuda.synchronize()
        routes=[e.name for e in prof.events() if 'mls_resident' in e.name or 'flash_fwd_fixed_splitkv' in e.name]
        print('ROUTES',routes,flush=True)
        assert sum('mls_resident16_kernel' in s for s in routes)>=len(merged[2])+(0 if a.coalesce_only else len(dual[2]))+int(a.shared)
for case in a.cases:
    run(case)
