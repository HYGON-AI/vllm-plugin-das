"""Single-card synthetic PCP16 prefill. GPU block-table proof, bounded remap, fresh and warm plans.
"""
import argparse, itertools, json, os, random, statistics
os.environ['FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL']='1'
os.environ.pop('FLASH_MLA_DISABLE_DSA_MLS_PREFILL',None)
os.environ.pop('FLASH_MLA_FORCE_DSA_MLS_PREFILL',None)
import torch, time, triton
import triton.language as tl
from torch.nn import functional as F
from vllm import _custom_ops as ops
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
p.add_argument('--verify',action='store_true')
p.add_argument('--variants',nargs='+',choices=['common','shorter','different','invalid','inconsistent','zero'],default=['common'])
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
    cols=(max(ends)+b-1)//b
    shared=prefix//b
    pages=1+shared+(cols-shared)*len(steps)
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
    order=torch.randperm(pages-1,device=device,dtype=torch.int32)+1
    tab=torch.cat([order[:shared].expand(len(steps),-1),order[shared:].view(len(steps),-1)],dim=1).contiguous()
    original=tab[torch.tensor([e[0] for e in segments],device=device)].contiguous()
    work=torch.empty((a.workspace,576),device=device,dtype=torch.bfloat16)
    compact=torch.empty((rows,32,512),device=device,dtype=torch.bfloat16)
    q=torch.randn(rows,32,576,device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,32,device=device,dtype=torch.float32)
    scale=256**-.5
    positions=torch.cat([torch.arange(start+1,start+count+1,device=device) for _,start,count in segments])
    width=(positions//4-2)//511
    group=torch.arange(511,device=device)[None,:]*width[:,None]+(torch.rand(rows,511,device=device)*width[:,None]).long()
    logical=(group[:,:,None]*4+torch.arange(4,device=device)).reshape(rows,2044)
    logical=torch.cat((logical,positions[:,None]-4+torch.arange(4,device=device)),1)
    valid=2048-(torch.arange(rows,device=device,dtype=torch.int32)%4)
    # Valid draft slots are a combination of explicit row lengths, -1 holes,
    # token causality and page bounds. Exercise each in the actual timing.
    logical=logical.int()
    logical[::9,2]=-1
    logical[1::9,0]=positions[1::9].int()
    logical[2::9,3]=-(2**31)
    logical[3::9,4]=2**31-1
    logical[4::9,5]=-2
    req_per_row=torch.repeat_interleave(torch.arange(len(segments),device=device,dtype=torch.int32),
            torch.tensor(lengths,device=device),output_size=rows)
    positions=positions.int()
    # These CPU values are already known in the PCP scheduler. Transfer the
    # tiny descriptors inside the proof, never transfer the GPU block table.
    latest=[max(i for i,seg in enumerate(segments) if seg[0]==req) for req in range(len(steps))]
    # The representative row and ragged cumulative end are CPU descriptors,
    # never GPU table data. Include their creation and transfer in each plan.
    nseg=len(segments)
    nreq=len(steps)
    columns=(cols+255)//256
    cumulative=[0]+list(itertools.accumulate(unique_ends))
    max_shared=min(start for _,start,_ in segments)//b
    assert max_shared>0 and all(0<e<=cols*b for e in ends) and all(0<=r<nseg for r in latest)
    assert cache.shape[1:]==(b,656) and cache.stride()[1:]==(656,1)
    assert flat.shape[0]*64 < 2**31 and rows<=4096
    # A conservative guard: 0 is the engine's null page, not storage to read.
    def prove(table):
        if len(steps)<2 or table.dtype!=torch.int32 or table.shape!=(len(segments),cols) or not table.is_contiguous():
            return None
        cpu_desc=torch.tensor([(end,(end+b-1)//b,latest[req],req)
                for (req,_,_),end in zip(segments,ends)]+[
                (latest[r],cumulative[r],unique_ends[r],0) for r in range(nreq)],
                dtype=torch.int32,pin_memory=True)
        desc=cpu_desc.to(device,non_blocking=True)
        cutoff=torch.full((),max_shared,dtype=torch.int32,device=device)
        _prove_pages[(nseg,columns)](table,desc,cutoff,cols,pages,TILE=256)
        nshared=int(cutoff.item())
        if nshared<=0:
            return None
        common=b*nshared
        needed=cumulative[-1]-(nreq-1)*common
        if needed>len(work) or needed>=2**31:
            return None
        width=max(nshared,cols-nshared)
        packed=torch.empty((nreq+1,width),device=device,dtype=torch.int32)
        starts=torch.empty((nreq+1,),device=device,dtype=torch.int32)
        _make_tables[(nreq+1,(width+255)//256)](table,desc,packed,starts,cols,width,nseg,
                                               nshared,common,TILE=256)
        return common,desc,packed,starts,work[:needed]
    def physical(table,indices):
        scheduler,_=fm.get_mla_metadata()
        out,_=fm.flash_mla_with_kvcache(q=q.unsqueeze(0),k_cache=flat,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=scheduler,softmax_scale=scale,is_fp8_kvcache=True,
            indices=indices.unsqueeze(0),attn_sink=sink)
        return out[0]
    def bounded_indices(table,plan):
        out=torch.empty_like(logical)
        common,desc,_,starts,_=(0,None,None,None,None) if plan is None else plan
        _bound_remap[(rows,)](logical,req_per_row,positions,valid,table,desc,starts,out,
                              cols,pages,common,b*a.pitch,B=b,SHARED=plan is not None)
        return out
    def dispatch(table,plan):
        if plan is None:
            return physical(table,bounded_indices(table,None))
        common,desc,packed,starts,stage=plan
        ops.cp_gather_and_upconvert_fp8_kv_cache(cache,stage,packed,starts,len(starts))
        x=F.pad(q,(0,0,0,32))
        sk=F.pad(sink,(0,32),value=-float('inf'))
        ix=bounded_indices(table,plan)
        out,_,_=fm.flash_mla_sparse_fwd(x,stage.unsqueeze(1),ix.unsqueeze(1),scale,512,attn_sink=sk)
        compact.copy_(out[:,:32])
        return compact
    variants=list(a.variants)
    if a.verify:
        variants+= [v for v in ('shorter','different','invalid','inconsistent','zero') if v not in variants]
    for variant in variants:
        table=original.clone()
        group=[i for i,seg in enumerate(segments) if seg[0]==len(steps)-1]
        if variant=='shorter':
            # First mismatch amid an otherwise identical prefix.
            table[group,shared-5]=tab[-1,shared]
        elif variant=='different':
            table[group,0]=tab[-1,shared]
        elif variant=='invalid':
            table[group,1]=-1
            table[group,2]=pages
        elif variant=='inconsistent':
            table[0,1]=tab[0,shared]
        elif variant=='zero':
            table[group,3]=0
        plan=prove(table)
        shared_tokens=plan[0] if plan else 0
        if len(steps)>1 and variant in ('common','shorter'):
            assert shared_tokens==(shared-(5 if variant=='shorter' else 0))*b,(variant,shared_tokens)
        else:
            assert not shared_tokens,(variant,shared_tokens)
        # Explicit independent FP8 baseline. Do not read untrusted physical pages.
        mask=(logical>=0)&(logical<positions[:,None])&(torch.arange(2048,device=device)[None,:]<valid[:,None])
        selected=table[req_per_row[:,None].long(),logical.clamp(0,cols*b-1).long()//b]
        mask&=(selected>0)&(selected<pages)
        normalized=logical.masked_fill(~mask,-1)
        expect_phys=(selected*(a.pitch*b)+logical%b).masked_fill(~mask,-1)
        assert torch.equal(bounded_indices(table,None),expect_phys)
        def old():
            phys=convert(req_per_row,table,normalized,BLOCK_SIZE=b,BLOCK_STRIDE_ROWS=b*a.pitch,NUM_TOPK_TOKENS=2048)
            return physical(table,phys.clone())
        ref=old()
        test=dispatch(table,plan)
        assert torch.isfinite(ref).all().item() and torch.isfinite(test).all().item()
        diff=(test.float()-ref.float()).abs()
        torch.testing.assert_close(ref,test,rtol=.01 if plan else 0,atol=.01 if plan else 0)
        checks=dict(maxdiff=float(diff.max()),mae=float(diff.mean()),rel_l2=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(ref.float())))
        if plan:
            common,desc,packed,starts,stage=plan
            ix=bounded_indices(table,plan)
            expected_ix=torch.where(normalized>=common,normalized+starts[desc[req_per_row.long(),3].long()+1,None]-common,normalized)
            assert torch.equal(ix,expected_ix)
            assert int(ix.max())<len(stage)
            # Prove the actual gathered values at every prefix/private boundary.
            for req,end in enumerate(unique_ends):
                pos=torch.tensor([0,common-1,common,end-1],device=device)
                row=cache[table[latest[req],pos//b].long(),pos%b].reshape(-1,656)
                ref_kv=(row[:,:512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1,4,128)
                   *row[:,512:528].contiguous().view(torch.float32)[:,:,None]).reshape(-1,512).bfloat16()
                ref_kv=torch.cat((ref_kv,row[:,528:].contiguous().view(torch.bfloat16)),1)
                torch.testing.assert_close(stage[torch.where(pos>=common,pos-common+starts[req+1],pos)],ref_kv,rtol=0,atol=0)
        out=dict(case=case,variant=variant,rows=rows,nreq=len(steps),nseg=len(segments),pitch=a.pitch,
                 shared_tokens=shared_tokens,workspace_rows=len(plan[-1]) if plan else 0,checks=checks,
                 route='shared_mls' if plan else 'fallback_fp8_h32')
        if variant in a.variants:
            funcs={'fp8_existing':old,'fp8_guarded':lambda:dispatch(table,None),'proof_and_build':lambda:prove(table),
                   'planned':lambda:dispatch(table,plan),'full':lambda:dispatch(table,prove(table))}
            out.update(measure(funcs))
            if a.profile and variant=='common':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    old()
                    dispatch(table,prove(table))
                    torch.cuda.synchronize()
                routes=[e.name for e in prof.events() if 'mls_resident' in e.name or 'flash_fwd_fixed_splitkv' in e.name]
                print('ROUTES',routes,flush=True)
                assert any('mls_resident16' in route for route in routes)==bool(plan)
        out['peak_MiB']=round(torch.cuda.max_memory_allocated()/2**20)
        print('RESULT',json.dumps(out),flush=True)

@triton.jit
def _prove_pages(table,desc,cutoff,cols,pages,TILE:tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*TILE+tl.arange(0,TILE)
    live=col<tl.load(desc+row*4+1)
    representative=tl.load(desc+row*4+2)
    actual=tl.load(table+row*cols+col,mask=live,other=-1)
    shared=tl.load(table+col,mask=live,other=-1)
    last=tl.load(table+representative*cols+col,mask=live,other=-1)
    invalid=(actual<=0)|(actual>=pages)|(actual!=last)
    first_diff=tl.where(actual!=shared,col,cols)
    candidate=tl.where(live,tl.where(invalid,-1,first_diff),cols)
    tl.atomic_min(cutoff,tl.min(candidate,axis=0))

@triton.jit
def _make_tables(table,desc,packed,starts,cols,width,nseg,nshared,common,TILE:tl.constexpr):
    row=tl.program_id(0)
    tile=tl.program_id(1)
    col=tile*TILE+tl.arange(0,TILE)
    req=tl.maximum(row-1,0)
    descriptor=(nseg+req)*4
    endpoint=tl.load(desc+descriptor)
    before=tl.load(desc+descriptor+1)
    srcrow=tl.where(row==0,0,endpoint)
    src_col=tl.where(row==0,col,nshared+col)
    active=tl.where(row==0,col<nshared,src_col<tl.load(desc+srcrow*4+1))
    value=tl.load(table+srcrow*cols+src_col,mask=active,other=0)
    tl.store(packed+row*width+col,value,mask=col<width)
    offset=tl.where(row==0,0,common+before-req*common)
    tl.store(starts+row,offset,mask=tile==0)

@triton.jit
def _bound_remap(src,req,positions,valid,table,desc,starts,out,cols,pages,common,stride,
                 B:tl.constexpr,SHARED:tl.constexpr):
    row=tl.program_id(0)
    seg=tl.load(req+row)
    n=tl.load(valid+row)
    end=tl.load(positions+row)
    col=tl.arange(0,2048)
    x=tl.load(src+row*2048+col)
    ok=(col<n)&(x>=0)&(x<end)&(x<cols*B)
    y=tl.where(ok,x,0)
    if SHARED:
        rid=tl.load(desc+seg*4+3)
        base=tl.load(starts+rid+1)
        z=tl.where(y>=common,y-common+base,y)
    else:
        block=tl.load(table+seg*cols+y//B,mask=ok,other=0)
        ok=ok&(block>0)&(block<pages)
        z=tl.where(ok,block,0)*stride+y%B
    tl.store(out+row*2048+col,tl.where(ok,z,-1))

def measure(funcs):
    for f in funcs.values():
        for _ in range(3): f()
    torch.cuda.synchronize()
    rng=random.Random(452)
    times={k:[] for k in funcs}
    wall={k:[] for k in funcs}
    for _ in range(a.repeat):
        for k in rng.sample(list(funcs),len(funcs)):
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            t=time.perf_counter()
            funcs[k]()
            stop.record()
            stop.synchronize()
            wall[k].append((time.perf_counter()-t)*1e3)
            times[k].append(start.elapsed_time(stop))
    median=lambda m:{k:round(statistics.median(v),5) for k,v in m.items()}
    return dict(median_ms=median(times),wall_ms=median(wall),
                wall_range_ms={k:[round(min(v),4),round(max(v),4)] for k,v in wall.items()})

for case in a.cases:
    run(case)
