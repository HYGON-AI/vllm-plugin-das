"""Single gfx938 card. Native FP8 H32 vs native-sink D576 BF16 H64 with one KV conversion per layer."""
import argparse, json, os, random, statistics
os.environ['FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL']='1'
os.environ.pop('FLASH_MLA_DISABLE_DSA_MLS_PREFILL',None)
os.environ.pop('FLASH_MLA_FORCE_DSA_MLS_PREFILL',None)
import torch
from torch.nn import functional as F
from vllm import _custom_ops as ops
from flash_mla import flash_mla_interface as fm

p=argparse.ArgumentParser()
p.add_argument('--device',type=int,default=0)
p.add_argument('--cases',nargs='+',default=['2072,105985,1','2491,309249,1'])
p.add_argument('--repeat',type=int,default=7)
p.add_argument('--profile',action='store_true')
p.add_argument('--pitch',type=int,choices=[1,2],default=1)
p.add_argument('--block',type=int,choices=[64,256],default=64)
p.add_argument('--with-stock',action='store_true')
a=p.parse_args()
torch.cuda.set_device(a.device)
device=torch.device('cuda',a.device)
assert torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]=='gfx938'
torch.manual_seed(3307)
print('settings',fm.__file__,vars(a),flush=True)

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
    return {k:round(statistics.median(x.elapsed_time(y) for x,y in v),5) for k,v in pairs.items()}

@torch.inference_mode()
def run(rows,seqlen,nreq):
    assert 1<=nreq<=8 and 1<=rows<=4096 and 8192<=seqlen<=327680
    assert nreq*seqlen<=1638400
    assert torch.cuda.mem_get_info()[0]>7*1024**3
    block=a.block
    cols=(seqlen+block-1)//block
    pages=nreq*cols
    page64=block//64
    slots=pages*block
    cache=torch.empty((pages,block,656),device=device,dtype=torch.uint8)
    # The native writer operates on 64-slot physical pages.
    with torch.cuda.device(device):
        for start in range(0,slots,65536):
            end=min(slots,start+65536)
            kc=torch.randn((end-start,512),device=device,dtype=torch.bfloat16)*.25
            rope=torch.randn((end-start,64),device=device,dtype=torch.bfloat16)*.125
            ids=torch.arange(start,end,dtype=torch.int64,device=device)
            ops.concat_and_cache_mla(kc,rope,cache.view(-1,64,656),ids,'fp8_ds_mla',torch.ones((),device=device),False)
    if a.pitch==2:
        cache2=torch.empty((2*pages,block,656),device=device,dtype=torch.uint8)[1::2]
        cache2.copy_(cache)
        cache=cache2
    packed=cache.as_strided((pages*page64*a.pitch-(a.pitch-1)*page64,64,1,656),(64*656,656,656,1))
    table=torch.randperm(pages,device=device,dtype=torch.int32).view(nreq,cols)
    starts=torch.arange(nreq,device=device,dtype=torch.int32)*seqlen
    bf16=torch.empty((seqlen*nreq,576),device=device,dtype=torch.bfloat16)
    def gather():
        ops.cp_gather_and_upconvert_fp8_kv_cache(cache,bf16,table,starts,nreq)
    gather()
    # Verify split 512 FP8 + 4 FP32 scales + 64 BF16 rope against the genuine writer.
    sample=torch.tensor([0,63,64,seqlen//2,seqlen-1],device=device)
    row=cache[table[:,sample//block].long(),sample%block].reshape(-1,656)
    reference=(row[:,:512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1,4,128)
                *row[:,512:528].contiguous().view(torch.float32)[:,:,None]).reshape(-1,512).bfloat16()
    expected=torch.cat((reference,row[:,528:].contiguous().view(torch.bfloat16)),1)
    torch.testing.assert_close(bf16[(starts[:,None]+sample).reshape(-1)],expected,rtol=0,atol=0)
    q=torch.randn(rows,32,576,device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,32,device=device,dtype=torch.float32)
    scale=256**-.5
    rid=(torch.arange(rows,device=device)*nreq//rows).long()
    group_width=(seqlen//4-2)//511
    group=torch.arange(511,device=device)[None,:]*group_width+torch.randint(group_width,(rows,511),device=device)
    logical=(group[:,:,None]*4+torch.arange(4,device=device)).reshape(rows,2044)
    logical=torch.cat((logical,(seqlen-4+torch.arange(4,device=device)).expand(rows,4)),1)
    lengths=2048-(torch.arange(rows,device=device,dtype=torch.int32)%4)
    invalid=torch.arange(2048,device=device)[None,:]>=lengths[:,None]
    bf_indices=(logical+starts[rid,None]).int()
    phys=(table[rid[:,None],logical//block]*(block*a.pitch)+logical%block).masked_fill(invalid,-1).int().unsqueeze(0)
    kv=bf16.unsqueeze(1)
    q64=F.pad(q,(0,0,0,32))
    sink64=F.pad(sink,(0,32),value=-float('inf'))
    ix=bf_indices.masked_fill(invalid,-1).unsqueeze(1)
    guard=fm._should_use_resident_mls_prefill
    assert guard(q64,kv,ix,512,sink64,None)
    assert not guard(q,kv,ix,512,sink,None)
    assert not guard(q64,kv,ix,512,sink64,lengths)
    def fp8():
        scheduler,_=fm.get_mla_metadata()
        out,lse=fm.flash_mla_with_kvcache(q=q.unsqueeze(0),k_cache=packed,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=scheduler,softmax_scale=scale,is_fp8_kvcache=True,
            indices=phys.clone(),attn_sink=sink)
        return out[0],lse[0].T
    def mls():
        out,_,lse=fm.flash_mla_sparse_fwd(q64,kv,ix.clone(),scale,512,attn_sink=sink64)
        return out[:,:32],lse[:,:32]
    def complete(stock=False):
        gather()
        x=F.pad(q,(0,0,0,32))
        s=F.pad(sink,(0,32),value=-float('inf'))
        if stock:
            ind=bf_indices.clone()
        else:
            ind=bf_indices.masked_fill(torch.arange(2048,dtype=torch.int32,device=device)[None,:]>=lengths[:,None],-1)
        out,_,lse=fm.flash_mla_sparse_fwd(x,kv,ind.unsqueeze(1),scale,512,attn_sink=s,
                                          topk_length=lengths if stock else None)
        return out[:,:32],lse[:,:32]
    funcs={'fp8_h32':fp8,'gather':gather,'bf16_mls_h64':mls,'bf16_mls_plus_gather_pad_mask':complete}
    if a.with_stock:funcs['bf16_with_lengths_plus_gather_pad']=lambda:complete(True)
    base=fp8()
    cand=complete()
    def compare(aa,bb):
        out={}
        for key,x,y in zip(['out','lse'],aa,bb):
            assert x.shape==y.shape and torch.isfinite(x).all().item() and torch.isfinite(y).all().item()
            diff=(x.float()-y.float()).abs()
            out[key]={'exact':torch.equal(x,y),'maxdiff':float(diff.max()),'mae':float(diff.mean()),
                      'rel_l2':float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(x.float())),
                      'close_1e-2':torch.allclose(x,y,rtol=.01,atol=.01)}
        return out
    checks=compare(base,cand)
    # We compare vendor LSE, which excludes sink. Inactive-row LSE would require extra handling.
    assert torch.equal(cand[0],mls()[0])
    timings=measure(funcs)
    print('RESULT',json.dumps(dict(rows=rows,seqlen=seqlen,nreq=nreq,pitch=a.pitch,scale=scale,
          checks=checks,median_ms=timings,ratio=timings['fp8_h32']/timings['bf16_mls_plus_gather_pad_mask'])),flush=True)
    if a.profile:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            fp8()
            complete()
            torch.cuda.synchronize()
        routes=[e.name for e in prof.events() if 'mls_resident' in e.name or 'flash_fwd_fixed_splitkv' in e.name]
        print('ROUTES',routes,flush=True)
        assert any('mls_resident16_kernel' in s for s in routes)
for case in a.cases:
    run(*map(int,case.split(',')))
