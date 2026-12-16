"""Isolated FP8 sparse MLA shape probe. One fresh process per wheel setting.
Use scan_fp8.sh to avoid reusing cached C++ env decisions. No running vLLM service required.
"""
from probe_fp8 import *
from pathlib import Path
import os, hashlib

run_dir=Path(os.environ['FP8_GOLDEN_DIR'])
setting=os.environ['FP8_SETTING']
cases=os.environ.get('FP8_CASES','dsa,swa').split(',')
assert all(v in ('dsa','swa') for v in cases)
print(json.dumps({'env':{k:v for k,v in os.environ.items() if k.startswith('FLASH_MLA_FP8_')}}),flush=True)

def digest(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()

@torch.inference_mode()
def test(rows,case):
    torch.manual_seed(777+rows+(17 if case=='swa' else 0))
    heads,topk=(32,2048) if case=='dsa' else (64,512)
    pages=512 if rows < 128 else (1664 if rows <2300 else 4864)
    cache=cache_pages(pages)
    q=torch.randn(1,rows,heads,576,device=device,dtype=torch.bfloat16)*.125
    sink=torch.linspace(-1,1,heads,device=device,dtype=torch.float32)
    if case=='dsa':
        ids=make_indices(rows,pages)
    else:
        # 512 most recent causal tokens after a remap with noncontiguous physical pages.
        n=pages*64
        last=(n-1-torch.arange(rows,device=device))
        if rows<=65:
            edge=[-1,0,1,510,511,512,513,1023,2047][:rows]
            last[:len(edge)] = torch.tensor(edge,device=device)
        idx=last[:,None]-511+torch.arange(512,device=device)
        idx=idx.clamp_min(0) if rows>65 else (last-511).clamp_min(0)[:,None]+torch.arange(512,device=device)
        physical=torch.randperm(pages,device=device)[idx//64]*64+idx%64
        ids=physical.masked_fill(idx>last[:,None],-1).int().unsqueeze(0)
    # Validate that independently seeded processes receive bit-identical inputs.
    sig=[digest(x) for x in (q,sink,ids,cache)]
    def call():
        x=q if heads==64 else F.pad(q,(0,0,0,64-heads))
        sk=sink if heads==64 else F.pad(sink,(0,64-heads),value=-float('inf'))
        scheduler,_=vendor.get_mla_metadata()
        out,lse=vendor.flash_mla_with_kvcache(q=x,k_cache=cache,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=scheduler,softmax_scale=576**-.5,is_fp8_kvcache=True,
            indices=ids.clone(memory_format=torch.contiguous_format),attn_sink=sk)
        return out[:,:,:heads],lse[:,:heads]
    new=call()
    torch.cuda.synchronize()
    assert all(not torch.isnan(x).any().item() for x in new)
    assert torch.isfinite(new[0]).all().item()
    timings=measure({'call':call})
    filename=run_dir / f'{case}_{rows}_{a.page_step}.pt'
    checks={}
    if setting=='gold':
        torch.save((sig,tuple(t.contiguous().cpu() for t in new),timings['call']),filename)
        base=timings['call']
        verdict=True
    else:
        old_sig,ref,base=torch.load(filename,map_location='cpu',weights_only=True)
        assert old_sig==sig, 'fixture mismatch between fresh processes'
        verdict=True
        for name,old,n in zip(('out','lse'),ref,new):
            old=old.to(device)
            assert old.dtype==n.dtype and old.shape==n.shape
            same_inf=torch.equal(torch.isposinf(old),torch.isposinf(n)) and torch.equal(torch.isneginf(old),torch.isneginf(n))
            assert same_inf, 'invalid rows or LSE masks differ'
            err=(old.float()-n.float()).abs().masked_fill(~torch.isfinite(old),0)
            match=bool(torch.allclose(old,n,rtol=.01,atol=.001))
            checks[name]={'max_abs':float(err.max()),'mae':float(err.mean()),'exact':bool(torch.equal(old,n)),'within_tol':match}
            verdict &= match
    print('RESULT '+json.dumps(dict(setting=setting,case=case,T=rows,K=topk,heads=heads,median_ms=timings['call'],
                    base_ms=base,speedup=round(base/timings['call'],4),checks=checks,pass_tol=verdict)),flush=True)

for rows in a.sizes:
    for case in cases:
        test(rows,case)
