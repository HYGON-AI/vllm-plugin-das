"""Check native sink-aware prefill, lengths and masked sentinel semantics."""
import json
import torch
from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

torch.cuda.set_device(0)
torch.manual_seed(348)
results=[]
for rows in [7, 64, 1024]:
    for topk in [512, 2048]:
        kv=torch.randn(7000,1,576,device='cuda',dtype=torch.bfloat16)*.2
        q=torch.randn(rows,64,576,device='cuda',dtype=torch.bfloat16)*.2
        sink=torch.randn(64,device='cuda',dtype=torch.float32)
        sink[0]=float('inf');sink[1]=-float('inf')
        counts=(torch.arange(rows,device='cuda')*137%(topk+1)).int()
        counts[0]=0;counts[-1]=topk
        ids=(torch.arange(rows*topk,device='cuda').reshape(rows,1,topk)*17%7000).int()
        ids.masked_fill_(torch.arange(topk,device='cuda')[None,None,:]>=counts[:,None,None],-1)
        samples=sorted(set([0,1,rows-1,*range(min(rows,8))]))
        # Reference includes the sink as an extra softmax denominator term;
        # the sink value contributes zero to the attention value sum.
        iq=ids[samples,0].long()
        values=kv[iq.clamp_min(0),0].float()
        scores=torch.einsum('rhd,rkd->rhk',q[samples].float(),values)*(.0625)
        scores.masked_fill_(iq[:,None,:]<0,-float('inf'))
        scores=torch.cat([scores,sink[None,:,None].expand(len(samples),-1,-1)],-1)
        weights=torch.softmax(scores,dim=-1)[...,:topk]
        ref=torch.einsum('rhk,rkd->rhd',weights,values[...,:512])
        ref[:,0]=0
        ref[counts[samples]==0]=0
        for lengths in [True,False]:
            actual,*_=flash_mla_sparse_fwd(q,kv,ids.clone(),.0625,512,
                attn_sink=sink,topk_length=counts if lengths else None)
            torch.cuda.synchronize()
            got=actual[samples].float()
            assert torch.isfinite(actual).all(),(rows,topk,lengths,'nonfinite')
            err=(got-ref).abs().max().item()
            rel=((got-ref).norm()/ref.norm().clamp_min(1e-8)).item()
            assert err<.02 and rel<.03,(rows,topk,lengths,err,rel)
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                flash_mla_sparse_fwd(q,kv,ids.clone(),.0625,512,
                    attn_sink=sink,topk_length=counts if lengths else None)
            b.record();b.synchronize()
            row=dict(rows=rows,topk=topk,lengths=lengths,max_abs=err,relative_l2=rel,
                     mean_ms=a.elapsed_time(b)/10)
            results.append(row);print(json.dumps(row),flush=True)
print(json.dumps({'result':'passed','cases':len(results)}),flush=True)
