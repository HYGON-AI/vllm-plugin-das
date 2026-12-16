"""Upper bound with a verified shared physical prefix. No unverified page aliasing."""
import torch
from torch.nn import functional as F
from vllm import _custom_ops as ops
from flash_mla import flash_mla_interface as fm

def shared_functions(*,prefix,tab,ends,request,cache,work,compact,logical,q,sink,scale,expected,checks):
    b=cache.shape[1]
    assert prefix>0 and prefix%b==0 and min(ends)>prefix
    shared=prefix//b
    assert tab.shape[0]==len(ends) and all(end<=b*tab.shape[1] for end in ends)
    # Proof is done before the timed replay on this synthetic table. Production
    # requires the equivalent guarantee at batch setup; never assume a hit ratio
    # implies a common set of physical blocks.
    assert torch.equal(tab[:,:shared],tab[0,:shared].expand(len(ends),-1))
    assert int(tab.min())>=0 and int(tab.max())<len(cache)
    # Stage one copy of the prefix, then only each request's live private tail.
    # Ragged groups use offsets, not padded row counts. Retain no data beyond
    # the valid per-sequence lengths.
    tables=torch.zeros((1+len(ends),max(shared,tab.shape[1]-shared)),dtype=torch.int32,device=q.device)
    tables[0,:shared].copy_(tab[0,:shared])
    tables[1:,:tab.shape[1]-shared].copy_(tab[:,shared:])
    starts=[0]
    length=prefix
    for end in ends:
        starts.append(length)
        length+=end-prefix
    assert length<=len(work)
    starts=torch.tensor(starts,dtype=torch.int32,device=q.device)
    stage=work[:length]
    offsets=(starts[1:]-prefix)[request.long(),None]
    assert torch.all(logical<torch.tensor(ends,device=q.device)[request.long(),None]).item()
    assert int(logical.min())>=-1
    def gather():
        ops.cp_gather_and_upconvert_fp8_kv_cache(cache,stage,tables,starts,len(starts))
    def remap():
        return torch.where(logical>=prefix,logical+offsets,logical)
    def complete():
        gather()
        x=F.pad(q,(0,0,0,32))
        sk=F.pad(sink,(0,32),value=-float('inf'))
        # New private buffer, -1 is already encoded for invalid entries.
        ix=remap()
        out,_,_=fm.flash_mla_sparse_fwd(x,stage.unsqueeze(1),ix.unsqueeze(1),scale,512,attn_sink=sk)
        compact.copy_(out[:,:32])
        return compact
    # Validate physical writer bytes near each transition; the BF16 attention
    # result must match the reference with one upconversion per request.
    gather()
    for req,end in enumerate(ends):
        pos=torch.tensor([0,63,64,prefix-1,prefix,end-1],device=q.device)
        packed=cache[tab[req,pos//b].long(),pos%b].reshape(-1,656)
        ref=(packed[:,:512].contiguous().view(torch.float8_e4m3fn).float().reshape(-1,4,128)
              *packed[:,512:528].contiguous().view(torch.float32)[:,:,None]).reshape(-1,512).bfloat16()
        ref=torch.cat((ref,packed[:,528:].contiguous().view(torch.bfloat16)),1)
        physical=torch.where(pos>=prefix,pos-prefix+starts[req+1],pos)
        torch.testing.assert_close(stage[physical],ref,rtol=0,atol=0)
    idx=remap()
    assert int(idx.max())<length and torch.equal(idx==-1,logical==-1)
    candidate=complete()
    checks['shared_rows']=length
    checks['shared_vs_merged_maxdiff']=float((candidate.float()-expected.float()).abs().max())
    torch.testing.assert_close(candidate,expected,rtol=0,atol=0)
    return {'shared_gather':gather,'shared_mls':complete}
