import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata as Meta
from hcu_vllm_das.mamba_prefill_checkpoint import export_conv

torch.manual_seed(2843)
def integer(row):
    return torch.tensor([row],dtype=torch.int32,device='cuda')

passed=0
for n in (2048,8192,15232,16384):
    data=torch.randn(n+24,12288,dtype=torch.bfloat16,device='cuda')[:,:8192]
    loc=integer(0).new_tensor([0,n])
    for shuffled in (False,True):
        for kind in (torch.int32,torch.int64):
            ids=torch.arange(16,16+n,dtype=kind,device='cuda')
            if shuffled:
                ids=ids[torch.randperm(n,device='cuda')]
            flat=data.index_select(0,ids)
            for sd in (False,True):
                start=torch.randn(6,6,8192,device='cuda',dtype=torch.bfloat16).transpose(1,2)
                if not sd:
                    start=start.contiguous()
                for offset in [0,3,n//2,n]:
                    cp=Meta(integer(offset),integer(2),offsets=[offset],query_lens=[n])
                    a,b,c=start.clone(),start.clone(),start.clone()
                    export_conv(cp,flat,a,loc,3)
                    export_conv(cp,data,b,loc,3,token_indices=ids)
                    if offset:
                        c[2,:,:3].copy_(flat[offset-3:offset].T)
                    assert torch.equal(a,b) and torch.equal(b,c),(n,shuffled,kind,sd,offset)
                    passed+=1
    print('PASS',n,passed)
print('DONE',passed)
