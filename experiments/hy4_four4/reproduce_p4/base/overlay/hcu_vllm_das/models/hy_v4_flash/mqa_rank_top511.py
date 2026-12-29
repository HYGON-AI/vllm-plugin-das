"""Standalone consumer for rank-encoded MQA output; GPU UNQUALIFIED.

Use only with the paired encoded producer. Raw logits need the original
mapping and must never be passed to this consumer. No runtime registration.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=('WIDTH','XROW'),
            do_not_specialize_on_alignment=('WIDTH','XROW'))
def _encoded_top511(X, Indices, Lengths, Out, WIDTH, XROW):
    row=tl.program_id(0).to(tl.int64)
    lane=tl.arange(0,512)
    idx=tl.load(Indices+row*512+lane)
    length=tl.load(Lengths+row)
    in_prefix=(idx>=0)&(idx<WIDTH)&(idx<length)
    value=tl.load(X+row*XROW+idx.to(tl.int64),in_prefix,other=-float('inf'))
    valid=in_prefix&(value!=-float('inf'))
    bits=value.to(tl.uint32,bitcast=True)
    # Rank packets contain no NaNs and already canonicalized original zeros.
    # Do not collapse encoded +0 (original +min-subnormal) with encoded -0.
    key=tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000)
    packed=(key.to(tl.uint64)<<32)|(~idx.to(tl.uint32)).to(tl.uint64)
    ranked=tl.sort(tl.where(valid,packed,0),descending=True)
    selected=(~(ranked&0xffffffff).to(tl.uint32)).to(tl.int32)
    keep=(lane<511)&((ranked>>32)!=0)
    ordered=tl.sort(tl.where(keep,selected,2147483647),descending=False)
    tl.store(Out+row*511+lane,tl.where(ordered==2147483647,-1,ordered),lane<511)


def select_rank_encoded(scores, upper, *, producer_encoded=False):
    if producer_encoded is not True:
        raise ValueError('Explicit paired encoded-producer contract required')
    if (not scores.is_cuda or scores.ndim!=2 or scores.dtype!=torch.float32
            or scores.stride(1)!=1 or scores.stride(0)<scores.shape[1]
            or scores.shape[0]<=0 or scores.shape[1]<512
            or scores.shape[0]*scores.stride(0)>=2**31
            or upper.shape!=scores.shape[:1] or upper.device!=scores.device
            or upper.dtype not in (torch.int32,torch.int64) or not upper.is_contiguous()):
        raise ValueError('Unsupported encoded score layout; no raw-score fallback')
    properties=torch.cuda.get_device_properties(scores.device)
    if properties.gcnArchName.split(':')[0]!='gfx938' or properties.multi_processor_count!=64:
        raise ValueError('Standalone candidate targets gfx938/64CU')
    from lightop.fuse_topk_transform import topk_transform_ragged_v2
    rows,width=scores.shape
    lengths=upper.clamp(min=0,max=width).to(torch.int32)
    offsets=torch.zeros_like(lengths)
    indices=torch.empty((rows,512),device=scores.device,dtype=torch.int32)
    output=torch.empty((rows,511),device=scores.device,dtype=torch.int32)
    topk_transform_ragged_v2(scores,lengths,out_offsets=offsets,out_indices=indices)
    _encoded_top511[(rows,)](scores,indices,lengths,output,width,scores.stride(0),num_warps=4)
    return output
