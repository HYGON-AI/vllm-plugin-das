# SPDX-License-Identifier: Apache-2.0
"""Direct consumer of rank-encoded packets and 512 unsorted candidate IDs."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=('WIDTH','XROW'),
            do_not_specialize_on_alignment=('WIDTH','XROW'))
def _encoded_top511_single(X, Indices, Lengths, Out, WIDTH, XROW, MODE:tl.constexpr):
    row=tl.program_id(0).to(tl.int64)
    lane=tl.arange(0,512)
    idx=tl.load(Indices+row*512+lane)
    length=tl.load(Lengths+row)
    in_prefix=(idx>=0)&(idx<WIDTH)&(idx<length)
    value=tl.load(X+row*XROW+idx.to(tl.int64),in_prefix,other=-float('inf'))
    valid=in_prefix&(value!=-float('inf'))
    bits=value.to(tl.uint32,bitcast=True)
    # Match the original sign-bit encoding, including distinct packet +/-0.
    key=tl.where((bits&0x80000000)!=0,~bits,bits^0x80000000)
    if MODE == 0:
        # Drop exactly one minimum composite key, even for duplicated IDs.
        # Invalid slots sort behind all valid packets. Their key is zero.
        packed=(key.to(tl.uint64)<<32)|(~idx.to(tl.uint32)).to(tl.uint64)
        metric=tl.where(valid,packed,0)
        poorest=tl.min(metric,axis=0)
        drop=tl.min(tl.where(metric==poorest,lane,512),axis=0)
        keep=valid&(lane!=drop)
    else:
        # 32-bit alternative restricted to width <= 2**22 by the caller.
        # Largest ID loses a score tie. Lane resolves identical IDs once.
        metric=tl.where(valid,key,0).to(tl.uint32)
        poorest=tl.min(metric,axis=0)
        tag=tl.where(valid,idx,0)*512+lane
        drop_tag=tl.max(tl.where(metric==poorest,tag,-1),axis=0)
        keep=valid&(tag!=drop_tag)
    ordered=tl.sort(tl.where(keep,idx,2147483647),descending=False)
    tl.store(Out+row*511+lane,tl.where(ordered==2147483647,-1,ordered),lane<511)
