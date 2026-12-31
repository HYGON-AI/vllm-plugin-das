"""Fuse IndexPool page lookup and both payload writes. Byte copies only, no change to FP8 conversion."""
import torch,triton
import triton.language as tl
@triton.jit
def _write116(Cache,Table,Owners,Groups,Active,Quant,Scale,
        TB,TS,WIDTH,Pages,CS,QS,SS,BS:tl.constexpr):
    gid=tl.program_id(0)
    lane=tl.arange(0,128)
    group=tl.load(Groups+gid).to(tl.int64)
    on=tl.load(Active+gid)
    r=tl.load(Owners+gid).to(tl.int64)
    valid=on & (r>=0) & (r<TB)
    col=tl.maximum(0,tl.minimum(group//BS,WIDTH-1))
    block=tl.load(Table+r*TS+col,valid,0).to(tl.int64)
    ok=valid & (block>=0) & (block<Pages)
    base=block*CS
    slot=group%BS
    x=tl.load(Quant+gid*QS+lane)
    tl.store(Cache+base+slot*128+lane,x,ok)
    b=tl.arange(0,4)
    s=tl.load(Scale+gid*SS+b)
    tl.store(Cache+base+BS*128+slot*4+b,s,ok)
def accepts(cache,table,owners,groups,active,quant,scales):
    n=groups.numel()
    return (cache.is_cuda and cache.dtype==torch.uint8 and cache.ndim==3 and cache.shape[1:]==(64,132)
        and cache.stride(0)>=8448 and cache.stride(1)==132 and cache.stride(2)==1
        and table.ndim==2 and table.stride(1)==1 and table.shape[0]>0 and table.shape[1]>0
        and table.dtype in (torch.int32,torch.int64) and table.stride(0)>=table.shape[1]
        and groups.dtype==torch.int64 and owners.dtype in (torch.int32,torch.int64) and active.dtype==torch.bool
        and owners.shape==groups.shape==active.shape==(n,) and all(t.is_contiguous() for t in (owners,groups,active))
        and quant.dtype==torch.float8_e4m3fn and quant.shape==(n,128) and quant.stride(1)==1
        and scales.dtype in (torch.float32,torch.int32) and scales.is_contiguous() and scales.numel()==n
        and all(t.device==cache.device for t in (table,owners,groups,active,quant,scales)))
def write(cache,table,owners,groups,active,quant,scales):
    n=groups.numel()
    if n:
        _write116[(n,)](cache,table,owners,groups,active,quant.view(torch.uint8),
            scales.view(torch.uint8),table.size(0),table.stride(0),table.size(1),
            cache.size(0),cache.stride(0),quant.stride(0),4,64,
            num_warps=1,enable_fp_fusion=False)

