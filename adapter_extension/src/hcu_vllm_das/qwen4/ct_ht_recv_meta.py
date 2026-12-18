"""Fuse dynamic HT scale unpack, local ID cast and align keys; no padding or IPC changes."""
import torch
import triton
import triton.language as tl

@triton.jit
def _receive_meta(DeepIDs, Scales, IDs, Keys, Scale, rows, ROWS:tl.constexpr):
    row = tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    idx = row[:,None]*8+tl.arange(0,8)[None,:]
    live = row < rows
    v = tl.load(DeepIDs + idx, mask=live[:,None], other=-1).to(tl.int32)
    key = tl.where(v>=0, v, 128 + tl.arange(0,8)[None,:])
    s = tl.load(Scales + row*16, mask=live, other=0.)
    tl.store(IDs+idx,v,mask=live[:,None])
    tl.store(Keys+idx,key,mask=live[:,None])
    tl.store(Scale+row,s,mask=live)


def prepare(ids, sc):
    n=ids.shape[0]
    if not (6104<=n<=16384 and ids.shape==(n,8) and ids.dtype==torch.int64
            and ids.is_contiguous() and sc.shape==(n,1) and sc.stride()==(16,1)
            and ids.device==sc.device and ids.is_cuda and sc.dtype==torch.float32):
        raise ValueError('requires real recv rows and stride-16 wire scales')
    tmp=torch.empty((2,n,8),device=ids.device,dtype=torch.int32)
    loc,keys=tmp.unbind(0)
    scale=torch.empty((n,1),device=ids.device,dtype=torch.float32)
    _receive_meta[(triton.cdiv(n,64),)](ids, sc, loc, keys, scale, n,
                                         ROWS=64,num_warps=2,num_stages=1)
    return loc,keys,scale
