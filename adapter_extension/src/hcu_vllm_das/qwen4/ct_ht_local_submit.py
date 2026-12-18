"""Eager dynamic-HT local MoE. Same AITER sorting and Marlin kernels.

Only retain compiled executables. Every argument, grid, allocation and stream
comes from this call. There is no pointer or result cache across layers.
"""
import torch, aiter
from .ct_ht_recv_meta import _receive_meta
from .ct_ht_trim_one import _trim_runtime
from .ct_ht_group_silu import _group_silu
from .ct_ht_sum import _ht_sum

_code={}

def run(x,w,di,sc,p1,p2,packed,out,plan):
    n=di.shape[0]; bm,mode,key,dbm,dm,dk=plan
    dev=x.device
    if not (6104<=n<=16384 and bm==dbm and bm in (32,64) and di.shape==(n,8)
            and x.shape==out.shape==(n,2048) and w.shape==di.shape
            and di.dtype==torch.int64 and x.dtype==torch.int8 and w.dtype==torch.float32
            and sc.shape==(n,1) and sc.stride()==(16,1) and sc.dtype==torch.float32
            and out.dtype==torch.bfloat16 and di.is_cuda
            and w.device==di.device==sc.device==dev==out.device==p1.device==p2.device
            and x.is_contiguous() and di.is_contiguous() and w.is_contiguous()
            and out.is_contiguous() and packed.layout=='marlin' and p1.size(0)==p2.size(0)==128
            and not ((di.data_ptr()|sc.data_ptr()|out.data_ptr())&15)
            and torch.cuda.current_device()==dev.index and not torch.cuda.is_current_stream_capturing()):
        return False
    # Match native sizes exactly, including unused tail capacity. Allocation is
    # on the caller stream; AITER owns the sentinel initialization and scatter.
    t=8*n; size=t+256*(bm-1); cap=(size+bm-1)//bm
    if cap>8192:return False
    order=torch.empty(size,device=dev,dtype=torch.int32)
    experts=torch.empty(cap,device=dev,dtype=torch.int32)
    count=torch.empty(1,device=dev,dtype=torch.int32)
    loc,keys=torch.empty((2,n,8),device=dev,dtype=torch.int32).unbind(0)
    scale=torch.empty((n,1),device=dev,dtype=torch.float32)
    scratch=torch.empty((n,8,2048),device=dev,dtype=torch.bfloat16)
    up=scratch.view(-1)[:t*1024].view(n,8,1024)
    up2=up.view(-1,1024);weight1=p1.view(torch.int8)
    # Tensor arguments of these four JIT functions are always contiguous or
    # wire ABI stride-16, base aligned to 16 bytes. The two dynamic integers
    # (n and n*8) have alignment specializations; neither can be 1 here.
    sig=(dev.index,n%16); code=_code.get(sig)
    rg=((n+63)//64,1,1);gg=((size+31)//32,1,1);sg=(2*n,1,1)
    if code is None:
        rec=_receive_meta[rg](di,sc,loc,keys,scale,n,64,num_warps=2,num_stages=1)
    else:
        rec,trim,glu,add=code
        rec[rg](di,sc,loc,keys,scale,n,64)
    aiter.moe_c_sgl_moe_align_block_size(keys,256,bm,order,experts,count)
    if code is None:
        trim=_trim_runtime[(1,1,1)](experts,count,cap,bm,num_warps=4)
    else:
        trim[(1,1,1)](experts,count,cap,bm)
    aiter.moe_c_moe_gemm_marlin_w4a8(x,weight1,up,scale,packed.w1_scale,None,order,experts,count,8,mode,8,key)
    q=torch.empty((t,512),device=dev,dtype=torch.int8)
    s=torch.empty((t,1),device=dev,dtype=torch.float32)
    if code is None:
        glu=_group_silu[gg](up2,loc,q,s,order,count,t,32,True,num_warps=8,num_stages=1)
    else:
        glu[gg](up2,loc,q,s,order,count,t,32,True)
    aiter.moe_c_moe_gemm_marlin_w4a8(q,p2.view(torch.int8),scratch,s,packed.w2_scale,w,order,experts,count,1,dm,8,dk)
    if code is None:
        add=_ht_sum[sg](scratch,loc,out,1024,0,num_warps=2,num_stages=1)
        _code[sig]=(rec,trim,glu,add)
    else:
        add[sg](scratch,loc,out,1024,0)
    return True
