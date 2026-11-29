"""Pack strided Q, K and V slices into one contiguous Decode buffer."""
import torch
import triton
import triton.language as tl


@triton.jit
def gdn_pack_qkv(X,Y,ROWS,STRIDE,BLOCK:tl.constexpr):
    x=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    q_size=ROWS*2048
    v_idx=x-2*q_size
    kv_idx=x-q_size
    q_src=(x//2048)*STRIDE+x%2048
    k_src=(kv_idx//2048)*STRIDE+2048+kv_idx%2048
    v_src=(v_idx//6144)*STRIDE+4096+v_idx%6144
    source=tl.where(x<q_size,q_src,tl.where(x<2*q_size,k_src,v_src))
    mask=x<ROWS*10240
    tl.store(Y+x,tl.load(X+source,mask,other=0),mask)


def pack(x,block):
    rows=x.shape[0]
    output=torch.empty((rows*10240,),dtype=x.dtype,device=x.device)
    gdn_pack_qkv[(triton.cdiv(output.numel(),block),)](
        x,output,rows,x.stride(0),block,num_warps=4,
    )
    return output
