# SPDX-License-Identifier: Apache-2.0
"""Independent dense input quantization and BF16 BA projection in one launch."""
import torch
import triton
import triton.language as tl


@triton.jit
def quant_ba(X,W,Q,S,BA,M:tl.constexpr,N:tl.constexpr,SX:tl.constexpr,BN:tl.constexpr):
    group=tl.program_id(0);k=tl.arange(0,2048)
    if group<M:
        x=tl.load(X+group*SX+k).to(tl.float32)
        amax=tl.max(tl.abs(x),0)
        inv=tl.where(amax==0.,0.,tl.div_rn(127.,amax))
        nearest=tl.inline_asm_elementwise('v_rndne_f32 $0, $1',constraints='=v,v',args=[x*inv],dtype=tl.float32,is_pure=True,pack=1)
        q=tl.minimum(tl.maximum(nearest,-128.),127.).to(tl.int8)
        tl.store(Q+group*2048+k,q);tl.store(S+group,tl.div_rn(amax,127.))
    else:
        n=(group-M)*BN+tl.arange(0,BN)
        w=tl.load(W+n[:,None]*2048+k[None,:],n[:,None]<N,0).to(tl.float32)
        for token in tl.static_range(M):
            x=tl.load(X+token*SX+k).to(tl.float32)
            value=tl.sum(w*x[None,:],1)
            tl.store(BA+token*N+n,value,n<N)


def project(x,w,*,bn=1,warps=4,resources=None):
    m=x.shape[0];n=w.shape[0]
    assert x.shape==(m,2048) and 1<=m<=4 and w.shape==(n,2048)
    assert x.dtype==w.dtype==torch.bfloat16 and x.stride(1)==1 and w.is_contiguous()
    q=torch.empty((m,2048),device=x.device,dtype=torch.int8)
    scale=torch.empty((m,1),device=x.device,dtype=torch.float32)
    ba=x.new_empty((m,n))
    kernel=quant_ba[(m+triton.cdiv(n,bn),)](x,w,q,scale,ba,m,n,x.stride(0),bn,num_warps=warps,enable_fp_fusion=False)
    if resources is not None:resources.update(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared)
    return q,scale,ba
