"""Isolated width-4 prefill convolution; official arithmetic and state contract."""
import importlib,os
from collections import Counter
import torch
from vllm.triton_utils import triton,tl

_native=importlib.import_module('vllm.model_executor.layers.mamba.ops.causal_conv1d').causal_conv1d_fn
COUNTS=Counter()
RESOURCES={}

@triton.jit
def conv_vec_kernel(X,W,B,S,Q,C,H,BP,BO,O,
                    XS:tl.constexpr,OS:tl.constexpr,WS:tl.constexpr,
                    SS:tl.constexpr,SD:tl.constexpr,ST:tl.constexpr,CS:tl.constexpr,
                    BIAS:tl.constexpr,ACT:tl.constexpr,NULL:tl.constexpr,
                    REUSE:tl.constexpr,BN:tl.constexpr):
    seq=tl.load(BP+tl.program_id(0)).to(tl.int64)
    if seq == -1:return
    off=tl.load(BO+tl.program_id(0))*8
    beg=tl.load(Q+seq);end=tl.load(Q+seq+1);length=end-beg
    slot=tl.load(C+seq*CS).to(tl.int64)
    if slot == NULL:return
    c=tl.program_id(1)*BN+tl.arange(0,BN)
    sp=S+slot*SS+c*SD
    init=tl.load(H+seq)
    a0=tl.full((BN,),0,tl.bfloat16);a1=a0;a2=a0
    if off == 0:
        a0=tl.load(sp,mask=init,other=0)
        a1=tl.load(sp+ST,mask=init,other=0)
        a2=tl.load(sp+2*ST,mask=init,other=0)
    t=off+tl.arange(0,8)
    if REUSE:
        halo_rows=off+tl.arange(0,16)-3
        window=tl.load(X+(beg+halo_rows[:,None])*XS+c[None,:],mask=(halo_rows[:,None]>=0)&(halo_rows[:,None]<length)&(tl.arange(0,16)[:,None]<11),other=0)
        ii=tl.broadcast_to(tl.arange(0,8)[:,None],(8,BN))
        x0=tl.gather(window,ii,axis=0)
        x1=tl.gather(window,ii+1,axis=0)
        x2=tl.gather(window,ii+2,axis=0)
        x3=tl.gather(window,ii+3,axis=0)
    else:
        x0=tl.load(X+(beg+t[:,None]-3)*XS+c[None,:],mask=(t[:,None]>=3)&(t[:,None]-3<length),other=0)
        x1=tl.load(X+(beg+t[:,None]-2)*XS+c[None,:],mask=(t[:,None]>=2)&(t[:,None]-2<length),other=0)
        x2=tl.load(X+(beg+t[:,None]-1)*XS+c[None,:],mask=(t[:,None]>=1)&(t[:,None]-1<length),other=0)
        x3=tl.load(X+(beg+t[:,None])*XS+c[None,:],mask=t[:,None]<length,other=0)
    x0=tl.where(t[:,None]<3,tl.where(t[:,None]==0,a0[None,:],tl.where(t[:,None]==1,a1[None,:],a2[None,:])),x0)
    x1=tl.where(t[:,None]<2,tl.where(t[:,None]==0,a1[None,:],a2[None,:]),x1)
    x2=tl.where(t[:,None]<1,a2[None,:],x2)
    w0=tl.load(W+c*WS);w1=tl.load(W+c*WS+1);w2=tl.load(W+c*WS+2);w3=tl.load(W+c*WS+3)
    acc=tl.full((8,BN),0,tl.float32)
    if BIAS:acc+=tl.load(B+c)[None,:].to(tl.float32)
    # Deliberately match native BF16 multiplication followed by FP32 addition.
    acc+=x0*w0[None,:];acc+=x1*w1[None,:];acc+=x2*w2[None,:];acc+=x3*w3[None,:]
    if ACT:acc=acc/(1+tl.exp(-acc))
    tl.store(O+(beg+t[:,None])*OS+c[None,:],acc,mask=t[:,None]<length)
    if off == 0:
        rr=length-3+tl.arange(0,4)
        tail=tl.load(X+(beg+rr[:,None])*XS+c[None,:],mask=(rr[:,None]>=0)&(rr[:,None]<length)&(tl.arange(0,4)[:,None]<3),other=0)
        old=tl.load(S+slot*SS+c[None,:]*SD+(length+tl.arange(0,4)[:,None])*ST,mask=(rr[:,None]<0)&init,other=0)
        tail=tl.where(rr[:,None]<0,old,tail)
        tl.debug_barrier()
        tl.store(S+slot*SS+c[None,:]*SD+tl.arange(0,4)[:,None]*ST,tail,mask=tl.arange(0,4)[:,None]<3)

def supported(x,w,b,s,q,c,h,activation,metadata):
    return (all(isinstance(z,torch.Tensor) for z in (x,w,s))
            and x.ndim==2 and x.shape[0]==8192 and 512<x.shape[1]<=16384
            and x.dtype==w.dtype==s.dtype==torch.bfloat16 and x.is_cuda
            and x.stride(0)==1 and x.stride(1) in (8192,12288)
            and w.shape==(8192,4) and w.stride(1)==1
            and s.ndim==3 and s.shape[1]==8192 and s.shape[2]>=3
            and (s.stride(1)==1 or s.stride(2)==1)
            and q is not None and c is not None and h is not None
            and q.dtype==c.dtype==torch.int32 and h.dtype==torch.bool
            and q.ndim==c.ndim==h.ndim==1 and q.numel()==c.numel()+1 and c.numel()==h.numel()
            and activation in ('silu','swish',None,True)
            and (b is None or b.shape==(8192,) and b.dtype==torch.bfloat16
                 and b.device==x.device and b.is_contiguous())
            and metadata is not None and isinstance(getattr(metadata,'nums_dict',None),dict)
            and 8 in metadata.nums_dict
            and metadata.nums_dict[8]['batch_ptr'] is not None
            and q.is_contiguous() and h.is_contiguous() and c.numel()>0
            and all(z.device==x.device for z in (w,s,q,c,h))
            and all(z.dtype==torch.int32 and z.is_contiguous() and z.device==x.device
                    and z.numel()>=metadata.nums_dict[8]['tot'] for z in
                    (metadata.nums_dict[8]['batch_ptr'],metadata.nums_dict[8]['token_chunk_offset_ptr'])))

def vector_call(x,weight,bias,conv_states,query_start_loc,cache_indices=None,has_initial_state=None,
                activation='silu',pad_slot_id=-1,null_block_id=0,metadata=None,validate_data=False,*,reuse=False):
    assert pad_slot_id==-1
    out=torch.empty_like(x)
    md=metadata.nums_dict[8]
    kernel=conv_vec_kernel[(md['tot'],32)](x,weight,bias,conv_states,query_start_loc,cache_indices,has_initial_state,
        md['batch_ptr'],md['token_chunk_offset_ptr'],out,
        x.stride(1),out.stride(1),weight.stride(0),*conv_states.stride(),cache_indices.stride(0),
        bias is not None,activation in ('silu','swish',True),null_block_id,reuse,256,num_warps=4,num_stages=1)
    key=str((x.shape[1],x.stride(1),conv_states.stride(),reuse))
    if key not in RESOURCES:
        RESOURCES[key]=dict(registers=kernel.n_regs,spills=kernel.n_spills,shared=kernel.metadata.shared,
                            grid=[md['tot'],32],hash=kernel.hash)
    return out

def prefill_conv(x,weight,bias,conv_states,query_start_loc,cache_indices=None,has_initial_state=None,
                 activation='silu',pad_slot_id=-1,null_block_id=0,metadata=None,validate_data=False):
    if (pad_slot_id==-1 and null_block_id==0 and supported(x,weight,bias,conv_states,query_start_loc,
                                                        cache_indices,has_initial_state,activation,metadata)):
        COUNTS['candidate']+=1
        return vector_call(x,weight,bias,conv_states,query_start_loc,cache_indices,has_initial_state,
                           activation,pad_slot_id,null_block_id,metadata,validate_data,reuse=POLICY_REUSE)
    COUNTS['fallback']+=1
    return _native(x,weight,bias,conv_states,query_start_loc,cache_indices,has_initial_state,
                   activation,pad_slot_id,null_block_id,metadata,validate_data)

POLICY_REUSE=False
def enable():
    if os.getenv('HCU_QWEN4_GDN_CONV_CORE','0')!='1':return False
    if not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]!='gfx938':return False
    module=importlib.import_module('vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn')
    if module.causal_conv1d_fn is prefill_conv:return True
    if module.causal_conv1d_fn is not _native:
        raise RuntimeError('GDN convolution core refuses to overwrite an existing convolution hook')
    module.causal_conv1d_fn=prefill_conv
    return True

def audit():
    return dict(calls=dict(COUNTS),resources=RESOURCES,policy='halo_reuse' if POLICY_REUSE else 'shifted_vec8',
                scope='width4 convolution + SiLU + complete in-place first3 state writeback; remaining cache unchanged')
