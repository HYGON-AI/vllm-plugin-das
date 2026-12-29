"""Experimental mixed prefill for the isolated BW1000 measurement wheel."""
from functools import lru_cache, wraps
import os
import torch
from .lab28_bounded import run
from .environment import qwen4_optional_ops_enabled

@lru_cache(maxsize=25)
def note(*args):
    print('GDN28', *args, flush=True)

def wrap_prefill(m,original,active):
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import NULL_BLOCK_ID
    from .gdn_aiter import aiter_prefill_selected
    from . import mamba_prefill_checkpoint as checkpoints
    if not qwen4_optional_ops_enabled() or os.getenv('LAB_GDN28')!='1':
        return original
    native_conv=m.causal_conv1d_fn
    verified=set()
    disabled=set()
    note('inner checked', original.__code__.co_filename,original.__code__.co_firstlineno)
    @wraps(original)
    def hook(self,mixed_qkv,b,a,core_attn_out):
        def base():
            return original(self,mixed_qkv,b,a,core_attn_out)
        ctx=active.get()
        if ctx is None:
            return base()
        meta=ctx.metadata
        if meta is None or not meta.num_prefills or meta.num_actual_tokens<2048:
            return base()
        if meta.num_prefills != 1 or meta.num_decodes or meta.flashinfer_checkpoint_plan is not None:
            note('multi/plan',meta.num_prefills,meta.num_decodes,meta.flashinfer_checkpoint_plan is not None)
            return base()
        ind=meta.non_spec_token_indx
        sp=meta.spec_token_indx
        if sp is None or ind is None or meta.spec_sequence_masks is None or not meta.num_spec_decodes:
            return base()
        rows=ind.numel()
        if rows%32 or rows<2048 or rows>32768 or rows+sp.numel()!=meta.num_actual_tokens:
            return base()
        x=mixed_qkv[:meta.num_actual_tokens]
        w=self.conv1d.weight
        st=self.kv_cache[0]
        if not m.is_conv_state_dim_first():
            st=st.transpose(1,2)
        ids=meta.non_spec_state_indices_tensor
        init=meta.has_initial_state
        qs=meta.non_spec_query_start_loc
        note('layout',tuple(x.shape),tuple(x.stride()),x.dtype,st.dtype,tuple(st.shape),tuple(st.stride()),tuple(w.shape),w.dtype,tuple(ids.shape),tuple(init.shape),tuple(qs.shape),self.activation,ctx is not None,aiter_prefill_selected())
        if (self.tp_size!=1 or self.num_k_heads!=16 or self.num_v_heads!=32
                or self.head_k_dim!=128 or self.head_v_dim!=128 or not aiter_prefill_selected()
                or w.shape!=(8192,1,4) or not w.is_contiguous()
                or x.ndim!=2 or x.shape[1]!=8192 or x.stride(1)!=1
                or not 8192<=x.stride(0)<=16384
                or self.conv1d.bias is not None or self.activation not in ('silu','swish')
                or not x.is_cuda or x.dtype!=torch.bfloat16 or w.dtype!=x.dtype or st.dtype!=x.dtype
                or st.ndim!=3 or st.size(1)!=8192 or st.size(2)<3
                or ids.numel()!=1 or init.numel()!=1 or qs.numel()!=2
                or ind.ndim!=1 or not ind.is_contiguous() or ind.dtype not in (torch.int32,torch.int64)
                or a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=32
                or self.A_log.numel()!=32 or self.dt_bias.numel()!=32
                or not self.A_log.is_contiguous() or not self.dt_bias.is_contiguous()
                or torch.cuda.get_device_properties(x.device).gcnArchName.split(':')[0]!='gfx936'
                or torch.cuda.is_current_stream_capturing()):
            return base()
        variant=(x.device,x.stride(0),st.stride(),a.dtype,ind.dtype)
        if variant in disabled:
            return base()
        w=w.view(8192,4)
        aa=a.index_select(0,ind)
        bb=b.index_select(0,ind)
        def candidate(state):
            return run(x,ind,w,state,ids,init,NULL_BLOCK_ID,aa,bb,self.A_log,self.dt_bias,8,1024,2)
        # Compare only private copies before any stateful step on the first real batch.
        if variant not in verified:
            assert int(ind.min())>=0 and int(ind.max())<len(x)
            assert qs.tolist()==[0,rows] and NULL_BLOCK_ID!=ids.item() and 0<=ids.item()<len(st)
            old=st.clone()
            other=st.clone()
            trial=candidate(other)
            y=native_conv(x.index_select(0,ind).T,w,None,conv_states=old,activation=self.activation,has_initial_state=init,cache_indices=ids,query_start_loc=qs,metadata=meta)
            ref=m.fused_post_conv_prep(conv_output=y.T,a=aa,b=bb,A_log=self.A_log,dt_bias=self.dt_bias,num_k_heads=16,head_k_dim=128,head_v_dim=128,apply_l2norm=True,output_g_exp=False)
            slot=ids.item()
            same_bits=torch.equal(old.view(torch.int16),other.view(torch.int16))
            same_history=torch.equal(old[slot,:,:3],other[slot,:,:3])
            finite=bool(torch.isfinite(other[slot,:,:3]).all().item())
            note('state',slot, 'numeric',torch.equal(old,other),'bits',same_bits,'history',same_history,'finite',finite,'nan_count',torch.isnan(old).sum().item(),'stride',tuple(old.stride()))
            if not same_bits:
                diff=(old.view(torch.int16)!=other.view(torch.int16))
                note('mismatch',diff.sum().item(),diff[slot].sum().item(),diff.any(dim=1).sum(dim=0).tolist())
            equal=[torch.equal(u,v) for u,v in zip(trial,ref)]+[same_bits and same_history and finite]
            note('shadow',rows,tuple(equal))
            del trial,ref,old,other,y
            if not all(equal):
                disabled.add(variant)
                return base()
            verified.add(variant)
        spec=meta.spec_state_indices_tensor
        short=m.causal_conv1d_update(x.index_select(0,sp),st,w,None,self.activation,
                conv_state_indices=spec[:,0][:meta.num_spec_decodes],
                num_accepted_tokens=meta.num_accepted_tokens,query_start_loc=meta.spec_query_start_loc,
                max_query_len=spec.size(-1),validate_data=False)
        q,k,v,g,beta=candidate(st)
        if ctx is not None:
            checkpoints.export_conv(meta.checkpoint,x,st,qs,ctx.conv_history_len,token_indices=ind)
        sq,sk,sv=self.rearrange_mixed_qkv(short)
        ssm=self.kv_cache[1]
        dec,_=m.fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log,a=a.index_select(0,sp),b=b.index_select(0,sp),dt_bias=self.dt_bias,
            q=sq,k=sk,v=sv,initial_state=ssm,inplace_final_state=True,
            cu_seqlens=meta.spec_query_start_loc[:meta.num_spec_decodes+1],
            ssm_state_indices=spec,num_accepted_tokens=meta.num_accepted_tokens,use_qk_l2norm_in_kernel=True)
        ix=meta.prefill_state_indices
        state=ssm[ix]
        state[~meta.prefill_has_initial_state,...]=0
        out,last=self.chunk_gated_delta_rule(
            q=q.unsqueeze(0),k=k.unsqueeze(0),v=v.unsqueeze(0),g=g.unsqueeze(0),beta=beta.unsqueeze(0),
            initial_state=state,output_final_state=True,cu_seqlens=meta.prefill_query_start_loc,
            chunk_indices=meta.chunk_indices,chunk_offsets=meta.chunk_offsets,
            use_qk_l2norm_in_kernel=False,aiter_prefill_metadata=meta.aiter_prefill_metadata)
        ssm[ix]=last.to(ssm.dtype)
        core_attn_out.index_copy_(0,sp,dec.squeeze(0))
        core_attn_out.index_copy_(0,ind,out.squeeze(0))
        note('completed',rows,sp.numel())
    return hook
