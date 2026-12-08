# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx938 small-row QSA score packing and native 1024-thread top-k."""
import os
from functools import wraps
from pathlib import Path
import torch

_stats = {'selected_eager_or_capture_calls': 0, 'fallback_eager_or_capture_calls': 0, 'profiles': {}}
_live = {}
_original = None

def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_QSA_HEADPACK_NATIVE', '0') == '1',
                native_mode=4, native_library=os.getenv('QWEN4_TOPK_NATIVE_LIB'),
                counts_scope='Python eager/capture calls; graph replay does not increment counters',
                **{k:v for k,v in _stats.items() if k != 'profiles'}, profiles=list(_stats['profiles'].values()))

def _supported(q,k,table,req,pos,lens,token_topk,ratio,out,max_seq_len):
    ts=(q,k,table,req,pos,lens)
    return (all(t.is_cuda and t.device == q.device for t in ts)
            and q.ndim == 3 and 1 <= q.shape[0] <= 4 and q.shape[1:] == (4,128)
            and q.dtype in (torch.bfloat16,torch.float8_e4m3fn)
            and k.ndim == 4 and k.shape[2:] == (1,128)
            and k.dtype in (torch.bfloat16,torch.float8_e4m3fn)
            and all(k.shape) and table.ndim == 2 and all(table.shape)
            and table.dtype == req.dtype == lens.dtype == torch.int32 and pos.dtype in (torch.int32, torch.int64)
            and req.shape == pos.shape == (q.shape[0],) and req.stride(0) == pos.stride(0) == 1
            and lens.shape == (table.shape[0],) and lens.stride(0) == 1
            and table.stride(1) == 1 and q.stride(2) == k.stride(3) == 1
            and token_topk == 2048 and ratio == 4
            and (max_seq_len is None or 0 < max_seq_len <= 16384)
            and (out is None or (out.is_cuda and out.device == q.device and out.shape == (q.shape[0],2051)
                                and out.dtype == torch.int32 and out.stride(1) == 1)))

def _select(q,k,table,req,pos,lens,token_topk,ratio,out,single_row_decode,max_seq_len):
    from vllm.models.qwen4_exp.amd.ops import qsa
    from .low_latency_qsa_headpack_candidate import score
    from .low_latency_qsa_topk_native_candidate import topk
    cols=table.shape[1]*k.shape[1]
    if max_seq_len is not None: cols=min(cols,-(-max_seq_len//ratio))
    logits,visible=score(q,k,table,req,pos,lens,ratio,num_columns=cols,bn=32,warps=2,stages=2)
    blocks=topk(logits,visible,mode=4)
    if os.getenv('HCU_QWEN4_QSA_DETERMINISTIC', '0') == '1':
        from .low_latency_qsa_deterministic import repair_expand
        return repair_expand(logits,visible,blocks,pos,lens,req,out)
    return qsa.expand_qsa_block_indices_cuda(blocks,pos,lens,req,ratio,token_topk,out)

def validate_live():
    """Explicit idle-worker diagnostic on current graph input buffers, no steady-path sync."""
    from vllm.models.qwen4_exp.amd.ops import qsa
    from .low_latency_qsa_headpack_candidate import score
    rows=[]
    for args in _live.values():
        q,k,table,req,pos,lens,token_topk,ratio,_,single,maxlen=args
        cols=table.shape[1]*k.shape[1]
        if maxlen is not None:cols=min(cols,-(-maxlen//ratio))
        ref,vis=qsa.qsa_mqa_paged(q,k,table,req,pos,lens,ratio,num_columns=cols,single_row_decode=single)
        got,vis2=score(q,k,table,req,pos,lens,ratio,num_columns=cols,bn=32,warps=2,stages=2)
        mask=torch.arange(cols,device=q.device)[None,:]<vis[:,None]
        old=_original(q,k,table,req,pos,lens,token_topk,ratio,None,single,maxlen)
        new=_select(q,k,table,req,pos,lens,token_topk,ratio,None,single,maxlen)
        rows.append(dict(q_shape=list(q.shape),q_stride=list(q.stride()),cache_shape=list(k.shape),
                         visible=vis.tolist(),visible_exact=bool(torch.equal(vis,vis2)),
                         scores_exact=bool(torch.equal(ref[mask],got[mask])),
                         expanded_multiset_exact=bool(torch.equal(old.sort(-1).values,new.sort(-1).values))))
    return dict(profiles=rows,scope='Explicit diagnostic reads actual graph input buffers after completed requests; no cached outputs are reused')

def enable():
    global _original
    if os.getenv('HCU_QWEN4_QSA_HEADPACK_NATIVE','0') != '1':return
    from vllm import envs
    if envs.VLLM_BATCH_INVARIANT or torch.cuda.get_device_properties(0).gcnArchName.split(':',1)[0]!='gfx938':return
    from vllm.models.qwen4_exp.amd.ops import qsa
    from . import low_latency_qsa_topk_native_candidate as native
    import ctypes
    lib=Path(os.environ['QWEN4_TOPK_NATIVE_LIB'])
    if not lib.is_file():raise RuntimeError(f'QSA native library absent: {lib}')
    # Load outside graph capture; keep the ABI identical to the qualified offline probe.
    if native._lib is None:
        native._lib=ctypes.CDLL(str(lib))
        native._lib.qwen4_topk_variant.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*4+[ctypes.c_void_p]
        native._lib.qwen4_topk_variant.restype=ctypes.c_int
    original=qsa.qsa_select_paged_tokens
    if getattr(original,'_hcu_headpack_native',False):return
    _original=original
    @wraps(original)
    def selected(q,k_cache,page_table,token_to_req,query_positions,sequence_lengths,token_topk,compress_ratio,
                 out=None,single_row_decode=False,max_seq_len=None):
        args=(q,k_cache,page_table,token_to_req,query_positions,sequence_lengths,token_topk,compress_ratio,out,single_row_decode,max_seq_len)
        if not _supported(q,k_cache,page_table,token_to_req,query_positions,sequence_lengths,token_topk,compress_ratio,out,max_seq_len):
            _stats['fallback_eager_or_capture_calls']+=1
            return original(*args)
        _stats['selected_eager_or_capture_calls']+=1
        key=(tuple(q.shape),tuple(q.stride()),str(q.dtype),str(k_cache.dtype),page_table.shape[1],max_seq_len)
        _stats['profiles'].setdefault(key,dict(q_shape=list(q.shape),q_stride=list(q.stride()),q_dtype=str(q.dtype),cache_dtype=str(k_cache.dtype),table_width=page_table.shape[1],max_seq_len=max_seq_len))
        if os.getenv('HCU_QWEN4_QSA_LIVE_DIAGNOSTIC','0')=='1' and torch.cuda.is_current_stream_capturing():
            live_key=(q.shape[0],str(q.dtype),str(k_cache.dtype))
            if live_key in _live or len(_live)<4:_live[live_key]=args
        return _select(*args)
    selected._hcu_headpack_native=True
    qsa.qsa_select_paged_tokens=selected
