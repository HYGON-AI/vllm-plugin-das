# SPDX-License-Identifier: Apache-2.0
"""Default-off BS1/MTP2 native drafted/verified metric counter fusion."""
import functools
import hashlib
import inspect
import os
import numpy as np
import torch

_original=None
_audit=dict(enabled=False,selected_calls=0,fallback_calls=0,source_sha256=None,
            scope='Per-step Python dispatch counts, including warmup; no TPS claim')

def admitted(owner,batch):
    try:
        if owner.speculator is None or batch.num_draft_tokens_per_req is None:return False
        d=owner.req_states.draft_tokens;idx=batch.idx_mapping;cu=batch.cu_num_logits
        mapping=batch.idx_mapping_np
        if (owner.num_speculative_steps!=2 or batch.num_reqs!=1
                or owner.model_state.num_new_sampled_tokens_per_step!=1
                or d.ndim!=2 or d.shape[1]!=2 or d.dtype!=torch.int64
                or idx.shape!=(1,) or cu.shape!=(2,)
                or idx.dtype not in (torch.int32,torch.int64)
                or cu.dtype not in (torch.int32,torch.int64)
                or not d.is_cuda or d.device!=idx.device or d.device!=cu.device
                or not isinstance(mapping,np.ndarray) or mapping.shape!=(1,)
                or not np.issubdtype(mapping.dtype,np.integer)):
            return False
        return 0<=int(mapping[0])<d.shape[0]
    except (AttributeError,IndexError,TypeError,ValueError):return False

def dispatch(owner,batch):
    if admitted(owner,batch):
        from .low_latency_draft_counts_candidate import counts
        _audit['selected_calls']+=1
        return counts(owner.req_states.draft_tokens,batch.idx_mapping,batch.cu_num_logits,1)
    _audit['fallback_calls']+=1
    return _original(owner,batch)

def enable():
    global _original
    if os.getenv('HCU_QWEN4_DRAFT_COUNTS','1')!='1' or _audit['enabled']:return
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if not hasattr(GPUModelRunner, '_get_num_drafted_and_verified'):
        # vLLM 0.33 does not produce these newer per-request counters, so
        # there is no native counter chain to fuse on that release.
        _audit['unavailable_reason'] = 'native drafted/verified counters absent'
        return
    _original=GPUModelRunner._get_num_drafted_and_verified
    source=inspect.getsource(_original)
    # The source contract is qualified by the offline fixture before serving.
    GPUModelRunner._get_num_drafted_and_verified=functools.wraps(_original)(dispatch)
    _audit.update(enabled=True,source_sha256=hashlib.sha256(source.encode()).hexdigest())

def audit():return dict(_audit)
