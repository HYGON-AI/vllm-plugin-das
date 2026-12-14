# SPDX-License-Identifier: Apache-2.0
"""Opt-in native-MTP2 BS1 greedy rejection; original processing stays intact."""
import ast
import functools
import hashlib
import inspect
import os
import textwrap
import numpy as np
import torch

_audit=dict(enabled=False,selected_calls=0,fallback_calls=0,source_sha256=None,
            scope='Python owner dispatch counts, including warmup; no TPS claim')
_original=None

def admitted(owner,mapping,args,kwargs):
    try:
        if len(args)!=12:return False
        if set(kwargs)-{'use_fp64','use_block_verification','fly_window_size',
                        'fly_entropy_threshold','fly_entropy_top_k','skip_masked_vocab_blocks',
                        'contexts','watermarking','watermarking_skip_mask','watermark_key'}:return False
        logits,draft_cache,draft,cu,pos,idx,expanded,local,temp,seeds,steps,synthetic=args
        if (steps!=2 or synthetic is not None or draft_cache is not None
                or owner.enable_adaptive_verification
                or owner.watermark_key is not None
                or owner.sampler.trace_replay_state is not None
                or owner.sampler.return_sampling_mask
                or kwargs.get('use_block_verification',False)
                or kwargs.get('fly_window_size',0)!=0
                or any(kwargs.get(k) is not None for k in
                       ('contexts','watermarking','watermarking_skip_mask','watermark_key'))):return False
        if (not isinstance(mapping,np.ndarray) or mapping.shape!=(1,)
                or not np.issubdtype(mapping.dtype,np.integer)):return False
        request=int(mapping[0]);temperatures=owner.sampler.sampling_states.temperature.np
        if request<0 or request>=len(temperatures) or temperatures[request]!=0:return False
        if (logits.shape!=(3,248320) or logits.dtype not in (torch.float32,torch.bfloat16)
                or not logits.is_cuda or logits.stride(1)!=1
                or draft.shape!=(3,) or cu.shape!=(2,)
                or draft.dtype not in (torch.int32,torch.int64)
                or cu.dtype not in (torch.int32,torch.int64)
                or draft.stride(0)!=1 or cu.stride(0)!=1):return False
        if any(t.device!=logits.device for t in (draft,cu,pos,idx,expanded,local,temp,seeds)):return False
        return True
    except (AttributeError,IndexError,TypeError,ValueError):
        return False

def _dispatch(owner,mapping,*args,**kwargs):
    if admitted(owner,mapping,args,kwargs):
        from .low_latency_greedy_rejection_candidate import sample
        _audit['selected_calls']+=1
        return sample(args[0],args[2],args[3],args[10])
    _audit['fallback_calls']+=1
    return _original(*args,**kwargs)

def rewrite(original):
    """Replace just the native rejection call; retain logits processing/replay."""
    source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    hits=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='rejection_sample':
            hits.append(node);node.func=ast.Name(id='_hcu_greedy_dispatch',ctx=ast.Load())
            node.args=[ast.Name(id='self',ctx=ast.Load()),ast.Name(id='idx_mapping_np',ctx=ast.Load()),*node.args]
    if len(hits)!=1:raise RuntimeError('Native greedy owner contract changed: expected one rejection_sample call')
    ast.fix_missing_locations(tree);namespace=dict(original.__globals__)
    namespace['_hcu_greedy_dispatch']=_dispatch
    exec(compile(tree,'<hcu-native-greedy-rejection-owner>','exec'),namespace)
    replacement=functools.update_wrapper(namespace[original.__name__],original)
    return replacement,hashlib.sha256(source.encode()).hexdigest()

def enable():
    global _original
    if os.getenv('HCU_QWEN4_GREEDY_REJECTION','0')!='1' or _audit['enabled']:return
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as native
    replacement,sha=rewrite(native.RejectionSampler._verify)
    _original=native.rejection_sample
    native.RejectionSampler._verify=replacement
    _audit.update(enabled=True,source_sha256=sha)

def audit():return dict(_audit)
