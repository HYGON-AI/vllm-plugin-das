"""Opt-in GDN read-only state staging for checked, private TP1/DP2 workers.
The original layer still writes back its state and produces all checkpoints.
"""
import ast,hashlib,inspect,textwrap,types,os
from collections import Counter
from pathlib import Path
import torch
from .ct_ht_gdn_state_move import run

_REF='c6c037ad94d217aa2710cf29d25d8fa6e3856d1be9fc67fa8bd8681b1f5417f9'
_STATS=Counter()
_MODE='off'
_SIG=set()
_SELECTED=set()

def prepare(meta,pages,ids,keep):
    if _MODE=='off' or not 30<=meta.num_prefills<=64 or meta.num_spec_decodes or meta.num_decodes:return None
    n=meta.num_prefills
    if (meta.num_prefill_tokens!=meta.num_actual_tokens or meta.num_actual_tokens!=8192
          or meta.flashinfer_checkpoint_plan is not None or pages.ndim!=4 or pages.shape[1:]!=(32,128,128)
          or not 0<pages.shape[0]<2**31 or pages.stride(0)<524288 or pages.stride()[1:]!=(16384,128,1)
          or pages.device.type!='cuda' or pages.dtype!=torch.float32 or ids.dtype not in (torch.int32,torch.int64)
          or ids.shape!=(n,) or keep.shape!=(n,) or keep.dtype!=torch.bool or ids.device!=pages.device
          or keep.device!=pages.device or ids.requires_grad or pages.requires_grad or keep.requires_grad):
        _STATS['unsupported']+=1;return None
    band=1 if n<=32 else 2
    sig=(band,pages.stride(0),str(ids.dtype),ids.stride(0),keep.stride(0))
    if _MODE=='on' and sig not in _SELECTED:return None
    key='samples:'+str(sig)
    if _MODE=='check' and _STATS[key]>=12:return None
    # Normalize signed indices with the original PyTorch indexing operator.
    # Bounds behavior and negative indices match pages[ids], no host data readback.
    small=torch.arange(pages.shape[0],device=ids.device,dtype=torch.int32)[ids]
    x=torch.empty((n,32,128,128),device=pages.device,dtype=pages.dtype)
    run(pages,small,keep,x,True,2048,4)
    if _MODE=='check':
        ref=pages[ids];ref[~keep,...]=0
        if not torch.equal(x.view(torch.int32),ref.view(torch.int32)):
            _STATS['bad']+=1;raise RuntimeError('GDN read-only state staging mismatch')
        _STATS[key]+=1;_SIG.add(sig)
        return ref
    _STATS['used']+=1
    return x

def _build(fn):
    path=Path(inspect.getfile(fn)).resolve()
    if (fn.__name__!='_forward_core' or fn.__code__.co_freevars or fn.__module__!='vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn'
        or hashlib.sha256(path.read_bytes()).hexdigest()!=_REF):return None
    src=textwrap.dedent(inspect.getsource(fn));node=ast.parse(src).body[0]
    if node.decorator_list:return None
    target='        initial_state = ssm_state[prefill_state_indices]\n        initial_state[~prefill_has_initial_state, ...] = 0\n'
    if src.count(target)!=1:return None
    changed=src.replace(target,'        initial_state = _das_read(attn_metadata, ssm_state, prefill_state_indices, prefill_has_initial_state)\n        if initial_state is None:\n'+textwrap.indent(target,'    '))
    # No changes to imported modules or class methods. Only bind the derived
    # function to the already loaded layer of this opt-in worker.
    scope=dict(fn.__globals__,_das_read=prepare);exec(compile(changed,__file__+'::<private_layer>', 'exec'),scope)
    return scope['_forward_core']

def policy(worker,mode):
    global _MODE
    if mode=='check':
        assert os.getenv('DAS_QWEN4_HT_STATE_READ')=='1' and _MODE=='off'
        v=worker.vllm_config;p=v.parallel_config
        assert v.model_config.enforce_eager and p.tensor_parallel_size==1 and p.data_parallel_size==2 and p.enable_expert_parallel and p.all2all_backend=='deepep_high_throughput'
        assert torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(':')[0]=='gfx936'
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as GDN
        fn=GDN._forward_core;replacement=_build(fn)
        layers=[m for m in worker.model_runner.model.modules() if isinstance(m,GDN) and getattr(m._forward_core,'__func__',None) is fn]
        if replacement is not None and len(layers)==30:
            for layer in layers:layer._forward_core=types.MethodType(replacement,layer)
            _STATS['installed']=len(layers)
        _MODE='check'
    elif mode=='on':
        assert _MODE=='check' and not _STATS['bad']
        _SELECTED.update(sig for sig in _SIG if _STATS['samples:'+str(sig)]>=8)
        _MODE='on' if _SELECTED else 'off'
    elif mode!='status':raise RuntimeError(mode)
    return dict(mode=_MODE,counters=dict(_STATS),selected=sorted(_SELECTED))
