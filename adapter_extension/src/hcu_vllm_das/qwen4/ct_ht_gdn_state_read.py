"""GDN read-only state staging fast path for the guarded TP1/DP2 HT configuration."""
import ast,functools,inspect,textwrap,types,os
import torch
from .ct_ht_gdn_state_move import run

_ENABLED=os.getenv('DAS_QWEN4_HT_STATE_READ')=='1'


def prepare(meta,pages,ids,keep):
    if not 30<=meta.num_prefills<=64 or meta.num_spec_decodes or meta.num_decodes:return None
    n=meta.num_prefills
    if (meta.num_prefill_tokens!=meta.num_actual_tokens or meta.num_actual_tokens!=8192
          or meta.flashinfer_checkpoint_plan is not None or pages.ndim!=4 or pages.shape[1:]!=(32,128,128)
          or not 0<pages.shape[0]<2**31 or pages.stride(0)<524288 or pages.stride()[1:]!=(16384,128,1)
          or pages.device.type!='cuda' or pages.dtype!=torch.float32 or ids.dtype not in (torch.int32,torch.int64)
          or ids.shape!=(n,) or keep.shape!=(n,) or keep.dtype!=torch.bool or ids.device!=pages.device
          or keep.device!=pages.device or ids.requires_grad or pages.requires_grad or keep.requires_grad):
        return None
    # Normalize signed indices with the original PyTorch indexing operator.
    # Bounds behavior and negative indices match pages[ids], no host data readback.
    small=torch.arange(pages.shape[0],device=ids.device,dtype=torch.int32)[ids]
    x=torch.empty((n,32,128,128),device=pages.device,dtype=pages.dtype)
    run(pages,small,keep,x,True,2048,4)
    return x


def _build(fn):
    if (fn.__name__!='_forward_core' or fn.__code__.co_freevars or fn.__module__!='vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn'):
        return None
    src=textwrap.dedent(inspect.getsource(fn));node=ast.parse(src).body[0]
    if node.decorator_list:return None
    target='        initial_state = ssm_state[prefill_state_indices]\n        initial_state[~prefill_has_initial_state, ...] = 0\n'
    if src.count(target)!=1:return None
    changed=src.replace(target,'        initial_state = _das_read(attn_metadata, ssm_state, prefill_state_indices, prefill_has_initial_state)\n        if initial_state is None:\n'+textwrap.indent(target,'    '))
    # No changes to imported modules or class methods. Only bind the derived
    # function to the already loaded layer of this opt-in worker.
    scope=dict(fn.__globals__,_das_read=prepare);exec(compile(changed,__file__+'::<private_layer>', 'exec'),scope)
    return scope['_forward_core']


_INSTALLED = False

def install_model(model_class):
    """Install the default state-read replacement after model construction."""
    original = model_class.__init__
    if getattr(original, '_das_ht_state_read_default', False):
        return

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        global _INSTALLED
        original(self, *args, **kwargs)
        if not _ENABLED or _INSTALLED:
            return
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as GDN
        fn=GDN._forward_core;replacement=_build(fn)
        layers=[m for m in self.modules() if isinstance(m,GDN) and getattr(m._forward_core,'__func__',None) is fn]
        if replacement is None or len(layers)!=30:
            return
        for layer in layers:layer._forward_core=types.MethodType(replacement,layer)
        _INSTALLED = True

    initialize._das_ht_state_read_default = True
    model_class.__init__ = initialize
