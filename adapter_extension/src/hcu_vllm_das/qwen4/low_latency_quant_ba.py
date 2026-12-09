# SPDX-License-Identifier: Apache-2.0
"""Opt-in GDN projection pair, with explicit per-call quantization outputs."""
import os
from collections import Counter
from types import MethodType
import torch
from vllm.utils.torch_utils import direct_register_custom_op

_layers={}
_stats={}


def projection(x:torch.Tensor,key:str)->tuple[torch.Tensor,torch.Tensor]:
    layer=_layers[key];stats=_stats[key]
    from .low_latency_w8a8 import Qwen4DecodeInt8Kernel,_small_mm
    qkv=layer.in_proj_qkvz;ba=layer.in_proj_ba
    kernel=getattr(getattr(qkv,'scheme',None),'kernel',None)
    params=kernel._get_layer_params(qkv) if type(kernel) is Qwen4DecodeInt8Kernel else None
    supported=(x.ndim==2 and 1<=x.shape[0]<=4 and x.shape[1]==2048 and x.dtype==torch.bfloat16 and x.is_cuda and x.stride(1)==1 and params is not None)
    if supported:
        w,ws,ins,izp,azp=params
        supported=(w.shape==(2048,12288) and w.stride()==(1,2048) and w.dtype==torch.int8
                   and ws.shape==(12288,1) and ws.dtype==torch.float32 and ws.is_contiguous()
                   and all(t is None for t in [ins,izp,azp]) and ba.weight.shape==(64,2048)
                   and ba.weight.dtype==torch.bfloat16 and ba.weight.is_contiguous()
                   and all(t.device==x.device for t in [w,ws,ba.weight]))
    if not supported:
        stats['fallback_eager_or_capture_calls']+=1
        return qkv(x)[0],ba(x)[0]
    from .low_latency_quant_ba_candidate import project
    q,scale,ba_out=project(x,ba.weight,bn=1 if x.shape[0]>1 else 2,warps=4)
    stats['selected_eager_or_capture_calls']+=1;stats['selected_m'][str(x.shape[0])]+=1
    return _small_mm(q,w,scale,ws,x.dtype),ba_out


def _fake(x,key):
    return x.new_empty((x.shape[0],12288)),x.new_empty((x.shape[0],64))


direct_register_custom_op('hcu_qwen4_quant_ba_projection',projection,fake_impl=_fake)


def audit():
    return {'enabled':os.getenv('HCU_QWEN4_QUANT_BA','0')=='1',
            'registry_kind':'Model module references only; no input or activation cache',
            'counts_scope':'Eager/graph-capture Python calls; graph replay does not rerun counters',
            'layers':[{'key':k,**v,'selected_m':dict(v['selected_m'])} for k,v in _stats.items()]}


def enable_qwen4_quant_ba(module):
    if os.getenv('HCU_QWEN4_QUANT_BA','0')!='1':return
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention,_encode_layer_name
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    from .low_latency_w8a8 import Qwen4DecodeInt8Kernel
    ctx=get_current_vllm_config_or_none()
    if envs.VLLM_BATCH_INVARIANT or ctx is None or not isinstance(ctx.quant_config,SlimQuantW8A8Config):return
    p=ctx.parallel_config
    if p.tensor_parallel_size!=1 or p.pipeline_parallel_size!=1 or p.data_parallel_size!=1 or p.enable_expert_parallel:return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(ctx.model_config.hf_config,'architectures',None) or []):return
    if torch.cuda.get_device_properties(0).gcnArchName.split(':',1)[0]!='gfx938':return
    count=0
    for name,layer in module.named_modules():
        if not isinstance(layer,QwenGatedDeltaNetAttention) or hasattr(layer,'_hcu_original_quant_ba_forward_cuda'):continue
        qkv=layer.in_proj_qkvz;ba=layer.in_proj_ba
        if not (type(getattr(getattr(qkv,'scheme',None),'kernel',None)) is Qwen4DecodeInt8Kernel
                and type(ba.quant_method) is UnquantizedLinearMethod and ba.bias is None
                and ba.weight.shape==(64,2048) and qkv.weight.shape==(12288,2048)
                and getattr(layer, '_ba_stream', None) is None and not layer.gqa_interleaved_layout
                and layer.tp_size==1 and layer.num_v_heads==32 and layer.head_v_dim==128):continue
        # Custom-op string arguments are persisted by vLLM's AOT cache.
        # A process-local object id would point at a missing registry entry
        # after the next cold start using the same cache directory.
        key=layer.prefix
        if key in _layers and _layers[key] is not layer:
            raise RuntimeError(f'Duplicate Qwen4 GDN layer prefix: {key}')
        _layers[key]=layer;_stats[key]={'name':name,'selected_eager_or_capture_calls':0,'fallback_eager_or_capture_calls':0,'selected_m':Counter()}
        layer._hcu_quant_ba_key=key;layer._hcu_original_quant_ba_forward_cuda=layer.forward_cuda
        def fused_forward(self,hidden_states,qkvz_input=None):
            # Keep the existing core-attention/out-projection contract verbatim.
            if not (self.enable_fused_gdn_spec_decode and hidden_states.dtype==torch.bfloat16
                    and self.norm.weight.dtype in (torch.bfloat16,torch.float32) and qkvz_input is None):
                if qkvz_input is None:
                    return self._hcu_original_quant_ba_forward_cuda(hidden_states)
                return self._hcu_original_quant_ba_forward_cuda(hidden_states,qkvz_input)
            mixed_qkvz,ba=torch.ops.vllm.hcu_qwen4_quant_ba_projection(hidden_states,self._hcu_quant_ba_key)
            core=torch.zeros((hidden_states.size(0),self.num_v_heads//self.tp_size,self.head_v_dim),dtype=hidden_states.dtype,device=hidden_states.device)
            torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(mixed_qkvz,ba,core,layer_name=_encode_layer_name(self.prefix))
            return self.out_proj(core.flatten(-2))[0]
        layer.forward_cuda=MethodType(fused_forward,layer);count+=1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled Qwen4 input quantization + BA projection on %d GDN modules',count)
    if os.getenv('HCU_QWEN4_QKV_CONV_FUSION','0')=='1':
        from .low_latency_qkv_conv import enable
        enable(module)
