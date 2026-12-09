# SPDX-License-Identifier: Apache-2.0
"""Opt-in BS1 MTP2 QKV convolution fusion; larger/mixed batches use the baseline."""
import os
from types import MethodType
import torch
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.compilation.breakable_cudagraph import eager_break_during_capture

_layers={}
_stats={}
_compile_boundaries=[]


def eligible(x,layer,metadata):
    m=x.shape[0] if x.ndim==2 else 0
    allowed=(3,4) if os.getenv('HCU_QWEN4_QKV_CONV_M4','0')=='1' else (3,)
    return (m in allowed and x.shape==(m,2048) and x.dtype==torch.bfloat16
            and x.is_cuda and x.stride(1)==1 and metadata is not None
            and metadata.num_prefills==0 and metadata.num_decodes==0
            and metadata.num_spec_decodes==1 and metadata.num_actual_tokens==m
            and metadata.spec_state_indices_tensor is not None
            and metadata.spec_state_indices_tensor.shape==(1,m)
            and metadata.spec_query_start_loc is not None
            and metadata.spec_query_start_loc.shape==(2,)
            and metadata.num_accepted_tokens is not None
            and metadata.num_accepted_tokens.numel()==1
            and layer.conv1d.bias is None and layer.conv1d.weight.shape==(8192,1,4)
            and layer.activation in ('silu','swish')
            and layer._can_use_fused_gdn_mtp_decode(metadata))


def fused_projection_core(x,layer,metadata,w,ws,core_out):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from .low_latency_quant_ba_candidate import project as quant_ba
    from .low_latency_qkv_conv_candidate import project as qkv_conv
    conv=layer.kv_cache[0]
    if not is_conv_state_dim_first():conv=conv.transpose(-1,-2)
    m=x.shape[0]
    assert conv.shape[1:]==(8192,m+2) and conv.dtype==torch.bfloat16
    q,scale,ba=quant_ba(x,layer.in_proj_ba.weight,bn=1,warps=4)
    mixed=qkv_conv(q,w,scale,ws,conv,layer.conv1d.weight.view(8192,4),
                   metadata.spec_state_indices_tensor[:,0],metadata.num_accepted_tokens)
    b,a=layer.split_ba(ba)
    layer._forward_core_decode_spec_post_conv_fused_norm(
        mixed_qkv=mixed[:,:8192],b=b,a=a,output_gate=mixed[:,8192:].view(m,32,128),
        core_attn_out=core_out,attn_metadata=metadata)
    return


@eager_break_during_capture
def projection_core(x:torch.Tensor,core_out:torch.Tensor,key:str)->None:
    from vllm.forward_context import get_forward_context
    from . import low_latency_quant_ba as ba_module
    layer=_layers[key];stats=_stats[key]
    context=get_forward_context();metadata=context.attn_metadata
    metadata=metadata.get(layer.prefix) if isinstance(metadata,dict) else None
    qkv=layer.in_proj_qkvz;kernel=qkv.scheme.kernel
    if eligible(x,layer,metadata):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        conv=layer.kv_cache[0]
        if not is_conv_state_dim_first():conv=conv.transpose(-1,-2)
        if conv.shape[1:]==(8192,x.shape[0]+2) and conv.dtype==torch.bfloat16:
            w,ws,ins,izp,azp=kernel._get_layer_params(qkv)
            if all(t is None for t in [ins,izp,azp]):
                stats['selected_eager_or_capture_calls']+=1
                # The retained quantization+BA kernel is still executed here.
                ba_stats=ba_module._stats[layer._hcu_quant_ba_key]
                ba_stats['selected_eager_or_capture_calls']+=1;ba_stats['selected_m'][str(x.shape[0])]+=1
                if (x.shape[0]==3 and os.getenv('HCU_QWEN4_GDN_PREPARED_GATES','0')=='1'
                        and layer.A_log.shape==layer.dt_bias.shape==(32,)
                        and layer.A_log.dtype==torch.float32
                        and layer.dt_bias.dtype in (torch.bfloat16,torch.float32)):
                    from .low_latency_gdn_prepared_gates_candidate import fused_projection_core as prepared_core
                    stats['prepared_gates_eager_or_capture_calls']+=1
                    core_out.copy_(prepared_core(x,layer,metadata,w,ws))
                    return
                fused_projection_core(x,layer,metadata,w,ws,core_out)
                return
    stats['fallback_eager_or_capture_calls']+=1
    mixed,ba=ba_module.projection(x,layer._hcu_quant_ba_key)
    from vllm.utils.torch_utils import _encode_layer_name
    torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(mixed,ba,core_out,layer_name=_encode_layer_name(layer.prefix))
    return


def _fake(x,core_out,key):return None


direct_register_custom_op('hcu_qwen4_qkv_conv_core_out',projection_core,
                          mutates_args=['core_out'],fake_impl=_fake)


def audit():
    return dict(compile_boundaries=list(_compile_boundaries),
                multi_request_fused_enabled=os.getenv('HCU_QWEN4_GDN_FUSED_MULTI_REQUEST','0')=='1',
                enabled=os.getenv('HCU_QWEN4_QKV_CONV_FUSION','0')=='1',
                prepared_gates_enabled=os.getenv('HCU_QWEN4_GDN_PREPARED_GATES','0')=='1',
                m4_enabled=os.getenv('HCU_QWEN4_QKV_CONV_M4','0')=='1',
                scope='Eager and graph capture call counts; replay does not execute Python',
                layers=[dict(key=k,**v) for k,v in _stats.items()])


def _register_compile_boundary():
    # This opaque op calls attention and reads ForwardContext metadata. Keep it
    # outside ordinary piecewise CUDA graphs, just like native GDN attention.
    from vllm.config import get_current_vllm_config_or_none
    config = get_current_vllm_config_or_none()
    if config is None:
        return  # Standalone numerical fixtures have no serving configuration.
    compilation = config.compilation_config
    if compilation.splitting_ops is None:
        if not config.model_config.enforce_eager:
            raise RuntimeError("QKV convolution fusion requires initialized attention splitting ops")
        return
    name = "vllm::hcu_qwen4_qkv_conv_core_out"
    if name not in compilation.splitting_ops:
        compilation.splitting_ops = [*compilation.splitting_ops, name]
    _compile_boundaries.append({"splitting_ops": list(compilation.splitting_ops),
                                "cudagraph_mode": str(compilation.cudagraph_mode)})


def enable(module):
    if os.getenv('HCU_QWEN4_QKV_CONV_FUSION','0')!='1':return
    _register_compile_boundary()
    from .low_latency_quant_ba import _layers as ba_layers
    count=0
    module_ids={id(m) for m in module.modules()}
    for key,layer in ba_layers.items():
        if id(layer) not in module_ids or hasattr(layer,'_hcu_original_qkv_conv_forward_cuda'):continue
        if not (layer.tp_size==1 and layer.num_v_heads==32 and layer.num_k_heads==16
                and layer.head_v_dim==layer.head_k_dim==128 and layer.conv1d.bias is None
                and layer.conv1d.weight.shape==(8192,1,4)):
            continue
        _layers[key]=layer;_stats[key]=dict(name=layer.prefix,selected_eager_or_capture_calls=0,fallback_eager_or_capture_calls=0,prepared_gates_eager_or_capture_calls=0,gate_parameter_contract=dict(a_log_shape=list(layer.A_log.shape),a_log_dtype=str(layer.A_log.dtype),dt_bias_shape=list(layer.dt_bias.shape),dt_bias_dtype=str(layer.dt_bias.dtype)))
        # Keep fused recurrence/norm on the established single-request path.
        # With stock 0.33, the concurrent smoke differs numerically from the
        # native unfused baseline. Use its existing fallback for larger batches.
        if os.getenv('HCU_QWEN4_GDN_FUSED_MULTI_REQUEST','0')!='1':
            layer._hcu_original_can_use_fused_gdn_mtp_decode=layer._can_use_fused_gdn_mtp_decode
            def single_request_fused_decode(self,metadata):
                return (metadata.num_spec_decodes==1
                        and self._hcu_original_can_use_fused_gdn_mtp_decode(metadata))
            layer._can_use_fused_gdn_mtp_decode=MethodType(single_request_fused_decode,layer)
        layer._hcu_original_qkv_conv_forward_cuda=layer.forward_cuda
        layer._hcu_qkv_conv_key=key
        def forward(self,hidden_states,qkvz_input=None):
            if not (self.enable_fused_gdn_spec_decode and hidden_states.dtype==torch.bfloat16
                    and self.norm.weight.dtype in (torch.bfloat16,torch.float32) and qkvz_input is None):
                return self._hcu_original_qkv_conv_forward_cuda(hidden_states,qkvz_input)
            # Allocate the output in the compiled partition, as native GDN
            # does. The opaque attention boundary only mutates this buffer.
            # A new allocation returned from the boundary would leave the
            # following piecewise graph dependent on an unstable address.
            core=hidden_states.new_zeros((hidden_states.shape[0],32,128))
            torch.ops.vllm.hcu_qwen4_qkv_conv_core_out(
                hidden_states,core,self._hcu_qkv_conv_key)
            return self.out_proj(core.flatten(-2))[0]
        layer.forward_cuda=MethodType(forward,layer);count+=1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled Qwen4 QKV convolution fusion on %d GDN layers',count)
