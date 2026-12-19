# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP8 QKV projection/conv fusion for a single MTP decode request."""
import os
from types import MethodType

import torch
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.compilation.breakable_cudagraph import eager_break_during_capture

_layers = {}
_stats = {}
_compile_boundaries = []


def eligible(x, layer, metadata):
    from .low_latency_fp8 import Qwen4DecodeFp8Kernel
    qkv = layer.in_proj_qkvz
    kernel = getattr(getattr(qkv, 'scheme', None), 'fp8_linear', None)
    m = x.shape[0] if x.ndim == 2 else 0
    return (
        m in (2, 3, 4) and x.shape == (m, 2048)
        and x.dtype == torch.bfloat16 and x.is_cuda and x.is_contiguous()
        and type(kernel) is Qwen4DecodeFp8Kernel
        and qkv.weight.shape == (2048, 12288)
        and qkv.weight.dtype == torch.float8_e4m3fn
        and qkv.weight.stride() == (1, 2048)
        and getattr(qkv, 'bias', None) is None
        and qkv.weight_scale.shape == (12288, 1)
        and qkv.weight_scale.dtype == torch.float32
        and qkv.weight_scale.is_contiguous()
        and metadata is not None and metadata.num_prefills == 0
        and metadata.num_decodes == 0 and metadata.num_spec_decodes == 1
        and metadata.num_actual_tokens == m
        and metadata.spec_state_indices_tensor is not None
        and metadata.spec_state_indices_tensor.ndim == 2
        and metadata.spec_state_indices_tensor.shape[0] == 1
        and m <= metadata.spec_state_indices_tensor.shape[1] <= 4
        and metadata.spec_query_start_loc is not None
        and metadata.spec_query_start_loc.shape == (2,)
        and metadata.num_accepted_tokens is not None
        and metadata.num_accepted_tokens.numel() == 1
        and layer.conv1d.bias is None
        and layer.conv1d.weight.shape == (8192, 1, 4)
        and layer.conv1d.weight.dtype == torch.bfloat16
        and layer.conv1d.weight.is_contiguous()
        and layer.activation in ('silu', 'swish')
        and layer._can_use_fused_gdn_mtp_decode(metadata)
    )


@eager_break_during_capture
def projection_core(x: torch.Tensor, core_out: torch.Tensor, key: str) -> None:
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.utils.torch_utils import _encode_layer_name
    from .low_latency_fp8_qkv_conv_kernel import project

    layer = _layers[key]
    stats = _stats[key]
    metadata = get_forward_context().attn_metadata
    metadata = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    # Preserve the native BA projection and quantizer.
    ba = None
    if eligible(x, layer, metadata):
        conv = layer.kv_cache[0]
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        if (conv.ndim == 3 and conv.shape[1] == 8192
                and conv.shape[2] >= metadata.spec_state_indices_tensor.shape[1] + 2
                and conv.dtype == torch.bfloat16):
            qkv = layer.in_proj_qkvz
            kernel = qkv.scheme.fp8_linear
            w, ws, xs, xub = kernel._get_layer_params(qkv)
            if xs is None and xub is None:
                fused = None
                if os.getenv('HCU_QWEN4_FP8_QUANT_BA', '0') == '1':
                    from .low_latency_fp8_quant_ba import try_project
                    fused = try_project(x, layer.in_proj_ba, kernel.quant_fp8)
                if fused is None:
                    ba = layer.in_proj_ba(x)[0]
                    q, qs = kernel.quant_fp8(x, xs, xub)
                else:
                    q, qs, ba = fused
                mixed = project(q, w, qs, ws, conv,
                                layer.conv1d.weight.view(8192, 4),
                                metadata.spec_state_indices_tensor[:, 0],
                                metadata.num_accepted_tokens)
                b, a = layer.split_ba(ba)
                nozero = os.getenv('HCU_QWEN4_FP8_GDN_NOZERO', '0') == '1'
                if nozero:
                    from .low_latency_fp8_gdn_nozero import supported, decode
                    nozero = supported(layer, mixed, a, b, metadata)
                if nozero:
                    decode(
                        mixed_qkv=mixed[:, :8192], a=a, b=b,
                        A_log=layer.A_log, dt_bias=layer.dt_bias,
                        state_indices=metadata.spec_state_indices_tensor,
                        cu_seqlens=metadata.spec_query_start_loc,
                        num_accepted_tokens=metadata.num_accepted_tokens,
                        state=layer.kv_cache[1],
                        output_gate=mixed[:, 8192:].view(x.shape[0], 32, 128),
                        norm_weight=layer.norm.weight, out=core_out,
                        scale=layer.head_k_dim**-0.5,
                        norm_eps=layer.layer_norm_epsilon,
                        output_gate_activation=layer.norm.activation)
                    stats['gdn_nozero_selected_m'][str(x.shape[0])] += 1
                else:
                    layer._forward_core_decode_spec_post_conv_fused_norm(
                        mixed_qkv=mixed[:, :8192], b=b, a=a,
                        output_gate=mixed[:, 8192:].view(x.shape[0], 32, 128),
                        core_attn_out=core_out, attn_metadata=metadata)
                stats['selected_eager_or_capture_calls'] += 1
                stats['selected_m'][str(x.shape[0])] += 1
                return
    stats['fallback_eager_or_capture_calls'] += 1
    ba = layer.in_proj_ba(x)[0]
    mixed = layer.in_proj_qkvz(x)[0]
    if os.getenv('HCU_QWEN4_FP8_GDN_STRIDED', '0') == '1':
        from .low_latency_fp8_gdn_strided import decode
        if decode(layer, mixed, ba, core_out, metadata):
            counts = stats['strided_selected_m']
            counts[str(x.shape[0])] = counts.get(str(x.shape[0]), 0) + 1
            return
    torch.ops.vllm.qwen_gdn_attention_core_fused_norm_packed(
        mixed, ba, core_out, layer_name=_encode_layer_name(layer.prefix))
    return


def _fake(x, core_out, key):
    return None


direct_register_custom_op('hcu_qwen4_fp8_qkv_conv_core_out', projection_core,
                          mutates_args=['core_out'], fake_impl=_fake)


def audit():
    return dict(compile_boundaries=list(_compile_boundaries),
                multi_request_fused_enabled=os.getenv('HCU_QWEN4_GDN_FUSED_MULTI_REQUEST', '0') == '1',
                output_ownership='Caller-owned zeroed output, in-place attention boundary',
                enabled=os.getenv('HCU_QWEN4_FP8_QKV_CONV', '0') == '1',
                strided_decode_enabled=os.getenv('HCU_QWEN4_FP8_GDN_STRIDED', '0') == '1',
                gdn_nozero_enabled=os.getenv('HCU_QWEN4_FP8_GDN_NOZERO', '0') == '1',
                gdn_nozero_scope='M3/M4 single sequence, FP32 state, sigmoid gate; padded tail cleared in norm',
                scope='Eager and capture calls; graph replay does not execute Python',
                layers=[dict(key=k, **v) for k, v in _stats.items()])


def _register_compile_boundary():
    from vllm.config import get_current_vllm_config_or_none
    config = get_current_vllm_config_or_none()
    if config is None:
        return
    compilation = config.compilation_config
    if compilation.splitting_ops is None:
        if not config.model_config.enforce_eager:
            raise RuntimeError("FP8 QKV convolution requires initialized attention splitting ops")
        return
    name = "vllm::hcu_qwen4_fp8_qkv_conv_core_out"
    if name not in compilation.splitting_ops:
        compilation.splitting_ops = [*compilation.splitting_ops, name]
    _compile_boundaries.append({"splitting_ops": list(compilation.splitting_ops),
                                "cudagraph_mode": str(compilation.cudagraph_mode)})


def enable(module):
    if os.getenv('HCU_QWEN4_FP8_QKV_CONV', '0') != '1':
        return
    _register_compile_boundary()
    from .low_latency_fp8 import Qwen4DecodeFp8Kernel
    count = 0
    for layer in module.modules():
        qkv = getattr(layer, 'in_proj_qkvz', None)
        kernel = getattr(getattr(qkv, 'scheme', None), 'fp8_linear', None)
        if type(kernel) is not Qwen4DecodeFp8Kernel:
            continue
        if hasattr(layer, '_hcu_original_fp8_qkv_conv_forward_cuda'):
            continue
        if not (layer.tp_size == 1 and layer.num_v_heads == 32
                and layer.num_k_heads == 16 and layer.head_v_dim == 128
                and layer.head_k_dim == 128 and not layer.gqa_interleaved_layout
                and layer.conv1d.bias is None
                and layer.conv1d.weight.shape == (8192, 1, 4)
                # Installation precedes weight post-processing/transposition.
                # The runtime guard still requires the supported K,N layout.
                and tuple(qkv.weight.shape) in ((12288, 2048), (2048, 12288))):
            continue
        key = layer.prefix
        if key in _layers and _layers[key] is not layer:
            raise RuntimeError(f'Duplicate Qwen4 FP8 GDN layer prefix: {key}')
        _layers[key] = layer
        _stats[key] = dict(name=layer.prefix, selected_eager_or_capture_calls=0,
                           fallback_eager_or_capture_calls=0,
                           selected_m={'2': 0, '3': 0, '4': 0},
                           strided_selected_m={},
                           gdn_nozero_selected_m={'3': 0, '4': 0})
        if os.getenv('HCU_QWEN4_GDN_FUSED_MULTI_REQUEST', '0') != '1':
            layer._hcu_original_can_use_fused_gdn_mtp_decode = layer._can_use_fused_gdn_mtp_decode
            def single_request_fused_decode(self, metadata):
                return (metadata.num_spec_decodes == 1
                        and self._hcu_original_can_use_fused_gdn_mtp_decode(metadata))
            layer._can_use_fused_gdn_mtp_decode = MethodType(single_request_fused_decode, layer)
        layer._hcu_original_fp8_qkv_conv_forward_cuda = layer.forward_cuda
        layer._hcu_fp8_qkv_conv_key = key

        def forward(self, hidden_states, qkvz_input=None):
            if not (qkvz_input is None and self.enable_fused_gdn_spec_decode
                    and hidden_states.dtype == torch.bfloat16
                    and self.norm.weight.dtype in (torch.bfloat16, torch.float32)):
                if qkvz_input is None:
                    return self._hcu_original_fp8_qkv_conv_forward_cuda(hidden_states)
                return self._hcu_original_fp8_qkv_conv_forward_cuda(hidden_states, qkvz_input)
            # Native attention and following graph segments share this address.
            core = hidden_states.new_zeros((hidden_states.shape[0], 32, 128))
            torch.ops.vllm.hcu_qwen4_fp8_qkv_conv_core_out(
                hidden_states, core, self._hcu_fp8_qkv_conv_key)
            return self.out_proj(core.flatten(-2))[0]

        layer.forward_cuda = MethodType(forward, layer)
        count += 1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info(
        'Enabled Qwen4 FP8 QKV convolution fusion on %d GDN layers', count)
