# SPDX-License-Identifier: Apache-2.0
"""Qwen4 shared-expert compiled-SiLU and dense INT8 quantization contract."""
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def shared_silu_quant_kernel(X,Q,S,A,SX:tl.constexpr,DEBUG:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,512)
    gate=tl.load(X+row*SX+col).to(tl.float32)
    up=tl.load(X+row*SX+512+col).to(tl.float32)
    # Core's compiled shared activation keeps SiLU in FP32 through multiply.
    activated=((gate/(1.0+libdevice.exp(-gate)))*up).to(tl.bfloat16).to(tl.float32)
    amax=tl.max(tl.abs(activated),axis=0)
    # Dense scaled_int8_quant uses round-to-even and scale=0 for an all-zero
    # row. Routed experts use a different quantizer; do not reuse that rule.
    inv=tl.where(amax==0.0,0.0,tl.div_rn(127.0,amax))
    scaled=activated*inv
    rounded=tl.inline_asm_elementwise(
        'v_rndne_f32 $0, $1',constraints='=v,v',args=[scaled],
        dtype=tl.float32,is_pure=True,pack=1,
    )
    q=tl.minimum(tl.maximum(rounded,-128.0),127.0).to(tl.int8)
    tl.store(Q+row*512+col,q)
    tl.store(S+row,tl.div_rn(amax,127.0))
    if DEBUG:tl.store(A+row*512+col,activated)


def shared_silu_quant(x,*,debug=False):
    if x.ndim!=2 or x.shape[1]!=1024 or x.dtype!=torch.bfloat16 or not x.is_cuda or x.stride(1)!=1:
        raise ValueError('Unsupported shared-expert activation')
    q=torch.empty((x.shape[0],512),device=x.device,dtype=torch.int8)
    s=torch.empty((x.shape[0],1),device=x.device,dtype=torch.float32)
    a=x.new_empty((x.shape[0],512)) if debug else q
    shared_silu_quant_kernel[(x.shape[0],)](x,q,s,a,x.stride(0),debug,num_warps=2)
    return (q,s,a) if debug else (q,s)


from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation, as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_w8a8 import Qwen4DecodeInt8Kernel


def _fake(x):
    return (
        torch.empty((x.shape[0],512),device=x.device,dtype=torch.int8),
        torch.empty((x.shape[0],1),device=x.device,dtype=torch.float32),
    )


def _op(x:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    return shared_silu_quant(x)


direct_register_custom_op('hcu_qwen4_shared_silu_quant',_op,fake_impl=_fake)


class Qwen4SharedDownKernel(Qwen4DecodeInt8Kernel):
    def apply_weights(self,layer,x,bias=None):
        activation=as_quantized_activation(x,kInt8DynamicTokenSym)
        if activation is None:return super().apply_weights(layer,x,bias)
        w,ws,ins,izp,azp=self._get_layer_params(layer)
        q,s=activation.data,activation.scale
        m=q.shape[0]
        if not (
            bias is None and ins is None and izp is None and azp is None
            and q.ndim==2 and q.shape==(m,512) and q.dtype==torch.int8 and q.is_cuda and q.is_contiguous()
            and s.shape==(m,1) and s.dtype==torch.float32 and s.is_contiguous()
            and activation.orig_dtype==torch.bfloat16 and tuple(activation.orig_shape)==(m,512)
            and w.shape==(512,2048) and w.dtype==torch.int8 and w.stride()==(1,512)
            and ws.shape==(2048,1) and ws.dtype==torch.float32 and ws.is_contiguous()
            and q.device==s.device==w.device==ws.device
        ):raise ValueError('Unsupported prequantized Qwen4 shared-down input')
        return torch.ops.vllm.hcu_qwen4_int8_small_mm(q,w,s,ws,activation.orig_dtype)


def enable_qwen4_shared_fusion(module):
    from types import MethodType
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.models.qwen3_next import Qwen3NextMLP
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8
    from hcu_vllm_das.slimquant import SlimQuantW8A8Config
    context=get_current_vllm_config_or_none()
    if os.getenv('HCU_QWEN4_SHARED_ACT_QUANT','1')!='1' or envs.VLLM_BATCH_INVARIANT:return
    if context is None or not isinstance(context.quant_config,SlimQuantW8A8Config) or context.lora_config is not None:return
    if 'Qwen4ExpForConditionalGeneration' not in (getattr(context.model_config.hf_config,'architectures',None) or []):return
    if torch.cuda.get_device_properties(0).gcnArchName.split(':',1)[0]!='gfx938':return
    parallel=context.parallel_config
    if parallel.tensor_parallel_size!=1 or parallel.data_parallel_size!=1 or parallel.enable_expert_parallel:return

    def forward(mlp,x):
        gate_up,_=mlp.gate_up_proj(x)
        q,s=torch.ops.vllm.hcu_qwen4_shared_silu_quant(gate_up)
        if os.getenv('HCU_QWEN4_SHARED_DOWN_GATE','1')=='1' and getattr(mlp,'_hcu_shared_gate_compatible',False):
            w,ws,_,_,_=mlp.down_proj.scheme.kernel._get_layer_params(mlp.down_proj)
            return torch.ops.vllm.hcu_qwen4_shared_down_gate(q,s,w,ws,x,mlp.expert_gate.weight)
        activation=QuantizedActivation(q,s,gate_up.dtype,torch.Size((gate_up.shape[0],512)),kInt8DynamicTokenSym)
        out,_=mlp.down_proj(activation)
        if mlp.expert_gate is not None:
            out=torch.nn.functional.sigmoid(mlp.expert_gate(x)[0])*out
        return out

    count=0
    for mlp in module.modules():
        if type(mlp) is not Qwen3NextMLP or hasattr(mlp,'_hcu_original_shared_forward'):continue
        up,down=mlp.gate_up_proj,mlp.down_proj
        if not (type(mlp.act_fn) is SiluAndMul and mlp.expert_gate is not None
                and up.tp_size==down.tp_size==1 and down.input_is_parallel
                and not down.requires_unquantized_input
                and type(getattr(up,'scheme',None)) is CompressedTensorsW8A8Int8
                and type(getattr(down,'scheme',None)) is CompressedTensorsW8A8Int8
                and type(up.scheme.kernel) is Qwen4DecodeInt8Kernel
                and type(down.scheme.kernel) is Qwen4DecodeInt8Kernel):continue
        # The model hook runs in __init__, before Core transposes the loaded
        # INT8 weights. Select by construction-time policy; the consumer checks
        # the final tensor ABI on every prequantized invocation.
        if not (up.input_size==2048 and up.output_size==1024
                and down.input_size==512 and down.output_size==2048
                and up.scheme.kernel.config.input_symmetric
                and down.scheme.kernel.config.input_symmetric
                and not up.scheme.kernel.config.is_static_input_scheme
                and not down.scheme.kernel.config.is_static_input_scheme
                and up.scheme.kernel.config.is_channelwise
                and down.scheme.kernel.config.is_channelwise
                and up.bias is None and down.bias is None):continue
        kernel=down.scheme.kernel
        down.scheme.kernel=Qwen4SharedDownKernel(kernel.config,kernel.layer_param_names)
        down._input_quant_key=kInt8DynamicTokenSym
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        mlp._hcu_shared_gate_compatible=(
            type(mlp.expert_gate.quant_method) is UnquantizedLinearMethod
            and mlp.expert_gate.input_size==2048 and mlp.expert_gate.output_size==1
            and mlp.expert_gate.bias is None
        )
        if os.getenv('HCU_QWEN4_SHARED_DOWN_GATE','1')=='1':
            from . import low_latency_shared_down_gate
        mlp._hcu_original_shared_forward=mlp.forward
        mlp.forward=MethodType(forward,mlp)
        count+=1
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info('Enabled Qwen4 shared SiLU/dense INT8 quant fusion on %d MLPs',count)
