# SPDX-License-Identifier: MIT
"""Fast inputs for the installed compressed-tensors Triton FP8 path only."""
import torch
import os
_D78=os.getenv("D78_FP8")=="1"
from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonFP8ScaledMMLinearKernel
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym
from .token8 import outputs, gateq, normq
from .tuned8 import GATE, NORM_OK, MATMUL
from .hy41_ops import _observe

@torch.library.custom_op("hy41_dp8::gate_token",mutates_args=(),device_types="cuda")
def gate_token(x:torch.Tensor,g:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    _observe('gate_token')
    return gateq(x,g,GATE[x.shape[-1]])

@gate_token.register_fake
def _(x,g):
    return outputs(x)

@torch.library.custom_op("hy41_dp8::norm_token",mutates_args=(),device_types="cuda")
def norm_token(x:torch.Tensor,w:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    _observe('norm_token')
    return normq(x,w,eps)

@norm_token.register_fake
def _(x,w,eps):
    return (torch.empty_like(x,memory_format=torch.contiguous_format),*outputs(x))

def qual(proj):
    scheme=getattr(proj,'scheme',None)
    impl=getattr(scheme,'fp8_linear',None)
    if type(impl) is not TritonFP8ScaledMMLinearKernel:
        return False
    quant=impl.quant_fp8
    name=getattr(getattr(quant,'_forward_method',None),'__name__','')
    if not (name=='forward_native' and not quant.static and not quant.is_group_quant
            and quant.use_per_token_if_dynamic and quant.num_token_padding is None
            and impl.config.activation_quant_key==kFp8DynamicTokenSym
            and impl.fp8_dtype==torch.float8_e4m3fn and not getattr(proj,'requires_unquantized_input',False)
            and proj.bias is None and proj.return_bias and proj.tp_size==1):
        return False
    return True

def ready(proj,x,strided=False):
    return (x.is_cuda and x.ndim==2 and (x.is_contiguous() or (strided and x.stride(1)==1 and x.stride(0)>=x.shape[1])) and x.dtype==torch.bfloat16
            and x.device==proj.weight.device and proj.weight.dtype==torch.float8_e4m3fn
            and proj.weight.shape[0]==x.shape[1] and proj.weight_scale.dtype==torch.float32
            and getattr(proj,'input_scale',None) is None and getattr(proj,'input_scale_ub',None) is None
            and not torch.is_grad_enabled())

from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

@torch.library.custom_op("hy41_dp8::select_mm",mutates_args=(),device_types="cuda")
def select_mm(a:torch.Tensor,b:torch.Tensor,sa:torch.Tensor,sb:torch.Tensor)->torch.Tensor:
    key=(a.shape[0],a.shape[1],b.shape[1])
    if _D78 and key[1] in (1024,3072) and key[2] in (8192,16384):
        from .d78_native.runtime78 import maybe78
        from .d113_native.runtime113 import select113
        result=select113(a,b,sa,sb)
        if result is not None:return result
        from .d130_native.runtime130 import select130
        result=select130(a,b,sa,sb)
        if result is not None:return result
        result=maybe78(a,b,sa,sb)
        if result is not None:return result
    # 41 actual target checkpoint weights were swept for each selected M.
    # Runtime requires the exact same per-channel layout. Unchanged fallback
    # for every other matrix, including the unquantized layer and Q expansion.
    if (key in ((12, 8192, 3072), (12, 16384, 3072), (24, 8192, 3072), (24, 16384, 3072), (36, 8192, 3072), (36, 16384, 3072), (42, 8192, 3072), (42, 16384, 3072), (48, 8192, 3072), (48, 16384, 3072), (54, 8192, 3072), (54, 16384, 3072), (60, 8192, 3072), (60, 16384, 3072), (66, 8192, 3072), (66, 16384, 3072), (72, 8192, 3072), (72, 16384, 3072), (84, 8192, 3072), (84, 16384, 3072), (96, 8192, 3072), (96, 16384, 3072))
            and a.is_contiguous() and b.stride()==(1,a.shape[1])
            and a.dtype==b.dtype==torch.float8_e4m3fn and a.is_cuda
            and sa.dtype==sb.dtype==torch.float32 and sa.is_contiguous()
            and sb.is_contiguous() and sa.numel()==a.shape[0] and sb.numel()==b.shape[1]
            and a.device==b.device==sa.device==sb.device
            and torch.cuda.get_device_properties(a.device).gcnArchName.split(':')[0]=='gfx938'):
        from deepgemm.gemm import fp8_gemm
        r=torch.empty((a.shape[0],b.shape[1]),device=a.device,dtype=torch.bfloat16)
        fp8_gemm((a,sa.reshape(-1)),(b.T,sb.reshape(-1)),r)
        if torch.cuda.is_current_stream_capturing():
            _observe('DG24_OC_'+str(key[0])+'_'+str(key[1]))
        return r
    tile=MATMUL.get(key)
    if tile is not None and a.is_contiguous() and b.stride()==(1,a.shape[1]) and sa.is_contiguous() and sb.is_contiguous() and sb.numel()==b.shape[1]:
        _observe('channel_fp8_tiled_mm')
        return triton_scaled_mm(a,b,sa,sb,torch.bfloat16,None,*tile,False,False)
    return triton_scaled_mm(a,b,sa,sb,torch.bfloat16)

@select_mm.register_fake
def _(a,b,sa,sb):
    return torch.empty((a.shape[0],b.shape[1]),device=a.device,dtype=torch.bfloat16)

def apply(proj, data, scale):
    # Preserve the existing packed weights, scale order, BF16 output and GEMM kernel.
    kernel=proj.scheme.fp8_linear
    if MATMUL:
        return select_mm(data, proj.weight, scale, proj.weight_scale)
    return kernel.apply_scaled_mm(A=data,B=proj.weight,out_dtype=torch.bfloat16,As=scale,
            Bs=proj.weight_scale,bias=None,output_shape=[data.shape[0],proj.weight.shape[1]])

