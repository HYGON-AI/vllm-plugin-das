# SPDX-License-Identifier: Apache-2.0
"""Small Qwen4 FP8 pointwise fusions preserving native BF16 boundaries."""
from vllm.utils.torch_utils import direct_register_custom_op
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gate_mul(X,G,O,N:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);col=tl.program_id(1)*B+tl.arange(0,B)
    g=tl.load(G+row).to(tl.float32)
    sigmoid=tl.div_rn(1.0,1.0+libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
    x=tl.load(X+row*N+col,col<N,other=0.0).to(tl.float32)
    tl.store(O+row*N+col,x*sigmoid,col<N)


def shared_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (x.ndim == 2 and 1 <= x.shape[0] <= 4 and x.shape[1] == 2048
        and gate.shape == (x.shape[0], 1) and x.is_cuda
        and x.dtype == gate.dtype == torch.bfloat16 and gate.device == x.device
        and x.is_contiguous() and gate.is_contiguous()):
        out = torch.empty_like(x)
        _gate_mul[(x.shape[0], 8)](
            x, gate, out, 2048, 256, num_warps=4, enable_fp_fusion=False)
        return out
    return torch.sigmoid(gate) * x


def _fake_shared_gate(x, gate):
    return torch.empty_like(x * gate)


direct_register_custom_op(
    'hcu_qwen4_fp8_shared_gate', shared_gate_mul, fake_impl=_fake_shared_gate)


@triton.jit
def _act_quant(X,Q,S):
    row=tl.program_id(0);col=tl.arange(0,512)
    gate=tl.load(X+row*1024+col).to(tl.float32)
    up=tl.load(X+row*1024+512+col).to(tl.float32)
    silu=tl.div_rn(gate,1.0+libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    activated=(silu*up).to(tl.bfloat16).to(tl.float32)
    maximum=tl.max(tl.abs(activated),0)
    scale=tl.maximum(tl.div_rn(maximum,448.0),4.359654017857143e-06)
    value=tl.div_rn(activated,scale)
    value=tl.minimum(tl.maximum(value,-448.0),448.0)
    tl.store(Q+row*512+col,value);tl.store(S+row,scale)


def moe_act_quant(x):
    if (x.ndim == 2 and x.shape[0] in (8, 16, 24, 32) and x.shape[1] == 1024
        and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
        q = torch.empty((x.shape[0], 512), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
        _act_quant[(x.shape[0],)](x, q, scale, num_warps=4, enable_fp_fusion=False)
        return q, scale
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    from vllm.platforms import current_platform
    activated = x.new_empty((x.shape[0], x.shape[1] // 2))
    torch.ops._C.silu_and_mul(activated, x)
    return moe_kernel_quantize_input(activated, None, current_platform.fp8_dtype(), True, None)
