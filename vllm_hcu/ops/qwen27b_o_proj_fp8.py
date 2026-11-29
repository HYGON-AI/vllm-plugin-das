"""Fuse the producer and per-token dynamic FP8 quantization for O projection."""

import torch
import triton
import triton.language as tl

from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _gdn_o_quant(X, Z, W, Q, S, SX: tl.constexpr, SZ: tl.constexpr, EPS: tl.constexpr,
                 SIGMOID: tl.constexpr):
    row = tl.program_id(0)
    head = tl.arange(0, 64)
    dim = tl.arange(0, 128)
    col = head[:, None] * 128 + dim[None, :]
    active = head[:, None] < 48
    x = tl.load(X + row * SX + col, active, 0).to(tl.float32)
    z = tl.load(Z + row * SZ + col, active, 0).to(tl.float32)
    w = tl.load(W + dim).to(tl.float32)
    rms = tl.rsqrt(tl.sum(x*x, 1) / 128 + EPS)
    sigmoid = 1.0 / (1.0 + tl.exp(-z))
    act = sigmoid if SIGMOID else z * sigmoid
    out = (x * rms[:,None] * w[None,:] * act).to(tl.bfloat16).to(tl.float32)
    max_value = tl.max(tl.max(tl.abs(out), 1), 0)
    scale = tl.maximum(max_value / 448.0, 1.0 / (448.0 * 512.0))
    y = tl.minimum(tl.maximum(out / scale, -448.0), 448.0)
    tl.store(Q + row * 6144 + col, y, active)
    tl.store(S + row, scale)


@triton.jit
def _attn_o_quant(X, Z, Q, S, SX: tl.constexpr, SZ: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0,8192)
    active = col < 6144
    x = tl.load(X + row * SX + col, active, 0).to(tl.float32)
    z = tl.load(Z + row * SZ + col, active, 0).to(tl.float32)
    a = (1.0/(1.0+tl.exp(-z))).to(tl.bfloat16).to(tl.float32)
    out = (x*a).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(out)) / 448.0, 1.0 / (448.0 * 512.0))
    y = tl.minimum(tl.maximum(out / scale, -448.0), 448.0)
    tl.store(Q + row * 6144 + col, y, active)
    tl.store(S + row, scale)


def _gated_quant(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor | None,
    eps: float, activation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    q = torch.empty((rows,6144),dtype=torch.float8_e4m3fn,device=x.device)
    s = torch.empty((rows,1),dtype=torch.float32,device=x.device)
    if weight is None:
        _attn_o_quant[(rows,)](x,z,q,s,x.stride(0),z.stride(0),num_warps=16, enable_fp_fusion=False)
    else:
        _gdn_o_quant[(rows,)](x,z,weight,q,s,x.stride(0),z.stride(0),eps,activation=="sigmoid",
                              num_warps=8, enable_fp_fusion=False)
    return q,s


def _gated_quant_fake(
    x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor | None,
    eps: float, activation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format),
        torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    "qwen27b_output_gate_fp8", _gated_quant, mutates_args=[], fake_impl=_gated_quant_fake,
)
