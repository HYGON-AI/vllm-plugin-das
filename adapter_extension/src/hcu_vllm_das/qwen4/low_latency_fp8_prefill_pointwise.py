# SPDX-License-Identifier: Apache-2.0
"""Exact bounded prefill pointwise kernels; original decode paths remain native.

MoE FP8 quantization retains the installed quantizer's direct-division
rounding. HC gate mix retains the original four-stream accumulation order.
Only Python call counts are retained; no GPU tensors are cached.
"""
import os
import torch
from vllm.triton_utils import triton, tl
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_fp8_hc_pointwise_refinements import hc_gate_linear

_native_fp8_quantize = None
_quant_calls = {}
_hc_calls = {}
_hc_refined_calls = {}

@triton.jit(do_not_specialize=["M"])
def _quant(X,Q,S,STRIDE:tl.constexpr,M,K:tl.constexpr,B:tl.constexpr,
           R:tl.constexpr,SCALE_RN:tl.constexpr,INV_MODE:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    col=tl.arange(0,B)
    value=tl.load(X+rows[:,None]*STRIDE+col[None,:],(rows[:,None]<M)&(col[None,:]<K),other=0).to(tl.float32)
    maximum=tl.max(tl.abs(value),1)
    if SCALE_RN:scale=tl.div_rn(maximum,448.0)
    else:scale=maximum*(1.0/448.0)
    scale=tl.maximum(scale,1.0/(448.0*512.0))
    if INV_MODE==0:quant=value*tl.div_rn(1.0,scale[:,None])
    elif INV_MODE==1:quant=value*(1.0/scale[:,None])
    elif INV_MODE==2:quant=tl.div_rn(value,scale[:,None])
    else:quant=value/scale[:,None]
    quant=tl.minimum(tl.maximum(quant,-448.0),448.0)
    tl.store(Q+rows[:,None]*K+col[None,:],quant,(rows[:,None]<M)&(col[None,:]<K))
    tl.store(S+rows,scale,rows<M)

@triton.jit(do_not_specialize=["M"])
def _gate_mix_rows(X,G,Y,SX:tl.constexpr,SG:tl.constexpr,SY:tl.constexpr,
    M,R:tl.constexpr,B:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    cols=tl.program_id(1)*B+tl.arange(0,B)
    acc=tl.zeros((R,B),tl.float32)
    for stream in tl.static_range(4):
        offsets=stream*2048+cols
        gate=tl.load(G+rows[:,None]*SG+offsets[None,:],(rows[:,None]<M)&(cols[None,:]<2048),other=0.0).to(tl.float32)
        value=tl.load(X+rows[:,None]*SX+offsets[None,:],(rows[:,None]<M)&(cols[None,:]<2048),other=0.0).to(tl.float32)
        acc+=tl.sigmoid(gate)*value
    acc/=4
    tl.store(Y+rows[:,None]*SY+cols[None,:],acc,(rows[:,None]<M)&(cols[None,:]<2048))


def _quantize_prefill(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The existing opaque caller guarantees dynamic per-token/no-block scales.
    if os.getenv('HCU_QWEN4_FP8_PREFILL_NATIVE_QUANT_V2', '0') == '1':
        from .low_latency_fp8_quant_v2 import try_native_quant
        prefill_v2 = try_native_quant(x, per_act_token=True)
        if prefill_v2 is not None:
            return prefill_v2
    m, k = x.shape
    supported = ((k == 2048 and 4096 <= m <= 8192)
                 or (k == 512 and 8192 <= m <= 65536))
    if (supported and x.dtype == torch.bfloat16 and x.is_cuda
            and x.stride(1) == 1
            and os.getenv("HCU_QWEN4_FP8_PREFILL_QUANT", "1") == "1"):
        rows = 8 if k == 512 else 4
        q = x.new_empty((m, k), dtype=torch.float8_e4m3fn)
        scale = x.new_empty((m, 1), dtype=torch.float32)
        _quant[(triton.cdiv(m, rows),)](
            x, q, scale, x.stride(0), m, k, triton.next_power_of_2(k),
            rows, True, 2, num_warps=4, num_stages=1,
        )
        key = f"{k}:{m}"
        _quant_calls[key] = _quant_calls.get(key, 0) + 1
        return q, scale
    assert _native_fp8_quantize is not None
    return _native_fp8_quantize(x, None, True, None, False)


def audit_quant_v2():
    from .low_latency_fp8_quant_v2 import audit
    return audit()


def _fake_quantize(x: torch.Tensor):
    return (x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((x.shape[0], 1), dtype=torch.float32))


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_prefill_quant_v1",
    op_func=_quantize_prefill, fake_impl=_fake_quantize,
)


@triton.jit
def _hc_mixed_gate_linear(X,G,Y,SX:tl.constexpr,SG:tl.constexpr,M:tl.constexpr,B:tl.constexpr):
    linear=tl.program_id(0)*B+tl.arange(0,B)
    rows=linear//2048
    cols=linear%2048
    acc=tl.zeros((B,),tl.float32)
    for stream in tl.static_range(4):
        offsets=stream*2048+cols
        gate=tl.load(G+rows*SG+offsets,rows<M,other=0).to(tl.float32)
        value=tl.load(X+rows*SX+offsets,rows<M,other=0).to(tl.float32)
        acc+=tl.sigmoid(gate)*value
    tl.store(Y+linear,acc*0.25,rows<M)

def _hc_mix_prefill(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (x.ndim == 2 and x.shape == gate.shape and x.shape[1] == 8192
            and (4096 <= x.shape[0] <= 8192
                 or (x.shape[0] in (8397, 16384)
                     and os.getenv('HCU_QWEN4_FP8_PREFILL_HC_MIX_LARGE', '0') == '1'))
            and x.dtype == gate.dtype == torch.bfloat16
            and x.is_cuda and x.device == gate.device
            and x.stride(1) == gate.stride(1) == 1
            and os.getenv("HCU_QWEN4_FP8_PREFILL_HC_MIX", "1") == "1"):
        m = x.shape[0]
        out = x.new_empty((m, 2048))
        if (m == 8192 and os.getenv(
                "HCU_QWEN4_FP8_PREFILL_HC_GATE_LINEAR8192", "0") == "1"):
            hc_gate_linear[(m,)](
                x, gate, out, x.stride(0), gate.stride(0), m,
                num_warps=4, num_stages=1,
            )
            _hc_refined_calls[str(m)] = _hc_refined_calls.get(str(m), 0) + 1
        elif m > 8192:
            _hc_mixed_gate_linear[(m,)](
                x, gate, out, x.stride(0), gate.stride(0), m, 2048,
                num_warps=4, num_stages=1,
            )
        else:
            _gate_mix_rows[(triton.cdiv(m, 8), 2)](
                x, gate, out, x.stride(0), gate.stride(0), out.stride(0),
                m, 8, 1024, num_warps=4, num_stages=1,
            )
        key = str(m)
        _hc_calls[key] = _hc_calls.get(key, 0) + 1
        return out
    from vllm.models.qwen4_exp.amd.ops.hc import _hc_gate_mix
    return _hc_gate_mix(x, gate, 4)


def _fake_hc_mix(x: torch.Tensor, gate: torch.Tensor):
    return x.new_empty((x.shape[0], x.shape[1] // 4))


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_prefill_hc_mix_v1",
    op_func=_hc_mix_prefill, fake_impl=_fake_hc_mix,
)


def hc_gate_mix(x, gate):
    return torch.ops.vllm.hcu_qwen4_fp8_prefill_hc_mix_v1(x, gate)


def enable_moe_quantization():
    # The caller has already checked the Qwen4 FP8/TP1/gfx938 context.
    from vllm.model_executor.layers.fused_moe import utils
    global _native_fp8_quantize
    if getattr(utils._fp8_quantize, "_hcu_qwen4_prefill_quant", False):
        return
    _native_fp8_quantize = utils._fp8_quantize

    def quantize(A, A_scale, per_act_token, block_shape=None,
                 is_scale_transposed=False):
        if (A_scale is None and per_act_token and block_shape is None
                and not is_scale_transposed and A.ndim == 2
                and A.dtype == torch.bfloat16 and A.is_cuda):
            # Row-dependent dispatch stays inside the opaque operation.
            return torch.ops.vllm.hcu_qwen4_fp8_prefill_quant_v1(A)
        return _native_fp8_quantize(
            A, A_scale, per_act_token, block_shape, is_scale_transposed,
        )

    quantize._hcu_qwen4_prefill_quant = True
    utils._fp8_quantize = quantize


def audit():
    return dict(
        quant_enabled=os.getenv("HCU_QWEN4_FP8_PREFILL_QUANT", "1") == "1",
        hc_enabled=os.getenv("HCU_QWEN4_FP8_PREFILL_HC_MIX", "1") == "1",
        quant_calls=dict(_quant_calls), hc_calls=dict(_hc_calls),
        hc_large_enabled=os.getenv("HCU_QWEN4_FP8_PREFILL_HC_MIX_LARGE", "0") == "1",
        hc_large_supported_rows=[8397, 16384],
        scope="Python dispatch calls; no GPU tensor retention",
        decode_native=True,
        hc_gate_linear8192_enabled=os.getenv("HCU_QWEN4_FP8_PREFILL_HC_GATE_LINEAR8192", "0") == "1",
        hc_gate_linear8192_calls=dict(_hc_refined_calls),
    )
