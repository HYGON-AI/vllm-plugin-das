# SPDX-License-Identifier: Apache-2.0
"""Opt-in exact HC prefill traversal; process the four streams of each row together."""
import os
import torch
import triton
import triton.language as tl
from vllm.models.qwen4_exp.amd.ops.hc import (
    _hc_combine_norm as _native_combine_norm,
    _hc_combine_norm_fake as _native_combine_norm_fake,
)
from vllm.utils.torch_utils import direct_register_custom_op
from .low_latency_fp8_hc_pointwise_refinements import hc_scalar_injection_norm

@triton.jit
def _ordered_combine_norm(block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr, stride_block, stride_res, stride_inj, stride_out, stride_y, HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr, launch_pdl: tl.constexpr) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    pid = tl.program_id(0)
    row = pid // HC
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
    out = out.to(tl.float32)
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)

_scalar_selected_rows = {}
_selected_rows = {}
_fallback_rows = {}


def _combine_norm(residual: torch.Tensor, block_output: torch.Tensor,
                  injection_logits: torch.Tensor, norm_weight: torch.Tensor,
                  eps: float, hc_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    m = residual.shape[0]
    tensors = (residual, block_output, injection_logits, norm_weight)
    supported = (
        os.getenv("HCU_QWEN4_FP8_HC_PREFILL_NORM_ORDER", "0") == "1"
        and residual.ndim == 2 and residual.shape[1] == 8192
        and (512 < m <= 8192
             or (m in (12864, 14512, 16384)
                 and os.getenv('HCU_QWEN4_FP8_LARGE_PREFILL', '0') == '1')
             or (m in (8397, 12864, 14512, 16384)
                 and os.getenv('HCU_QWEN4_FP8_HC_PREFILL_NORM_LARGE', '0') == '1'))
        and hc_count == 4
        and block_output.shape == (m, 2048)
        and injection_logits.shape == (m, 4)
        and norm_weight.numel() in (2048, 8192) and norm_weight.is_contiguous()
        and all(t.dtype == torch.bfloat16 and t.device == residual.device for t in tensors)
        and residual.is_cuda
        and all(t.stride(-1) == 1 for t in tensors[:3])
    )
    if not supported:
        _fallback_rows[str(m)] = _fallback_rows.get(str(m), 0) + 1
        return _native_combine_norm(residual, block_output, injection_logits,
                                    norm_weight, eps, hc_count)
    out = residual.new_empty(residual.shape)
    normalized = residual.new_empty(residual.shape)
    if (m in (8192, 8397, 16384)
            and os.getenv("HCU_QWEN4_FP8_HC_PREFILL_NORM_SCALAR", "0") == "1"):
        hc_scalar_injection_norm[(m * 4,)](
            block_output, residual, injection_logits, norm_weight, out, normalized,
            block_output.stride(0), residual.stride(0), injection_logits.stride(0),
            out.stride(0), normalized.stride(0), norm_weight.numel() == 2048,
            eps, num_warps=4,
        )
        _scalar_selected_rows[str(m)] = _scalar_selected_rows.get(str(m), 0) + 1
    else:
        _ordered_combine_norm[(m * 4,)](
            block_output, residual, injection_logits, norm_weight, out, normalized,
            block_output.stride(0), residual.stride(0), injection_logits.stride(0),
            out.stride(0), normalized.stride(0), 2048, 4,
            norm_weight.numel() == 2048, eps, 512, False, num_warps=4,
        )
    _selected_rows[str(m)] = _selected_rows.get(str(m), 0) + 1
    return out, normalized


direct_register_custom_op(
    op_name="hcu_qwen4_fp8_hc_prefill_combine_norm",
    op_func=_combine_norm, fake_impl=_native_combine_norm_fake,
)


def hc_combine_norm(residual: torch.Tensor, block_output: torch.Tensor,
                    injection_logits: torch.Tensor, norm_weight: torch.Tensor,
                    eps: float, hc_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.hcu_qwen4_fp8_hc_prefill_combine_norm(
        residual, block_output, injection_logits, norm_weight, eps, hc_count,
    )


def audit():
    return dict(enabled=os.getenv("HCU_QWEN4_FP8_HC_PREFILL_NORM_ORDER", "0") == "1",
                calls=dict(_selected_rows), fallback_rows=dict(_fallback_rows),
                large_enabled=os.getenv('HCU_QWEN4_FP8_LARGE_PREFILL', '0') == '1',
                large_supported_rows=[12864, 14512, 16384],
                norm_large_enabled=os.getenv('HCU_QWEN4_FP8_HC_PREFILL_NORM_LARGE', '0') == '1',
                norm_large_supported_rows=[8397, 12864, 14512, 16384],
                row_group=1, num_warps=4, native_decode=True,
                persistent_request_cache_bytes=0,
                scalar_enabled=os.getenv("HCU_QWEN4_FP8_HC_PREFILL_NORM_SCALAR", "0") == "1",
                scalar_supported_rows=[8192, 8397, 16384],
                scalar_calls=dict(_scalar_selected_rows))
