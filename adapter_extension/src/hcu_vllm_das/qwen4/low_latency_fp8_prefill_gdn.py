# SPDX-License-Identifier: Apache-2.0
"""Bounded GDN prefill launch policy using the installed native kernel."""
import functools
import importlib
import os

import torch
from vllm.triton_utils import triton

_o_module = importlib.import_module(
    'vllm.third_party.flash_linear_attention.ops.chunk_o')
_native_o = _o_module.chunk_fwd_o
_calls = {}


def _native_bk():
    # Warmup on the original kernel establishes the model's reduction order.
    config = getattr(_o_module.chunk_fwd_kernel_o.fn, 'best_config', None)
    return (getattr(config, 'kwargs', {}).get('BK'),
            getattr(config, 'kwargs', {}).get('BV'),
            getattr(config, 'num_warps', None))


@functools.wraps(_native_o)
def prefill_output(q, k, v, h, g=None, scale=None, cu_seqlens=None,
                   chunk_indices=None, chunk_size=64, core_attn_out=None):
    bk, bv, warps = _native_bk()
    supported = (
        (bk, bv, warps) in ((32, 64, 4), (64, 64, 8))
        and
        q.ndim == k.ndim == v.ndim == 4
        and q.shape == k.shape and q.shape[0] == 1
        and 512 < q.shape[1] <= 8192 and q.shape[2:] == (16, 128)
        and v.shape == (1, q.shape[1], 32, 128)
        and q.dtype == k.dtype == v.dtype == h.dtype == torch.bfloat16
        and g is not None and g.shape == (1, q.shape[1], 32)
        and g.dtype == torch.float32 and chunk_size == 64
        and cu_seqlens is not None and cu_seqlens.ndim == 1
        and cu_seqlens.dtype in (torch.int32, torch.int64)
        and chunk_indices is not None and chunk_indices.ndim == 2
        and chunk_indices.shape[1] == 2
        and chunk_indices.dtype in (torch.int32, torch.int64)
        and h.shape == (1, chunk_indices.shape[0], 32, 128, 128)
        and q.is_cuda
        and all(x.device == q.device and x.is_contiguous() for x in
                (q, k, v, h, g, cu_seqlens, chunk_indices))
        and (core_attn_out is None or
             (core_attn_out.device == q.device
              and core_attn_out.dtype == torch.bfloat16
              and core_attn_out.is_contiguous()
              and core_attn_out.numel() >= v.numel()))
        and os.getenv('HCU_QWEN4_FP8_PREFILL_GDN_OUTPUT', '1') == '1'
    )
    if not supported:
        return _native_o(q, k, v, h, g, scale, cu_seqlens, chunk_indices,
                         chunk_size, core_attn_out)
    out = (torch.empty_like(v) if core_attn_out is None else
           core_attn_out[:v.numel()].view(*v.shape))
    if scale is None:
        scale = 128 ** -0.5
    # Preserve native K/V tiles and warp layout; tune pipeline stages only.
    kernel = _o_module.chunk_fwd_kernel_o.fn.fn
    kernel[(triton.cdiv(128, bv), chunk_indices.shape[0], 32)](
        q, k, v, h, g, out, cu_seqlens, chunk_indices, scale,
        T=q.shape[1], H=32, Hg=16, K=128, V=128, BT=64, BK=bk, BV=bv,
        USE_G=True, IS_VARLEN=True, num_warps=warps, num_stages=1,
    )
    key = f'{q.shape[1]}:{cu_seqlens.shape[0]-1}'
    _calls[key] = _calls.get(key, 0) + 1
    return out


def enable():
    # Core-only opt-in; called in the worker before warmup/graph capture.
    if os.getenv('HCU_QWEN4_GDN_OUTPUT_CORE', '0') == '1':
        from . import gdn_o_candidate_20261211 as core
        if not core.enable():
            raise RuntimeError('GDN output core requires the validated gfx938 worker')
        return True
    # Caller has established the Qwen4 FP8/gfx938 model context.
    chunk = importlib.import_module(
        'vllm.third_party.flash_linear_attention.ops.chunk')
    if getattr(chunk.chunk_fwd_o, '_hcu_qwen4_fp8_prefill_gdn', False):
        return
    prefill_output._hcu_qwen4_fp8_prefill_gdn = True
    chunk.chunk_fwd_o = prefill_output


def audit():
    if os.getenv('HCU_QWEN4_GDN_OUTPUT_CORE', '0') == '1':
        from . import gdn_o_candidate_20261211 as core
        chunk = importlib.import_module(
            'vllm.third_party.flash_linear_attention.ops.chunk')
        return dict(core.audit(),
                    enabled=chunk.chunk_fwd_o is core.prefill_output,
                    hook='ops.chunk.chunk_fwd_o', scope='output_only')
    return dict(
        enabled=os.getenv('HCU_QWEN4_FP8_PREFILL_GDN_OUTPUT', '1') == '1',
        calls=dict(_calls), kernel_policy=dict(native_layout=_native_bk(), num_stages=1),
        native_kernel_body=True, native_K_accumulation=True, native_V_and_warp_layout=True, runtime_T=True, decode_native=True,
        extra_persistent_gpu_bytes=0,
    )
