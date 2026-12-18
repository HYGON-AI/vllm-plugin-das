# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 BF16 HC large-prefill launch profiles.

Retain the existing BF16 combine boundary, two-axis RMS reduction and stream
sum order. No scratch or cross-call cache. Decode/unsupported layouts fall
back to the original registered-op kernels.
"""
import os
from collections import Counter
import torch
import triton
import triton.language as tl

@triton.jit
def hc_combine_norm_all_streams(block,res,inj,w,out,y,SB:tl.constexpr,SR:tl.constexpr,SI:tl.constexpr,SO:tl.constexpr,SY:tl.constexpr,W_SHARED:tl.constexpr,EPS:tl.constexpr):
 row=tl.program_id(0)
 stream=tl.arange(0,4)
 tile=tl.arange(0,4)
 inner=tile[:,None]*512+tl.arange(0,512)[None,:]
 offsets=stream[:,None,None]*2048+inner[None,:,:]
 residual=tl.load(res+row*SR+offsets).to(tl.float32)
 injection=tl.load(inj+row*SI+stream).to(tl.float32)
 injection=2.0*tl.sigmoid(injection/4)
 value=tl.load(block+row*SB+inner).to(tl.float32)
 combined=(residual+value[None,:,:]*injection[:,None,None]).to(out.dtype.element_ty)
 tl.store(out+row*SO+offsets,combined)
 combined=combined.to(tl.float32)
 square=tl.sum(tl.sum(combined*combined,axis=2),axis=1)
 rrms=tl.rsqrt(square/2048+EPS)
 weight=tl.load(w+(inner[None,:,:] if W_SHARED else offsets)).to(tl.float32)
 normalized=combined*rrms[:,None,None]
 normalized+=normalized*weight
 tl.store(y+row*SY+offsets,normalized)


_counts = Counter()
_profiles = Counter()


def _record(kind, rows):
    _counts[kind] += 1
    if (kind, rows) in _profiles or len(_profiles) < 64:
        _profiles[(kind, rows)] += 1


class CombineNormLaunch:
    def __init__(self, original):
        self.original = original

    def __getitem__(self, grid):
        def launch(block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
                   stride_block, stride_res, stride_inj, stride_out, stride_y,
                   HC_DIM, HC, W_SHARED, EPS, BLOCK_SIZE, launch_pdl, **options):
            rows = res_ptr.shape[0]
            supported = (
                rows >= 1024 and HC_DIM == 2048 and HC == 4 and not launch_pdl
                and res_ptr.shape == out_ptr.shape == y_ptr.shape == (rows, 8192)
                and block_ptr.shape == (rows, 2048) and inj_ptr.shape == (rows, 4)
                and w_ptr.is_contiguous() and w_ptr.numel() == (2048 if W_SHARED else 8192)
                and all(t.dtype == torch.bfloat16 and t.is_cuda and t.device == res_ptr.device
                        for t in (block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr))
                and all(t.stride(1) == 1 for t in
                        (block_ptr, res_ptr, inj_ptr, out_ptr, y_ptr))
                and BLOCK_SIZE == 512
            )
            if not supported:
                _record('norm_fallback', rows)
                return self.original[grid](
                    block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
                    stride_block, stride_res, stride_inj, stride_out, stride_y,
                    HC_DIM, HC, W_SHARED, EPS, BLOCK_SIZE, launch_pdl, **options)
            _record('norm_all_streams', rows)
            return hc_combine_norm_all_streams[(rows,)](
                block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
                stride_block, stride_res, stride_inj, stride_out, stride_y,
                W_SHARED, EPS, num_warps=16, num_stages=1,
            )
        return launch


class GateMixLaunch:
    def __init__(self, original):
        self.original = original

    def __getitem__(self, grid):
        def launch(x_ptr, g_ptr, y_ptr, stride_x, stride_g, stride_y,
                   DIM, HC, BLOCK_SIZE, launch_pdl, **options):
            rows = x_ptr.shape[0]
            supported = (
                rows >= 1024 and DIM == 8192 and HC == 4 and not launch_pdl
                and x_ptr.shape == g_ptr.shape == (rows, 8192)
                and y_ptr.shape == (rows, 2048)
                and all(t.dtype == torch.bfloat16 and t.is_cuda and t.device == x_ptr.device
                        and t.stride(1) == 1 for t in (x_ptr, g_ptr, y_ptr))
                and BLOCK_SIZE == 512
            )
            if not supported:
                _record('gate_fallback', rows)
                return self.original[grid](x_ptr, g_ptr, y_ptr, stride_x, stride_g,
                    stride_y, DIM, HC, BLOCK_SIZE, launch_pdl, **options)
            _record('gate_wide', rows)
            options.update(num_warps=4, num_stages=1)
            return self.original[(rows, 1)](
                x_ptr, g_ptr, y_ptr, stride_x, stride_g, stride_y,
                DIM, HC, 2048, launch_pdl, **options)
        return launch


def audit():
    return dict(counts=dict(_counts), profiles=[dict(kind=k[0], rows=k[1], calls=v)
                for k, v in _profiles.items()], scope='Eager/capture Python calls; graph replay excludes counters')


def enable_hc_prefill(module, dtype):
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from vllm.models.qwen4_exp.amd.ops import hc
    from .ct_w4a8 import Qwen4CTW4A8Config
    if (os.getenv('HCU_QWEN4_GFX936_HC_PREFILL', '0') != '1'
            or dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(':', 1)[0] != 'gfx936'):
        return
    config = get_current_vllm_config_or_none()
    if (config is None or type(config.quant_config) is not Qwen4CTW4A8Config
            or config.lora_config is not None
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.enable_expert_parallel
            or 'Qwen4ExpForConditionalGeneration' not in
                (getattr(config.model_config.hf_config, 'architectures', None) or [])):
        return
    if isinstance(hc._hc_combine_norm_kernel, CombineNormLaunch):
        return
    hc._hc_combine_norm_kernel = CombineNormLaunch(hc._hc_combine_norm_kernel)
    hc._hc_gate_mix_kernel = GateMixLaunch(hc._hc_gate_mix_kernel)
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info(
        'Enabled opt-in gfx936 BF16 HC prefill profiles: all-stream combine-norm / wide gate-mix; rows>=1024')
