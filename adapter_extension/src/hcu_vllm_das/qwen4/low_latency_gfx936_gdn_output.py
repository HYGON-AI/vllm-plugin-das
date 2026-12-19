# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 CT-W4A8 ChunkO launch geometry, installed kernel body unchanged.

Only the supported contiguous BF16 TP1 prefill layout is admitted. The native
per-key autotuned policy must be BK64/BV64/4warps/2stages; otherwise preserve
that native choice. No KV/state cache, scratch, copies, or host tensor reads.
"""
import importlib
import os
from collections import Counter

import torch
from vllm.triton_utils import triton

_counts = Counter()
_profiles = Counter()


def _record(kind, rows):
    _counts[kind] += 1
    key = (kind, rows)
    if key in _profiles or len(_profiles) < 64:
        _profiles[key] += 1


class ChunkOLaunch:
    def __init__(self, original):
        self.original = original
        self.raw_kernel = original
        self.autotuner = None
        while not isinstance(self.raw_kernel, triton.runtime.jit.JITFunction):
            if hasattr(self.raw_kernel, 'configs') and hasattr(self.raw_kernel, 'cache'):
                self.autotuner = self.raw_kernel
            self.raw_kernel = self.raw_kernel.fn

    def __getattr__(self, name):
        return getattr(self.original, name)

    def _supported_native_policy(self, tensors):
        # Matches the installed Autotuner key: H/K/V/BT followed by tensor dtypes.
        key = (32, 128, 128, 64, *(str(t.dtype) for t in tensors))
        config = (self.autotuner.cache.get(key)
                  if self.autotuner is not None else None)
        if config is None:
            return False
        return (config.kwargs.get('BK'), config.kwargs.get('BV'),
                config.num_warps, config.num_stages) == (64, 64, 4, 2)

    def __getitem__(self, grid):
        def launch(q, k, v, h, g, o, cu_seqlens, chunk_indices, scale,
                   T, H, Hg, K, V, BT, **options):
            rows = q.shape[1] if q.ndim == 4 else 0
            tensors = (q, k, v, h, g, o, cu_seqlens, chunk_indices)
            supported = (
                1024 <= rows <= 8192 and T == rows
                and (H, Hg, K, V, BT) == (32, 16, 128, 128, 64)
                and q.shape == k.shape == (1, rows, 16, 128)
                and v.shape == o.shape == (1, rows, 32, 128)
                and g is not None and g.shape == (1, rows, 32)
                and g.dtype == torch.float32
                and cu_seqlens is not None and cu_seqlens.ndim == 1
                and cu_seqlens.numel() >= 2 and cu_seqlens.dtype == torch.int32
                and chunk_indices is not None and chunk_indices.ndim == 2
                and chunk_indices.shape[1] == 2 and chunk_indices.shape[0] > 0
                and chunk_indices.dtype == torch.int32
                and h.shape == (1, chunk_indices.shape[0], 32, 128, 128)
                and q.is_cuda
                and all(t.dtype == torch.bfloat16 for t in (q, k, v, h, o))
                and all(t.device == q.device and t.is_contiguous() for t in tensors)
                and not any(name in options for name in
                            ('BK', 'BV', 'num_warps', 'num_stages', 'num_ctas',
                             'maxnreg', 'ir_override'))
                and options.get('USE_G', True) and options.get('IS_VARLEN', True)
                and self._supported_native_policy(tensors)
            )
            if not supported:
                _record('fallback', rows)
                return self.original[grid](
                    q, k, v, h, g, o, cu_seqlens, chunk_indices, scale,
                    T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, **options)
            _record('native_body_128x128', rows)
            options.update(BK=128, BV=128, num_warps=8, num_stages=2,
                           USE_G=True, IS_VARLEN=True)
            return self.raw_kernel[(1, chunk_indices.shape[0], 32)](
                q, k, v, h, g, o, cu_seqlens, chunk_indices, scale,
                T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, **options)
        return launch


def audit():
    module = importlib.import_module(
        'vllm.third_party.flash_linear_attention.ops.chunk_o')
    return dict(
        enabled=isinstance(module.chunk_fwd_kernel_o, ChunkOLaunch),
        hook='ops.chunk_o.chunk_fwd_kernel_o',
        counts=dict(_counts),
        profiles=[dict(kind=k[0], rows=k[1], calls=v)
                  for k, v in _profiles.items()],
        native_module=module.__file__,
        policy=dict(BK=128, BV=128, num_warps=8, num_stages=2),
        required_native_policy=dict(BK=64, BV=64, num_warps=4, num_stages=2),
        native_kernel_body=True, extra_persistent_gpu_bytes=0,
        scope='Eager/capture Python calls; graph replay excludes counters',
    )


def enable(module, dtype):
    if (os.getenv('HCU_QWEN4_GFX936_GDN_OUTPUT', '0') != '1'
            or dtype != torch.bfloat16):
        return False
    from vllm import envs
    from vllm.config import get_current_vllm_config_or_none
    from .ct_w4a8 import Qwen4CTW4A8Config
    if (envs.VLLM_BATCH_INVARIANT or not torch.version.hip
            or torch.cuda.get_device_properties(0).gcnArchName.split(':', 1)[0] != 'gfx936'):
        return False
    config = get_current_vllm_config_or_none()
    if (config is None or type(config.quant_config) is not Qwen4CTW4A8Config
            or config.lora_config is not None
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.enable_expert_parallel
            or 'Qwen4ExpForConditionalGeneration' not in
                (getattr(config.model_config.hf_config, 'architectures', None) or [])):
        return False
    upstream = importlib.import_module(
        'vllm.third_party.flash_linear_attention.ops.chunk_o')
    if isinstance(upstream.chunk_fwd_kernel_o, ChunkOLaunch):
        return True
    upstream.chunk_fwd_kernel_o = ChunkOLaunch(upstream.chunk_fwd_kernel_o)
    from vllm.logger import init_logger
    init_logger('vllm.hcu_qwen4').info(
        'Enabled opt-in gfx936 CT-W4A8 ChunkO native-body profile: '
        'rows1024..8192, BK128/BV128/8warps/2stages; '
        'require native BK64/BV64/4warps/2stages, otherwise fallback')
    return True
