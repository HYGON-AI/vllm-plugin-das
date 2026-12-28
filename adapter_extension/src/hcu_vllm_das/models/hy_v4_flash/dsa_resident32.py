# SPDX-License-Identifier: Apache-2.0
"""Opt-in D576/H32 DSA prefill with Core's borrowed H64 output stride.

This private experiment does not change the installed FlashMLA wheel or KV
precision. Unmatched layouts and Graph capture retain the vendor path.
"""
import ctypes
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path

import torch

FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_DSA_RESIDENT32'
LIB = 'HCU_HY4_FLASH_DSA_RESIDENT32_LIBRARY'
SHA = 'HCU_HY4_FLASH_DSA_RESIDENT32_SHA256'


def requested(config):
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise ValueError(f'{FLAG} must be 0 or 1')
    if value == '0':
        return False
    p = config.parallel_config
    if (tuple(getattr(p, key, None) for key in (
            'tensor_parallel_size', 'prefill_context_parallel_size',
            'data_parallel_size', 'pipeline_parallel_size',
            'decode_context_parallel_size')) != (1, 4, 1, 1, 1)
            or p.enable_expert_parallel is not True
            or config.kernel_config.moe_backend != 'deep_gemm_mega_moe'
            or getattr(config.kv_transfer_config, 'kv_role', None) != 'kv_producer'
            or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or config.attention_config.hisparse_config is not None
            or config.speculative_config is not None
            or config.compilation_config.cudagraph_mode.name != 'PIECEWISE'
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL') != '1'
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE') not in ('all', 'dsa')
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_DSA_RESIDENT_PREFILL') != '1'
            or os.environ.get('FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL', '1') != '1'
            or 'FLASH_MLA_DISABLE_DSA_MLS_PREFILL' in os.environ
            or os.environ.get('FLASH_MLA_DSA_FP8_QK', '0') != '0'):
        raise ValueError('Private H32 DSA requires the admitted PCP4/EP4 BF16 '
                         'resident prefill path without HiSparse or DFly')
    return True


class Resident32:
    def __init__(self, path, sha, device):
        path = Path(path)
        if (not path.is_absolute() or len(sha) != 64
                or any(x not in '0123456789abcdef' for x in sha)
                or hashlib.sha256(path.read_bytes()).hexdigest() != sha):
            raise ValueError('Private H32 DSA requires an absolute SHA256-bound library')
        self.device = torch.device(device)
        properties = torch.cuda.get_device_properties(self.device)
        if (properties.gcnArchName.split(':')[0] != 'gfx938'
                or properties.multi_processor_count != 64):
            raise ValueError('Private H32 DSA was qualified only on gfx938/64CU')
        self.library = ctypes.CDLL(str(path))
        self.launch = self.library.hy4_h32_strided
        self.launch.restype = ctypes.c_int
        self.launch.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 8
                               + [ctypes.c_float, ctypes.c_void_p])
        self.reported = False

    def try_forward(self, q, kv, indices, lengths, sinks, scale, out=None):
        if torch.cuda.is_current_stream_capturing():
            return None
        if (q.ndim != 3 or q.shape[1:] != (32, 576) or not 0 < q.shape[0] <= 10240
                or kv.ndim != 3 or kv.shape[1:] != (1, 576) or not 0 < kv.shape[0] <= 655360
                or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16
                or q.device != self.device or kv.device != self.device
                or q.stride(2) != 1 or q.stride(1) <= 0 or q.stride(1) % 8
                or q.stride(0) < 32 * 576 or q.stride(0) % 8
                or kv.stride(2) != 1 or not 576 <= kv.stride(0) < 8192 or kv.stride(0) % 8
                or q.data_ptr() % 16 or kv.data_ptr() % 16
                or indices.ndim != 2 or indices.shape != (q.shape[0], 2048)
                or indices.dtype != torch.int32 or indices.device != self.device
                or sinks is None or sinks.shape != (32,) or sinks.dtype != torch.float32
                or sinks.device != self.device or not sinks.is_contiguous()
                or not math.isfinite(scale) or scale <= 0):
            return None
        if lengths is not None and (lengths.shape != (q.shape[0],)
                or lengths.dtype != torch.int32 or lengths.device != self.device):
            return None
        if out is not None and (out.shape != (q.shape[0], 32, 512)
                or out.dtype != q.dtype or out.device != self.device
                or out.stride(2) != 1 or out.stride(1) != 512
                or out.stride(0) not in (32 * 512, 64 * 512) or out.data_ptr() % 16):
            return None
        from .prefill_indices import mask_prefill_index_prefix
        private = (indices.clone().unsqueeze(1) if lengths is None else
                   mask_prefill_index_prefix(indices.unsqueeze(1), lengths))
        if out is None:
            out = torch.empty((q.shape[0], 32, 512), device=q.device, dtype=q.dtype)
        lse = torch.empty((q.shape[0], 32), device=q.device, dtype=torch.float32)
        maximum = torch.empty_like(lse)
        with torch.cuda.device(q.device):
            code = self.launch(q.data_ptr(), kv.data_ptr(), private.data_ptr(),
                sinks.data_ptr(), out.data_ptr(), lse.data_ptr(), maximum.data_ptr(),
                q.shape[0], 32, kv.shape[0], q.stride(0), q.stride(1),
                kv.stride(0), private.stride(0), out.stride(0), float(scale),
                torch.cuda.current_stream(q.device).cuda_stream)
        if code != 0:
            raise RuntimeError(f'Private H32 DSA launch failed: HIP{code}')
        if not self.reported:
            print(f'HY4 private DSA H32 resident active pid={os.getpid()} '
                  f'rows={q.shape[0]} out_stride={out.stride(0)}', flush=True)
            self.reported = True
        return out, lse


@lru_cache(maxsize=4)
def _load(path, sha, device):
    return Resident32(path, sha, device)


def configure(config, device, heads):
    if not requested(config) or heads != 32:
        return None
    if device is None:
        raise ValueError('Private H32 DSA requires a qualified device')
    return _load(os.environ.get(LIB, ''), os.environ.get(SHA, ''), str(device))
