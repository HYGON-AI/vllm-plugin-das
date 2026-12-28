# SPDX-License-Identifier: Apache-2.0
"""Explicit private D576/H64 SWA resident experiment; default is unchanged."""
import ctypes
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path

import torch

FLAG='HCU_HY4_FLASH_EXPERIMENTAL_SWA_RESIDENT512'
LIB='HCU_HY4_FLASH_SWA_RESIDENT512_LIBRARY'
SHA='HCU_HY4_FLASH_SWA_RESIDENT512_SHA256'


def requested(config):
    value=os.environ.get(FLAG,'0')
    if value not in ('0','1'):
        raise ValueError(f'{FLAG} must be 0 or1')
    if value=='0':return False
    p=config.parallel_config
    if (tuple(getattr(p,k,None) for k in ('tensor_parallel_size',
            'prefill_context_parallel_size','data_parallel_size',
            'pipeline_parallel_size','decode_context_parallel_size'))!=(1,4,1,1,1)
            or p.enable_expert_parallel is not True
            or config.kernel_config.moe_backend!='deep_gemm_mega_moe'
            or getattr(config.kv_transfer_config,'kv_role',None)!='kv_producer'
            or config.cache_config.cache_dtype!='fp8_ds_mla'
            or config.attention_config.hisparse_config is not None
            or config.speculative_config is not None
            or config.compilation_config.cudagraph_mode.name!='PIECEWISE'
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_PREFILL')!='1'
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_PCP_BF16_SCOPE') not in ('all','swa')
            or 'FLASH_MLA_DISABLE_DSA_MLS_PREFILL' in os.environ):
        raise ValueError('Private SWA resident512 requires the explicit PCP4 MegaMoE '
                         'BF16 SWA prefill experiment, without DCP/HiSparse/DFly')
    return True


class Resident512:
    def __init__(self,path,sha,device):
        path=Path(path)
        if (not path.is_absolute() or len(sha)!=64
                or any(x not in '0123456789abcdef' for x in sha)
                or hashlib.sha256(path.read_bytes()).hexdigest()!=sha):
            raise ValueError('Private SWA resident512 requires an absolute SHA256-bound library')
        self.device=torch.device(device)
        properties=torch.cuda.get_device_properties(self.device)
        if (properties.gcnArchName.split(':')[0]!='gfx938'
                or properties.multi_processor_count!=64):
            raise ValueError('Private SWA resident512 was qualified only on gfx938/64CU')
        self.library=ctypes.CDLL(str(path))
        self.launch=self.library.hy4_swa512
        self.launch.restype=ctypes.c_int
        self.launch.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*7+[
            ctypes.c_float,ctypes.c_void_p]

    def try_forward(self,q,kv,indices,lengths,sinks,scale,out=None):
        # Attention stays outside the PIECEWISE graphs. Retain the vendor path
        # if a caller attempts capture; no raw-pointer tensor lifetime change.
        if torch.cuda.is_current_stream_capturing():return None
        if (q.ndim!=3 or q.shape[1:]!=(64,576) or not 0<q.shape[0]<=10240
                or kv.ndim!=3 or kv.shape[1:]!=(1,576) or not 0<kv.shape[0]<=655360
                or q.dtype!=torch.bfloat16 or kv.dtype!=torch.bfloat16
                or q.device!=self.device or kv.device!=self.device
                or q.stride(2)!=1 or q.stride(1)<=0 or q.stride(1)%8
                or q.stride(0)<=0 or q.stride(0)%8
                or kv.stride(2)!=1 or not 0<kv.stride(0)<8192 or kv.stride(0)%8
                or q.data_ptr()%16 or kv.data_ptr()%16
                or indices.ndim!=2 or indices.shape!=(q.shape[0],2048)
                or indices.dtype!=torch.int32 or indices.device!=self.device
                or lengths is None or lengths.shape!=(q.shape[0],)
                or lengths.dtype!=torch.int32 or lengths.device!=self.device
                or sinks is None or sinks.shape!=(64,) or sinks.dtype!=torch.float32
                or sinks.device!=self.device or not sinks.is_contiguous()
                or not math.isfinite(scale) or scale<=0):
            return None
        if out is not None and (out.shape!=(q.shape[0],64,512)
                or out.device!=self.device or out.dtype!=q.dtype or not out.is_contiguous()):
            return None
        # Only the exact512-window owner reaches this call. Preserve the native
        # active-prefix contract even if entries past lengths contain garbage.
        from .prefill_indices import mask_prefill_index_prefix
        private=mask_prefill_index_prefix(indices[:,:512].unsqueeze(1),lengths)
        if out is None:
            out=torch.empty((q.shape[0],64,512),device=q.device,dtype=q.dtype)
        lse=torch.empty((q.shape[0],64),device=q.device,dtype=torch.float32)
        maximum=torch.empty_like(lse)
        with torch.cuda.device(q.device):
            code=self.launch(q.data_ptr(),kv.data_ptr(),private.data_ptr(),sinks.data_ptr(),
                out.data_ptr(),lse.data_ptr(),maximum.data_ptr(),q.shape[0],64,kv.shape[0],
                q.stride(0),q.stride(1),kv.stride(0),private.stride(0),float(scale),
                torch.cuda.current_stream(q.device).cuda_stream)
        if code!=0:raise RuntimeError(f'Private SWA resident512 launch failed: HIP{code}')
        return out,lse


@lru_cache(maxsize=4)
def _load(path,sha,device):
    return Resident512(path,sha,device)


def configure(config,device,heads):
    if not requested(config):return None
    if heads!=64:return None  # DSA32 retains its independent resident path.
    if device is None:raise ValueError('Private SWA resident512 requires a qualified CUDA device')
    return _load(os.environ.get(LIB,''),os.environ.get(SHA,''),str(device))
