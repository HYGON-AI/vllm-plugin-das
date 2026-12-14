# SPDX-License-Identifier: Apache-2.0
"""Opt-in BF16 HC up projection through the installed local BLAS heuristic API."""
import os
import threading

import torch

_lock = threading.Lock()
_device = None
_calls = {}
_workspace_delta = None


def prepare(weight):
    global _device, _workspace_delta
    if os.getenv('HCU_QWEN4_FP8_HC_PREFILL_BLAS_PREPARE', '0') != '1':
        return False
    if not (weight.is_cuda and weight.dtype == torch.bfloat16
            and weight.shape == (8192, 256) and weight.is_contiguous()):
        return False
    with _lock:
        if _device is not None:
            return _device == weight.device
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('HC BLAS workspace preparation must precede graph capture')
        from aiter import hipb_create_extension
        with torch.cuda.device(weight.device):
            before = torch.cuda.mem_get_info()[0]
            hipb_create_extension()
            torch.cuda.synchronize()
            _workspace_delta = before - torch.cuda.mem_get_info()[0]
        _device = weight.device
        return True


def try_project(low, weight):
    if not (
        os.getenv('HCU_QWEN4_FP8_HC_PREFILL_BLAS', '0') == '1'
        and _device is not None
        and low.ndim == 2 and 2048 <= low.shape[0] <= 8192
        and low.shape[1] == 256 and weight.shape == (8192, 256)
        and low.dtype == weight.dtype == torch.bfloat16
        and low.is_cuda and low.device == weight.device == _device
        and low.is_contiguous() and weight.is_contiguous()
    ):
        return None
    from aiter import hipb_mm
    output = hipb_mm(low, weight.T, -1)
    key = str(low.shape[0])
    _calls[key] = _calls.get(key, 0) + 1
    return output


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_FP8_HC_PREFILL_BLAS', '0') == '1',
                prepared_device=None if _device is None else str(_device),
                calls=dict(_calls), rows=[2048, 8192], native_decode=True,
                vendor_workspace_source_bytes=268435456,
                vendor_init_free_memory_delta=_workspace_delta,
                persistent_request_cache_bytes=0,
                arithmetic='Installed BF16 hipBLASLt heuristic; no casts, weight conversion or request cache')
