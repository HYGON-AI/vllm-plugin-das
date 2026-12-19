# SPDX-License-Identifier: Apache-2.0
"""Opt-in native FlashAttention sparse-GQA for the supported gfx936 QSA path.

Use the existing paged FP8 cache and request-relative indices verbatim. The
selector, cache writer, output gate and metadata remain owned by the caller.
The only persistent allocation is a scalar device FP32 unit descale, created
before graph capture. This backend has different BF16 rounding from Triton;
its accuracy must be accepted separately from the established profile.
"""
from collections import Counter
from importlib.metadata import version
import torch

_counts = Counter()
_profiles = Counter()
_runtime = {}


class FlashPagedAttention:
    def __init__(self, device=None):
        from flash_attn import sparse_gqa_paged_attn_fp8_func
        from flash_attn.flash_attn_interface import flash_attn_cuda
        if not callable(getattr(flash_attn_cuda, "sparse_gqa_paged_attention_fp8", None)):
            raise RuntimeError("FlashAttention paged FP8 sparse-GQA native symbol is missing")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Initialize FlashAttention unit descale before graph capture")
        self.reader = sparse_gqa_paged_attn_fp8_func
        self.scale = torch.ones(1, device=(torch.device("cuda", torch.cuda.current_device())
                                         if device is None else device), dtype=torch.float32)
        _runtime.update(package="flash_attn", version=version("flash_attn"),
                        reader=self.reader.__module__ + "." + self.reader.__name__,
                        kv_cache_dtype="fp8_e4m3", descale=1.0,
                        persistent_kv_cache_bytes=0)

    def __call__(self, q, k_cache, v_cache, logical_indices,
                 block_table, token_to_req, out=None):
        # Called only after low_latency_gfx936's existing full layout guard.
        rows = q.shape[0]
        _counts["native_calls"] += 1
        if rows in _profiles or len(_profiles) < 64:
            _profiles[rows] += 1
        return self.reader(q, k_cache, v_cache, logical_indices, block_table,
                           token_to_req, out=out, k_scale=self.scale,
                           v_scale=self.scale, kv_cache_dtype="fp8_e4m3")


def audit():
    return {**_runtime, "counts": dict(_counts),
            "profiles": [dict(rows=rows, calls=calls) for rows, calls in _profiles.items()],
            "scope": "Eager/capture Python dispatch; graph replay excludes counters"}
