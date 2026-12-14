# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP8-derived QSA operands stored inside budgeted KV pages.

Each head/token cell contains native FP8 K/V (512 bytes), BF16 K (512
bytes), and FP16 V (512 bytes). The native cache remains authoritative.
The extra cells are part of the scheduler's cache specification, so block
reuse and page copies carry the derived operands with the original values.
"""
import os
from dataclasses import replace

import torch
import triton
import triton.language as tl

_specs = {}
_profiles = {}


def audit():
    return dict(requested=requested(),specs=list(_specs.values()),profiles=list(_profiles.values()),
                counter_scope="Python eager/capture calls; graph replay does not increment these counts")


def requested():
    return os.getenv("HCU_QWEN4_QSA_PREDECODED", "0") == "1"


def cache_spec(layer, spec):
    if spec is None or not requested():
        return spec
    if not (
        layer.kv_cache_dtype in ("fp8", "fp8_e4m3")
        and layer.num_heads == 16 and layer.num_kv_heads == 2
        and layer.head_dim == 256 and spec.dtype == torch.uint8
        and spec.state_content_bytes is None and spec.page_size_padded is None
        and spec.num_heads == 2 and spec.head_size == spec.head_size_v == 256
        and spec.tokens_per_state == 1
        and os.getenv("HCU_QWEN4_QSA_PROFILE", "1") == "1"
        and torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] == "gfx938"
    ):
        raise ValueError("Predecoded QSA requires gfx938 FP8 16/2/D256 QSA profiles")
    # Keep the native dtype, head dimensions and quantization metadata. Only
    # the byte width grows; the allocator accounts for all three payloads.
    expanded = replace(spec, state_content_bytes=1536)
    name = getattr(layer, 'layer_name', 'standalone')
    _specs[name] = dict(layer=name,original_page_bytes=spec.page_size_bytes,
                       budgeted_page_bytes=expanded.page_size_bytes,initial_block_size=spec.block_size)
    return expanded


def native_cache(cache):
    if not requested():
        return cache
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[-1] != 1536:
        raise ValueError("Predecoded QSA cache was not allocated from its extended spec")
    return cache[..., :512]


def decoded_views(cache):
    if not requested():
        return None
    native_cache(cache)  # Validate the owner/allocator contract.
    k = cache[..., 512:1024].view(torch.bfloat16).transpose(1, 2)
    v = cache[..., 1024:1536].view(torch.float16).transpose(1, 2)
    return k, v


@triton.jit
def _publish(C, K, V, SLOTS, PAGE: tl.constexpr, BLOCKS: tl.constexpr,
             CB: tl.constexpr, CT: tl.constexpr, CH: tl.constexpr,
             KB: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
             VB: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    dim = tl.arange(0, 256)
    slot = tl.load(SLOTS + row)
    valid = (slot >= 0) & (slot < BLOCKS * PAGE)
    page = (tl.maximum(slot, 0) // PAGE).to(tl.int64)
    token = tl.maximum(slot, 0) % PAGE
    p = C + page * CB + token * CT + head * CH + dim
    # Read the bytes already rounded by the original FP8 producer. Do not
    # bypass its scaling, saturation, or quantization boundary.
    k = tl.load(p, valid, 0.0).to(tl.bfloat16)
    v = tl.load(p + 256, valid, 0.0).to(tl.float16)
    tl.store(K + page * KB + token * KT + head * KH + dim, k, valid)
    tl.store(V + page * VB + token * VT + head * VH + dim, v, valid)


def publish(cache, slot_mapping):
    if not requested() or slot_mapping.numel() == 0:
        return
    from vllm.platforms import current_platform

    c = native_cache(cache).transpose(1, 2).view(current_platform.fp8_dtype())
    k, v = decoded_views(cache)
    key = (tuple(cache.shape),tuple(cache.stride()),slot_mapping.numel())
    profile = _profiles.setdefault(key,dict(cache_shape=list(cache.shape),cache_stride=list(cache.stride()),
                                          rows=slot_mapping.numel(),calls=0))
    profile['calls'] += 1
    _publish[(slot_mapping.numel(), 2)](
        c, k, v, slot_mapping, c.shape[1], c.shape[0],
        *c.stride()[:3], *k.stride()[:3], *v.stride()[:3], num_warps=4,
    )
