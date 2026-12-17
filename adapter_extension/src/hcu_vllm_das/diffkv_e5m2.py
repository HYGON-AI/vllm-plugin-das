"""Keep both halves of a packed DiffKV cache in the requested E5M2 format."""

import torch
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVBackend,
    TritonAttentionDiffKVImpl,
)
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    reshape_and_cache_kernel_flash_diffkv,
)


class HcuDiffKVBackend(TritonAttentionDiffKVBackend):
    supported_kv_cache_dtypes = [
        *TritonAttentionDiffKVBackend.supported_kv_cache_dtypes, "fp8_e5m2"
    ]
    set_head_size_v = staticmethod(TritonAttentionDiffKVBackend.set_head_size_v)

    @staticmethod
    def get_impl_cls():
        return HcuDiffKVImpl


class HcuDiffKVImpl(TritonAttentionDiffKVImpl):
    def __init__(self, *args, **kwargs):
        dtype = kwargs.get("kv_cache_dtype", args[6] if len(args) > 6 else None)
        if dtype != "fp8_e5m2":
            super().__init__(*args, **kwargs)
            return
        TritonAttentionImpl.__init__(self, *args, **kwargs)
        if self.chunk_lookback > -1:
            raise NotImplementedError("DiffKV does not support chunk lookback")
        self.fp8_dtype = torch.float8_e5m2
        self.supports_quant_query_input = False

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.kv_cache_dtype != "fp8_e5m2":
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        cache = kv_cache.transpose(1, 2).view(self.fp8_dtype)
        heads, key_width = key.shape[1:]
        value_width = value.shape[2]
        reshape_and_cache_kernel_flash_diffkv[(slot_mapping.shape[0], heads)](
            key, value, cache, slot_mapping, layer._k_scale, layer._v_scale,
            key_stride=key.stride(0), value_stride=value.stride(0),
            block_stride=cache.stride(0), page_stride=cache.stride(1),
            head_stride=cache.stride(2), num_heads=heads, head_size_k=key_width,
            head_size_v=value_width, block_size=cache.shape[1], FP8_KV_CACHE=True,
            TILE_SIZE=next_power_of_2(max(key_width, value_width)),
            num_warps=8, num_stages=4,
        )
