# SPDX-License-Identifier: Apache-2.0
"""Keep both halves of a packed DiffKV cache in the requested E5M2 format."""

import torch
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVBackend,
    TritonAttentionDiffKVImpl,
)
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    reshape_and_cache_kernel_flash_diffkv,
)
from vllm.v1.attention.ops.triton_unified_attention_diffkv import (
    unified_attention_diffkv,
)


class HcuDiffKVMetadataBuilder(TritonAttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # MiMo's sliding-window and full-attention groups can have different
        # V widths. Size the 3D decode workspace from this group's cache spec.
        width = next_power_of_2(kv_cache_spec.head_size_v)
        scratch = self.softmax_segm_output
        if scratch.shape[-1] != width:
            self.softmax_segm_output = scratch.new_empty((*scratch.shape[:-1], width))


class HcuDiffKVBackend(TritonAttentionDiffKVBackend):
    supported_kv_cache_dtypes = [
        *TritonAttentionDiffKVBackend.supported_kv_cache_dtypes, "fp8_e5m2"
    ]
    # Core's non-E5M2 forward still reads this class-level setting.
    set_head_size_v = staticmethod(TritonAttentionDiffKVBackend.set_head_size_v)

    @staticmethod
    def get_builder_cls():
        return HcuDiffKVMetadataBuilder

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

    def _packed_cache(self, layer, kv_cache):
        if (
            kv_cache.ndim != 4
            or kv_cache.shape[1] != self.num_kv_heads
            or kv_cache.shape[-1] < self.head_size + layer.head_size_v
            or kv_cache.element_size() != 1
            or kv_cache.stride(-1) != 1
        ):
            raise ValueError("Incompatible packed DiffKV E5M2 cache layout")
        return kv_cache.transpose(1, 2).view(self.fp8_dtype)

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if self.kv_cache_dtype != "fp8_e5m2":
            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        heads, key_width = key.shape[1:]
        value_width = value.shape[2]
        if (
            heads != self.num_kv_heads
            or key_width != self.head_size
            or value.shape[1] != heads
            or value_width != layer.head_size_v
            or slot_mapping.ndim != 1
            or slot_mapping.numel() > min(key.shape[0], value.shape[0])
        ):
            raise ValueError("Incompatible packed DiffKV E5M2 input layout")
        cache = self._packed_cache(layer, kv_cache)
        if not slot_mapping.numel():
            return
        # The kernel accepts a token stride but indexes heads, channels and
        # slots as packed arrays. Keep ordinary fused QKV token views zero-copy.
        if key.stride()[1:] != (key_width, 1):
            key = key.contiguous()
        if value.stride()[1:] != (value_width, 1):
            value = value.contiguous()
        slot_mapping = slot_mapping.contiguous()
        reshape_and_cache_kernel_flash_diffkv[(slot_mapping.shape[0], heads)](
            key, value, cache, slot_mapping, layer._k_scale, layer._v_scale,
            key_stride=key.stride(0), value_stride=value.stride(0),
            block_stride=cache.stride(0), page_stride=cache.stride(1),
            head_stride=cache.stride(2), num_heads=heads, head_size_k=key_width,
            head_size_v=value_width, block_size=cache.shape[1], FP8_KV_CACHE=True,
            TILE_SIZE=next_power_of_2(max(key_width, value_width)),
            num_warps=8, num_stages=4,
        )

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output,
        output_scale=None, output_block_scale=None,
    ):
        if self.kv_cache_dtype != "fp8_e5m2":
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output,
                output_scale, output_block_scale,
            )
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("DiffKV does not support fused output quantization")
        if attn_metadata is None:
            return output.fill_(0)

        # Read from the layer even on prefix hits where there is no new V.
        # The Core 0.33 reader instead uses the last initialized layer's width.
        width = layer.head_size_v
        if output.shape[-1] != width or query.shape[-1] != self.head_size:
            raise ValueError("Incompatible packed DiffKV E5M2 query or output width")
        cache = self._packed_cache(layer, kv_cache)
        scratch = attn_metadata.softmax_segm_output
        if scratch is not None and scratch.shape[-1] != next_power_of_2(width):
            raise ValueError("Incompatible DiffKV softmax workspace width")
        tokens = attn_metadata.num_actual_tokens
        unified_attention_diffkv(
            q=query[:tokens],
            k=cache[..., :self.head_size],
            v=cache[..., self.head_size:self.head_size + width],
            out=output[:tokens],
            cu_seqlens_q=attn_metadata.query_start_loc,
            seqused_k=attn_metadata.seq_lens,
            softmax_scale=self.scale,
            q_descale=layer._q_scale if query.dtype == self.fp8_dtype else None,
            k_descale=layer._k_scale,
            v_descale=layer._v_scale,
            causal=True,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            sinks=self.sinks,
            max_seqlen_q=attn_metadata.max_query_len,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=scratch,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
        )
        return output
