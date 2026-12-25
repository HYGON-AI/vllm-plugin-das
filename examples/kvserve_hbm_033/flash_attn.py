"""Isolated single-worker override. See prepare.sh; never installed into the wheel."""

import os
from dataclasses import replace
from functools import lru_cache

import torch
from vllm.v1.kv_cache_layout import KVCacheLayout

from . import _dense_flash as dense

_vendor_varlen_func = dense._vendor_varlen_func


@lru_cache(maxsize=1)
def _workspace():
    # One worker, one device, serialized layers. Stable addresses across Graph replays.
    from .hbm_codec import Native

    fmt = os.environ["KVSERVE_HBM_FORMAT"]
    if fmt not in ("mix", "g128"):
        raise ValueError("expected mix or g128")
    return Native(3584, fmt == "mix")


class HcuFlashAttentionImpl(dense.HcuFlashAttentionImpl):
    def _codec(self, kv):
        if (
            self.kv_cache_layout != KVCacheLayout.LBHNC
            or self.kv_cache_dtype != "fp8_e5m2"
            or kv.dtype != torch.uint8
            or not kv.is_contiguous()
            or tuple(kv.shape) != (3584, 8, 64, 136)
            or not kv.is_cuda
            or kv.device.index != torch.cuda.current_device()
        ):
            raise ValueError(
                "expected 3584 contiguous E5M2 LBHNC compressed pages on the worker device"
            )
        codec = _workspace()
        if kv.device != codec.tmp.device:
            raise RuntimeError("requires a single worker device")
        return codec

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if attn_metadata is not None and attn_metadata.num_actual_tokens:
            codec = self._codec(kv_cache)
            codec.read(kv_cache, attn_metadata.block_table, attn_metadata.seq_lens)
            kv_cache = codec.tmp
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if not kv_cache.numel() or not slot_mapping.numel():
            return
        codec = self._codec(kv_cache)
        codec.validate_slots(slot_mapping)
        super().do_kv_cache_update(layer, key, value, codec.tmp, slot_mapping)
        codec.write(kv_cache, slot_mapping)


class HcuFlashAttentionBackend(dense.HcuFlashAttentionBackend):
    @classmethod
    def customize_spec(cls, spec):
        if (spec.block_size, spec.num_kv_heads, spec.head_size, spec.head_size_v) != (
            64,
            8,
            128,
            128,
        ):
            raise ValueError(
                "HBM example requires 64-token blocks and eight 128-wide KV heads"
            )
        # Per head: K+V each 64 packed bytes and four bytes of metadata.
        return replace(spec, state_content_bytes=136)

    @staticmethod
    def get_impl_cls():
        return HcuFlashAttentionImpl
