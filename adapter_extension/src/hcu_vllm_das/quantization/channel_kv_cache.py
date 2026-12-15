# SPDX-License-Identifier: Apache-2.0
"""Restore uncalibrated compressed-tensors attention scales from IPC buffers."""

import torch
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsKVCacheMethod,
)
from vllm.model_executor.utils import is_weights_pre_processed


def channel_kv_method(config, method):
    if type(method) is not CompressedTensorsKVCacheMethod:
        return method
    if config.kv_cache_scheme is not None:
        # Preserve Core disk loading, but never apply scalar restoration to
        # calibrated or per-head scales.
        method.supports_pre_processed_weights = False
        return method
    return ChannelKVCacheMethod(config)


class ChannelKVCacheMethod(CompressedTensorsKVCacheMethod):
    def process_weights_after_loading(self, layer):
        if not is_weights_pre_processed():
            super().process_weights_after_loading(layer)
            return

        for name in ("_k_scale", "_v_scale", "_q_scale"):
            scale = getattr(layer, name)
            if scale.is_meta or scale.shape != (1,) or scale.dtype != torch.float32:
                raise ValueError(f"Invalid mapped channel KV buffer {name}")

            setattr(layer, f"{name}_float", scale.item())

        # The CT producer already consumed the loader parameters. Keep the
        # mapped device buffers and restore the scalar CPU copies used by
        # attention backends.
        for name in ("k_scale", "v_scale", "q_scale", "k_zero_point", "v_zero_point", "q_zero_point"):
            delattr(layer, name)
        layer._k_scale_cpu = layer._k_scale.detach().reshape(()).to("cpu")
        layer._v_scale_cpu = layer._v_scale.detach().reshape(()).to("cpu")
