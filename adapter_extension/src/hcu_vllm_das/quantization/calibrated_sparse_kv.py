# SPDX-License-Identifier: Apache-2.0
"""Accept Core's attn.{k,v}_scale mapping on a cache-owning sparse layer."""

import math
import weakref

import torch
from torch import nn
from vllm.model_executor.layers.quantization.kv_cache import (
    BaseKVCacheMethod,
    KVCacheScaleParameter,
)


class _PairedScales(BaseKVCacheMethod):
    """Keep both checkpoint parameters and their reload hook on the same child."""

    supports_pre_processed_weights = False
    requires_device_loading = False

    def __init__(self, owner):
        super().__init__(None)
        # Core caches loader metadata between updates. Do not retain the model
        # via a bound loader or register the attention parent as a child.
        self._owner = weakref.ref(owner)

    def _load_scale(self, param, loaded_weight):
        # Core calls the loader once on meta just to count elements, then
        # again on the materialized parameter. Only the latter is a receipt.
        try:
            KVCacheScaleParameter.weight_loader(param, loaded_weight)
        except Exception:
            owner = self._owner()
            if owner is not None:
                self._clear(owner.attn)
            raise
        if not param.is_meta:
            param._hcu_scale_received = True

    @staticmethod
    def _clear(layer):
        for param in (layer.k_scale, layer.v_scale):
            param.__dict__.pop("_hcu_scale_received", None)

    def create_weights(self, layer):
        for name in ("k_scale", "v_scale"):
            # Model construction may run with BF16 as the default dtype.
            param = nn.Parameter(torch.full((), -1., dtype=torch.float32), requires_grad=False)
            param.weight_loader = self._load_scale
            layer.register_parameter(name, param)

    def process_weights_after_loading(self, layer):
        # Never combine a previous shard or a failed update with a new pair.
        params = (layer.k_scale, layer.v_scale)
        complete = all(getattr(p, "_hcu_scale_received", False) for p in params)
        self._clear(layer)
        if not complete:
            raise ValueError("missing or invalid per-tensor K/V scale pair")
        k, v = (p.item() for p in params)
        if not all(math.isfinite(x) and x > 0 for x in (k, v)):
            raise ValueError("missing or invalid per-tensor K/V scale pair")
        owner = self._owner()
        if owner is None or owner.attn is not layer:
            raise RuntimeError("sparse attention scale owner changed")
        if owner.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            return  # Explicit unquantized cache retains Core's unit scales.
        if owner.kv_cache.numel():
            if (k, v) != (owner._k_scale_float, owner._v_scale_float):
                raise ValueError("cannot change scales while sparse KV pages are bound")
            return

        buffers = owner._buffers
        if owner._k_scale.is_meta or owner._v_scale.is_meta:
            # Online processing can finish the child before Core restores the
            # parent. Write to the original buffers held by captured graphs.
            from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

            saved = get_layerwise_info(owner).kernel_tensors
            if saved is None:
                raise RuntimeError("missing live sparse KV scale buffers")
            buffers = saved[1]
        targets = ((buffers["_k_scale"], owner._k_scale_cpu, k),
                   (buffers["_v_scale"], owner._v_scale_cpu, v))
        if any(t.is_meta or t.numel() != 1 or t.dtype != torch.float32
               for device, host, _ in targets for t in (device, host)):
            raise RuntimeError("invalid live sparse KV scale buffers")
        for device, host, value in targets:
            device.fill_(value)
            host.fill_(value)
        owner._k_scale_float, owner._v_scale_float = k, v


def attach_scales(layer, scheme):
    """Install only for a declared static E4M3 pair with no native owner."""
    if hasattr(layer, "attn") or getattr(layer, "quant_method", None) is not None:
        raise ValueError("sparse attention already has a scale owner")
    if (scheme.get("type") != "float" or scheme.get("num_bits") != 8
            or scheme.get("strategy") != "tensor" or scheme.get("symmetric") is not True
            or scheme.get("dynamic") is not False or scheme.get("dtype") != "float8_e4m3fn"
            or scheme.get("require_checkpoint_scales") is not True):
        raise ValueError("expected static symmetric per-tensor E4M3FN K/V scales")
    if layer.kv_cache_dtype not in ("fp8", "fp8_e4m3", "bfloat16", "float16", "auto"):
        raise ValueError("sparse KV format conflicts with E4M3FN calibration")
    scales = nn.Module()
    scales.quant_method = _PairedScales(layer)
    scales.quant_method.create_weights(scales)
    layer.attn = scales
