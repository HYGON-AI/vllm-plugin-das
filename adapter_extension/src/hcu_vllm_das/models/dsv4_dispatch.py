"""Keep the official main/draft models with load-scoped channel-scale aliases."""

from copy import copy
import json
import re
from pathlib import Path

from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.models.deepseek_v4.amd import dspark as core_dspark
from vllm.models.deepseek_v4.amd import model as core_model
from vllm.models.deepseek_v4.amd import mtp as core_mtp

from ..adapter_api import optional_adapter_module
from ..dsv4_registration import is_channel_quantization
from ..quantization.dsv4_scale_loader import ChannelScaleParameters, load_channel_scales


def _uses_channel_int8_scales(quant):
    # Keep older adapters on Core's original loading path.
    if getattr(quant, "get_name", lambda: None)() != "compressed-tensors":
        return False
    bridge = optional_adapter_module("hcu_adapter.features.dsv4.vllm_channel_int8")
    return bridge is not None and bridge.uses_channel_int8_scales(quant)


def _projection_config(config):
    """Keep native BF16 wo_a weights out of default CT channel quantization."""
    if not _uses_channel_int8_scales(config.quant_config):
        return config
    model = getattr(getattr(config, "model_config", None), "model", None)
    if not model:
        return config
    root = Path(model)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return config
    weights = json.loads(index.read_text())["weight_map"]
    from safetensors import safe_open

    # Read each shard header once. A scale applies only to its own projection.
    shards = {}
    for key, shard in weights.items():
        if not key.endswith(".attn.wo_a.weight"):
            continue
        prefix = key.removesuffix(".weight")
        if any(prefix + suffix in weights for suffix in (".scale", ".weight_scale", ".weight_scale_inv")):
            continue
        shards.setdefault(shard, []).append(key)

    ignore = []
    for shard, keys in shards.items():
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            for key in keys:
                if f.get_slice(key).get_dtype() != "BF16":
                    continue
                prefix = key.removesuffix(".weight").removeprefix("model.")
                ignore.append(r"re:^(?:.*\.)?" + re.escape(prefix) + "$")
                # Both MTP and DSpark construct draft layers after the main layers.
                match = re.fullmatch(r"mtp\.(\d+)\.attn\.wo_a", prefix)
                if match:
                    idx = config.model_config.hf_config.num_hidden_layers + int(match[1])
                    ignore.append(rf"re:^(?:.*\.)?layers\.{idx}\.attn\.wo_a$")
    if not ignore:
        return config
    local = copy(config)
    local.quant_config = copy(config.quant_config)
    local.quant_config.ignore = [*config.quant_config.ignore, *ignore]
    return local


class _GroupedWoAInt8Method(CompressedTensorsLinearMethod):
    def process_weights_after_loading(self, layer):
        # ROCm reads wo_a directly as [groups, rank, K], bypassing Linear.apply.
        # Preserve Core's scale processing but undo its Triton GEMM transpose.
        weight = layer.weight
        shape, stride = weight.shape, weight.stride()
        super().process_weights_after_loading(layer)
        if layer.weight.shape != shape[::-1] or layer.weight.stride() != stride[::-1]:
            raise RuntimeError("Unexpected Triton INT8 wo_a layout after loading")
        layer.weight.t_()
        layer._dsv4_wo_a_bf16 = None


def _bind_grouped_wo_a(model):
    import torch
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel

    for name, layer in model.named_modules():
        if not name.endswith(".attn.wo_a"):
            continue
        method = getattr(layer, "quant_method", None)
        kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
        if (type(method) is CompressedTensorsLinearMethod
                and type(kernel) is TritonInt8ScaledMMLinearKernel
                and kernel.config.is_channelwise and layer.weight.dtype == torch.int8):
            layer.quant_method = _GroupedWoAInt8Method(method.quantization_config)


class ChannelDeepseekV4Model(ChannelScaleParameters, core_model.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=_projection_config(vllm_config), prefix=prefix)
        quant = vllm_config.quant_config
        channel_int8 = _uses_channel_int8_scales(quant)
        if channel_int8:
            _bind_grouped_wo_a(self)
        self._hcu_channel_scales = is_channel_quantization(quant) or channel_int8

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_model.DeepseekV4Model.load_weights, weights)


class DeepseekV4ForCausalLM(core_model.DeepseekV4ForCausalLM):
    model_cls = ChannelDeepseekV4Model


class DSparkDeepseekV4ForCausalLM(ChannelScaleParameters, core_dspark.DSparkDeepseekV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        local = _projection_config(vllm_config)
        if local is vllm_config:
            super().__init__(vllm_config=local, prefix=prefix)
        else:
            # Core DSpark constructs decoder layers from the active config,
            # but builds main_proj from the explicit constructor argument.
            from vllm.config import get_current_vllm_config, set_current_vllm_config

            active = copy(get_current_vllm_config())
            active.quant_config = local.quant_config
            with set_current_vllm_config(active):
                super().__init__(vllm_config=local, prefix=prefix)
        quant = vllm_config.quant_config
        channel_int8 = _uses_channel_int8_scales(quant)
        if channel_int8:
            _bind_grouped_wo_a(self)
        self._hcu_channel_scales = is_channel_quantization(quant) or channel_int8

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_dspark.DSparkDeepseekV4ForCausalLM.load_weights, weights)


class _MTPChannelInt8Linear(CompressedTensorsLinearMethod):
    def apply(self, layer, x, bias=None):
        # MTP keeps a residual stream axis. Quantize each stream as a row
        # before entering the 2D scaled-MM op (including its fake kernel).
        if x.ndim != 3:
            return super().apply(layer, x, bias)
        output = super().apply(layer, x.flatten(0, 1), bias)
        return output.unflatten(0, x.shape[:2])


class DeepSeekV4MTP(ChannelScaleParameters, core_mtp.DeepSeekV4MTP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=_projection_config(vllm_config), prefix=prefix)
        if _uses_channel_int8_scales(self.quant_config):
            _bind_grouped_wo_a(self)
            for block in self.model.layers.values():
                method = block.h_proj.quant_method
                if type(method) is CompressedTensorsLinearMethod:
                    block.h_proj.quant_method = _MTPChannelInt8Linear(method.quantization_config)

    def load_weights(self, weights):
        if not _uses_channel_int8_scales(self.quant_config):
            return super().load_weights(weights)
        return load_channel_scales(self, core_mtp.DeepSeekV4MTP.load_weights, weights)
