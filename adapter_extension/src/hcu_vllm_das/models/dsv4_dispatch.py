"""Keep the official main/draft models with load-scoped channel-scale aliases."""

from copy import copy
import json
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
    keys = [k for k in weights if k.endswith(".attn.wo_a.weight")]
    if not keys or any(k.endswith((".wo_a.scale", ".wo_a.weight_scale",
                                   ".wo_a.weight_scale_inv")) for k in weights):
        return config
    from safetensors import safe_open

    with safe_open(root / weights[keys[0]], framework="pt", device="cpu") as f:
        if f.get_slice(keys[0]).get_dtype() != "BF16":
            return config
    local = copy(config)
    local.quant_config = copy(config.quant_config)
    local.quant_config.ignore = [*config.quant_config.ignore, r"re:.*\.attn\.wo_a$"]
    return local


class ChannelDeepseekV4Model(ChannelScaleParameters, core_model.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=_projection_config(vllm_config), prefix=prefix)
        quant = vllm_config.quant_config
        self._hcu_channel_scales = is_channel_quantization(quant) or _uses_channel_int8_scales(quant)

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
        self._hcu_channel_scales = is_channel_quantization(quant) or _uses_channel_int8_scales(quant)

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
            for block in self.model.layers.values():
                method = block.h_proj.quant_method
                if type(method) is CompressedTensorsLinearMethod:
                    block.h_proj.quant_method = _MTPChannelInt8Linear(method.quantization_config)

    def load_weights(self, weights):
        if not _uses_channel_int8_scales(self.quant_config):
            return super().load_weights(weights)
        return load_channel_scales(self, core_mtp.DeepSeekV4MTP.load_weights, weights)
