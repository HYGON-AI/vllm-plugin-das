"""Keep Core V4 models with channel-scale aliases and INT8 MTP shape handling."""

from vllm.models.deepseek_v4.amd import dspark as core_dspark
from vllm.models.deepseek_v4.amd import model as core_model
from vllm.models.deepseek_v4.amd import mtp as core_mtp

from ..dsv4_registration import is_channel_quantization
from ..quantization.dsv4_scale_loader import ChannelScaleParameters, load_channel_scales


def _is_ct_channel_int8(quant):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    if type(quant) is not CompressedTensorsConfig:
        return False
    scheme = quant.target_scheme_map.get("Linear")
    if not scheme:
        return False
    from ..quantization.channel_int8_ipc_moe import is_channel_int8

    # Core keeps the inherited checkpoint format separate from the group.
    return is_channel_int8({**scheme, "format": scheme.get("format") or quant.quant_format})


class ChannelDeepseekV4Model(ChannelScaleParameters, core_model.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        quant = vllm_config.quant_config
        self._hcu_channel_scales = is_channel_quantization(quant) or _is_ct_channel_int8(quant)

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_model.DeepseekV4Model.load_weights, weights)


class DeepseekV4ForCausalLM(core_model.DeepseekV4ForCausalLM):
    model_cls = ChannelDeepseekV4Model


class DeepSeekV4MTP(ChannelScaleParameters, core_mtp.DeepSeekV4MTP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._hcu_channel_scales = _is_ct_channel_int8(vllm_config.quant_config)
        if self._hcu_channel_scales:
            from ..quantization.mtp_int8 import configure_hc_int8

            # Only h_proj receives [tokens, hc_mult, hidden] after fused RMSNorm.
            for layer in self.model.layers.values():
                configure_hc_int8(layer.h_proj)

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_mtp.DeepSeekV4MTP.load_weights, weights)


class DSparkDeepseekV4ForCausalLM(ChannelScaleParameters, core_dspark.DSparkDeepseekV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._hcu_channel_scales = is_channel_quantization(vllm_config.quant_config)

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_dspark.DSparkDeepseekV4ForCausalLM.load_weights, weights)
