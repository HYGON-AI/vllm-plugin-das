"""Retain Core V4/DSpark implementations with lookup-only CT scale aliases."""

from vllm.models.deepseek_v4.amd import dspark as core_dspark
from vllm.models.deepseek_v4.amd import model as core_model

from ..quantization.dsv4_channel_fp8 import HcuDSV4ChannelFP8Config
from ..quantization.dsv4_scale_loader import ChannelScaleParameters, load_channel_scales


class ChannelDeepseekV4Model(ChannelScaleParameters, core_model.DeepseekV4Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._hcu_channel_scales = isinstance(
            vllm_config.quant_config, HcuDSV4ChannelFP8Config,
        )

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(self, core_model.DeepseekV4Model.load_weights, weights)


class DeepseekV4ForCausalLM(core_model.DeepseekV4ForCausalLM):
    model_cls = ChannelDeepseekV4Model


class DSparkDeepseekV4ForCausalLM(ChannelScaleParameters, core_dspark.DSparkDeepseekV4ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._hcu_channel_scales = isinstance(
            vllm_config.quant_config, HcuDSV4ChannelFP8Config,
        )

    def load_weights(self, weights):
        if not self._hcu_channel_scales:
            return super().load_weights(weights)
        return load_channel_scales(
            self, core_dspark.DSparkDeepseekV4ForCausalLM.load_weights, weights,
        )
