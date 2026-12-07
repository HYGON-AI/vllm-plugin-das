# SPDX-License-Identifier: Apache-2.0
"""HY4 channel/token FP8 checkpoint selection for EP16 MegaMoE."""
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

from .dsv41_channel_fp8 import _field, _is_hcu
from .hy4_ct_policy import is_hy4

NAME = 'hcu_hy4_channel_fp8'


def channel_schema(weights, inputs):
    return all(_field(value, key) == expected for value, fields in (
        (weights, {'num_bits': 8, 'type': 'float', 'strategy': 'channel',
                   'dynamic': False, 'symmetric': True}),
        (inputs, {'num_bits': 8, 'type': 'float', 'strategy': 'token',
                  'dynamic': True, 'symmetric': True}),
    ) for key, expected in fields.items())


class HcuHY4ChannelFP8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return NAME

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (not _is_hcu() or not is_hy4(hf_config)
                or user_quant not in (None, 'compressed-tensors', NAME)
                or not isinstance(hf_quant_cfg, dict)
                or hf_quant_cfg.get('quant_method') != 'compressed-tensors'):
            return None
        groups = hf_quant_cfg.get('config_groups', {})
        if not isinstance(groups, dict):
            return None
        if any(channel_schema(g.get('weights'), g.get('input_activations'))
               and g.get('format', hf_quant_cfg.get('format')) == 'float-quantized'
               for g in groups.values() if isinstance(g, dict)):
            return NAME
        return None

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts) or layer.moe_config.moe_backend != 'deep_gemm_mega_moe':
            return super().get_quant_method(layer, prefix)
        if not is_hy4(get_current_vllm_config().model_config.hf_config):
            raise ValueError('HY4 channel FP8 requires a HY4 model')
        self._add_fused_moe_to_target_scheme_map()
        schemes = [self.get_scheme_dict(layer, f'{prefix}.0.{name}') for name in
                   (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)]
        if not all(s == schemes[0] for s in schemes):
            raise ValueError('HY4 FP8 expert projections require one quantization scheme')
        scheme = schemes[0]
        if scheme is None:
            return super().get_quant_method(layer, prefix)
        if (not channel_schema(scheme.get('weights'), scheme.get('input_activations'))
                or scheme.get('format') != 'float-quantized'
                or _field(scheme['weights'], 'actorder') or scheme.get('output_activations')):
            raise ValueError('HY4 MegaMoE requires channel FP8/token dynamic FP8')
        from ..moe.hy4_megamoe_method import HcuHY4FP8MegaMoEMethod
        return HcuHY4FP8MegaMoEMethod(
            scheme['weights'], scheme['input_activations'], layer.moe_config, prefix)
