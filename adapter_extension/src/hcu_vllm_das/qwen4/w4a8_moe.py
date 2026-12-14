# SPDX-License-Identifier: Apache-2.0
"""Keep Core CT dense layers and load packed Qwen4 experts with HCU AITER."""

from copy import copy, deepcopy

import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.platforms import current_platform

from ..models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from .fp8_moe import _validate
from .w4a8_policy import packed_channel


class Qwen4PackedMethod(HYV4FlashAiterW4A8Method):
    """Share CT packing, channel scale conversion and the native MOE_C ABI."""

    def _prepare_routes(self, x, topk_weights, topk_ids, experts):
        if (
            experts == 256 and x.shape[1] == 2048 and topk_ids.shape[1] == 8
            and x.shape[0] < 2**20
            and x.is_contiguous() and topk_weights.is_contiguous() and topk_ids.is_contiguous()
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx936"
        ):
            from .w4a8_routes import prepare_routes

            return prepare_routes(x, topk_weights, topk_ids)
        return super()._prepare_routes(x, topk_weights, topk_ids, experts)

    def _admit_graph(self, config):
        _validate(self.moe)
        mode = config.compilation_config.cudagraph_mode
        if mode == CUDAGraphMode.NONE:
            return False
        if mode not in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE):
            raise ValueError("Unsupported Qwen4 W4A8 graph mode")
        return True

    def _check_graph_worker(self, device):
        if device.index != torch.cuda.current_device() or self.moe.tp_size != 1:
            raise RuntimeError("Qwen4 W4A8 capture requires local TP1 weights")


class Qwen4PackedConfig(CompressedTensorsConfig):
    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        schemes = [
            self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}")
            for expert in range(layer.moe_config.num_logical_experts)
            for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name,
                               layer.ckpt_down_proj_name)
        ]
        if not any(packed_channel(s, self.quant_format) for s in schemes):
            return super().get_quant_method(layer, prefix)
        if not all(s == schemes[0] for s in schemes):
            raise ValueError("Qwen4 requires identical channel INT4/token INT8 experts")
        _validate(layer.moe_config)
        return Qwen4PackedMethod(layer.moe_config)


def packed_config(config, source):
    if (type(source) is not CompressedTensorsConfig
            or current_platform.device_name != "hcu"
            or config.kernel_config.moe_backend != "aiter"):
        return config
    if (config.parallel_config.pipeline_parallel_size != 1
            or source.kv_cache_scheme is not None or source.transform_config is not None
            or source.online_quantization_config is not None):
        raise ValueError("Qwen4 W4A8 requires PP1 without CT KV, transforms or online quantization")
    quant = Qwen4PackedConfig(
        target_scheme_map=deepcopy(source.target_scheme_map), ignore=deepcopy(source.ignore),
        quant_format=source.quant_format, config=deepcopy(source.config),
        total_num_heads=source.total_num_heads, total_num_kv_heads=source.total_num_kv_heads,
    )
    quant.packed_modules_mapping = deepcopy(source.packed_modules_mapping)
    quant._add_fused_moe_to_target_scheme_map()
    result = copy(config)
    result.quant_config = quant
    return result
