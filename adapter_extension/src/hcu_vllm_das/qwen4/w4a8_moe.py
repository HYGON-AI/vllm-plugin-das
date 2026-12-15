# SPDX-License-Identifier: Apache-2.0
"""Keep Core CT dense layers and load packed Qwen4 experts with HCU AITER."""

from functools import wraps

import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.platforms import current_platform

from ..models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from . import fp8_moe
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

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        # TP1, no EP. Core splits fused tensors into per-expert projections
        # before calling the parameter loader. Packed INT4 has no sentinel.
        self._missing_packed = {
            (i, shard) for i in range(self.moe.num_logical_experts)
            for shard in ("w1", "w2", "w3")
        }
        for name in ("w13_weight_packed", "w2_weight_packed"):
            param = getattr(layer, name)
            param.weight_loader = self._track_loader(param.weight_loader, name)

    def _track_loader(self, loader, name):
        down = name == "w2_weight_packed"
        expected = ((self.hidden, self.intermediate // 8) if down
                    else (self.intermediate, self.hidden // 8))
        shards = ("w2",) if down else ("w1", "w3")

        @wraps(loader)
        def load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if (shard_id not in shards or not 0 <= expert_id < self.moe.num_logical_experts
                    or loaded_weight.shape != expected or loaded_weight.dtype != torch.int32):
                raise ValueError(f"Invalid Qwen4 packed expert {expert_id} {shard_id} for {name}")
            loaded = loader(param, loaded_weight, weight_name, shard_id, expert_id,
                            return_success=True)
            if loaded:
                self._missing_packed.discard((expert_id, shard_id))
            return loaded if return_success else None

        return load

    def process_weights_after_loading(self, layer):
        if self._missing_packed:
            expert, shard = min(self._missing_packed)
            raise RuntimeError(
                f"Missing Qwen4 packed expert {expert} shard {shard} "
                f"({len(self._missing_packed)} missing)"
            )
        return super().process_weights_after_loading(layer)

    def _admit_graph(self, config):
        fp8_moe._validate(self.moe)
        mode = config.compilation_config.cudagraph_mode
        if mode == CUDAGraphMode.NONE:
            return False
        if mode not in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE):
            raise ValueError("Unsupported Qwen4 W4A8 graph mode")
        return True

    def _check_graph_worker(self, device):
        if device.index != torch.cuda.current_device() or self.moe.tp_size != 1:
            raise RuntimeError("Qwen4 W4A8 capture requires local TP1 weights")


class Qwen4PackedConfig(fp8_moe.Qwen4ChannelConfig):
    _mtp_start_layer_idx = None

    def get_scheme_dict(self, layer, layer_name=None):
        # Match both CT targets and ignores in checkpoint coordinates.
        # Rewriting regex patterns would break alternations and ranges.
        start = self._mtp_start_layer_idx
        if start is not None and layer_name and layer_name.startswith("mtp.layers."):
            index, sep, suffix = layer_name.removeprefix("mtp.layers.").partition(".")
            if index.isdecimal() and int(index) >= start:
                layer_name = f"mtp.layers.{int(index) - start}{sep}{suffix}"
        return super().get_scheme_dict(layer, layer_name)

    def _expert_method(self, layer, prefix, schemes):
        if not any(packed_channel(s, self.quant_format) for s in schemes):
            return super()._expert_method(layer, prefix, schemes)
        if not all(s == schemes[0] for s in schemes):
            raise ValueError("Qwen4 requires identical channel INT4/token INT8 experts")
        if (self._qwen4_pipeline_parallel_size != 1 or self.kv_cache_scheme is not None
                or self.transform_config is not None or self.online_quantization_config is not None):
            raise ValueError("Qwen4 W4A8 requires PP1 without CT KV, transforms or online quantization")
        fp8_moe._validate(layer.moe_config)
        return Qwen4PackedMethod(layer.moe_config)


def packed_config(config, source, *, mtp_start_layer_idx=None):
    if (type(source) is not CompressedTensorsConfig
            or current_platform.device_name != "hcu"
            or config.kernel_config.moe_backend != "aiter"):
        return config
    result = fp8_moe._copy_config(
        config, source, Qwen4PackedConfig, channel_fp8=fp8_moe._is_hcu_gfx938(),
    )
    result.quant_config._mtp_start_layer_idx = mtp_start_layer_idx
    return result
