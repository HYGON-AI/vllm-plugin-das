# SPDX-License-Identifier: Apache-2.0
"""Opt-in IPC for MiMo-V2-Flash with compressed-tensors INT8 experts."""

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)

from ..mimo_channel_int8_activation import QUANTIZATION
from ..moe import int8_experts
from .channel_int8_ipc_moe import ChannelInt8IpcMoEMethod, is_channel_int8
from .channel_kv_cache import channel_kv_method


class MiMoChannelInt8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION:
            return None

        # Core rewrites the V2 Flash draft config for its single MTP layer.
        profile = (
            getattr(hf_config, "model_type", None),
            tuple(getattr(hf_config, "architectures", None) or ()),
            getattr(hf_config, "num_hidden_layers", None),
        )
        if (
            profile in (
                ("mimo_v2_flash", ("MiMoV2FlashForCausalLM",), 48),
                ("mimo_v2_mtp", ("MiMoV2MTPModel",), 0),
            )
            and getattr(hf_config, "hidden_size", None) == 4096
            and getattr(hf_config, "moe_intermediate_size", None) == 2048
            and getattr(hf_config, "n_routed_experts", None) == 256
            and getattr(hf_config, "num_experts_per_tok", None) == 8
            and hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "int-quantized"
        ):
            return QUANTIZATION
        raise ValueError("MiMo INT8 IPC requires a MiMo-V2-Flash CT INT8 checkpoint")

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            method = super().get_quant_method(layer, prefix)
            if isinstance(method, CompressedTensorsLinearMethod):
                raise ValueError("MiMo INT8 IPC requires unquantized dense projections")
            return channel_kv_method(self, method)

        moe = layer.moe_config
        p = moe.moe_parallel_config
        if not (
            moe.moe_backend == "aiter" and moe.in_dtype == torch.bfloat16
            and p.use_ep and p.ep_size == 8 and 0 <= p.ep_rank < 8
            and p.sp_size == 1 and int8_experts._parallel_supported(p)
            and moe.num_experts == moe.num_logical_experts == 256
            and moe.num_local_experts == 32 and moe.experts_per_token == 8
            and moe.hidden_dim == 4096 and moe.intermediate_size_per_partition == 2048
            and int8_experts._device_architecture() == "gfx936"
        ):
            raise ValueError("MiMo INT8 IPC requires the gfx936 AITER BF16 EP8 profile")

        self._add_fused_moe_to_target_scheme_map()
        projections = (
            layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
        )
        first = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
        if not is_channel_int8(first) or any(
            self.get_scheme_dict(layer, f"{prefix}.{expert}.{proj}") != first
            for expert in range(moe.num_logical_experts)
            for proj in projections
        ):
            raise ValueError("MiMo INT8 IPC requires uniform channel-INT8 routed experts")

        # Use the same expert-map checks and whole-call Triton fallback as disk
        # loading. Reconstruct the kernel over mapped raw weights on each worker.
        return ChannelInt8IpcMoEMethod(
            first["weights"], first["input_activations"], moe, prefix,
            vendor_solution=None,
        )
