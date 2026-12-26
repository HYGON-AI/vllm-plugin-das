# SPDX-License-Identifier: Apache-2.0
"""Qwen4 Flash Next channel-INT8 selection and restoration of IPC weights."""

import torch
from compressed_tensors.quantization import QuantizationStrategy

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
)

from ..moe import int8_experts
from ..qwen4.ple import Qwen4ExpPLEPerRowEmbeddingMethod
from ..qwen4_channel_int8_activation import QUANTIZATION
from .channel_int8_ipc_moe import ChannelInt8IpcMoEMethod, is_channel_int8
from .channel_kv_cache import channel_kv_method


class Qwen4ChannelInt8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION or getattr(hf_config, "model_type", None) not in {
            "qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp",
        }:
            return None
        text = hf_config.get_text_config()
        if (
            hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "int-quantized"
            and getattr(text, "hidden_size", None) == 2560
            and getattr(text, "moe_intermediate_size", None) == 640
            and getattr(text, "num_experts", None) == 512
            and getattr(text, "num_experts_per_tok", None) == 10
        ):
            return QUANTIZATION
        return None

    def get_embedding_method(self, prefix, embedding_method_base):
        config = get_current_vllm_config_or_none()
        if (
            config is None
            or embedding_method_base is not Qwen4ExpPLEEmbeddingMethod
            or not prefix.endswith(".ple.ple_embedding.ngram_embedding")
        ):
            return None  # No custom method. Core selects the serialized embedding format.

        parts = int(getattr(config.model_config.hf_text_config, "split_ngram_parts", 512))
        linear = torch.nn.Linear(1, 1, bias=False, device="meta")
        schemes = [
            self.get_scheme_dict(linear, f"{prefix}.shard_{part}") for part in range(parts)
        ]
        if (
            not schemes
            or schemes[0] is None
            or not is_channel_int8(schemes[0])
            or any(scheme != schemes[0] for scheme in schemes)
        ):
            raise ValueError("Qwen4 INT8 PLE requires uniform channelwise INT8 shards")
        # Core 0.36 has no INT8 per-row PLE method. Share the HCU implementation.
        return Qwen4ExpPLEPerRowEmbeddingMethod(torch.int8)

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            self._add_fused_moe_to_target_scheme_map()
            projections = (
                layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
            )
            first = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
            if first is None or not is_channel_int8(first) or any(
                self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}") != first
                for expert in range(layer.moe_config.num_logical_experts)
                for projection in projections
            ):
                raise ValueError("Qwen4 requires homogeneous symmetric channel-INT8 experts")
            return Qwen4Int8MoeMethod(
                first["weights"], first["input_activations"], layer.moe_config, prefix
            )
        method = super().get_quant_method(layer, prefix)
        if type(method) is CompressedTensorsLinearMethod:
            scheme = layer.scheme
            if (
                not isinstance(scheme, CompressedTensorsW8A8Int8)
                or scheme.strategy != QuantizationStrategy.CHANNEL
                or scheme.is_static_input_scheme
                or not scheme.input_symmetric
            ):
                raise ValueError("Qwen4 requires symmetric channel-INT8 linear weights")
            return Qwen4Int8LinearMethod(self)
        return channel_kv_method(self, method)


class Qwen4Int8LinearMethod(CompressedTensorsLinearMethod):
    supports_pre_processed_weights = True

    def process_weights_after_loading(self, layer):
        if type(layer.scheme.kernel) is not TritonInt8LinearKernel:
            raise ValueError("Qwen4 INT8 IPC requires the Triton scaled-MM layout")
        if not is_weights_pre_processed():
            super().process_weights_after_loading(layer)
        # Core transposes [N, K] into a column-major [K, N] when exporting.
        # The consumer has already rebuilt the kernel through create_weights.
        weight, scales = layer.weight, layer.weight_scale
        n = sum(layer.logical_widths)
        if (
            weight.ndim != 2 or weight.shape[1] != n
            or weight.dtype != torch.int8 or weight.stride() != (1, weight.shape[0])
            or scales.shape != (n, 1) or scales.dtype != torch.float32
            or not scales.is_contiguous()
        ):
            raise ValueError("Invalid mapped Qwen4 INT8 linear tensor layout")


    def apply(self, layer, x, bias=None):
        # MTP sends [tokens, HC branches, hidden] to fc_hidden. Scaled MM
        # and its fake implementation both consume matrices.
        rows = x.reshape(-1, x.shape[-1])
        output = super().apply(layer, rows, bias)
        return output.reshape(*x.shape[:-1], sum(layer.logical_widths))


class Qwen4Int8MoeMethod(ChannelInt8IpcMoEMethod):
    def __init__(self, weight_quant, input_quant, moe, layer_name):
        parallel = moe.moe_parallel_config
        width = moe.intermediate_size_per_partition
        tp2 = parallel.tp_size == 2 and width == 320
        # The BW1000 TP4 checkpoint has tuned raw ASM plans. Do not reuse
        # the TP2 vendor Triton path or silently accept an untuned fallback.
        tp4 = (
            parallel.tp_size == 4 and width == 160
            and 0 <= parallel.tp_rank < 4 and not parallel.enable_eplb
            and moe.num_experts == moe.num_local_experts == 512
            and int8_experts._device_architecture() == "gfx936"
        )
        if not (
            moe.moe_backend == "aiter"
            and moe.in_dtype == torch.bfloat16
            and (tp2 or tp4)
            and parallel.dp_size == parallel.pcp_size == parallel.sp_size == 1
            and not parallel.use_ep
            and moe.num_logical_experts == 512 and moe.experts_per_token == 10
            and moe.hidden_dim == 2560
        ):
            raise ValueError("Qwen4 Channel INT8 requires AITER TP2 or gfx936 TP4 on a validated shape")
        super().__init__(
            weight_quant, input_quant, moe, layer_name,
            vendor_solution="asm" if tp4 else "triton",
        )
