# SPDX-License-Identifier: Apache-2.0
"""SlimQuant checkpoint decoding with official CT linear and expert execution."""

from __future__ import annotations

import re

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_int8 import (
    CompressedTensorsW8A8Int8MoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Int8,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
from vllm.model_executor.utils import is_weights_pre_processed


_DIRECT_EXPERT = re.compile(r"(?:^|\.)experts\.\d+\.[^.]+\.(qweight|scales)$")


def _canonical_experts(weights):
    """Normalize direct signed INT4 storage before Core maps expert shards."""
    for name, value in weights:
        match = _DIRECT_EXPERT.search(name)
        if not match:
            yield name, value
            continue
        prefix = name[:match.start(1)]
        if match[1] == "qweight":
            if value.dtype != torch.uint8 or value.ndim != 2:
                raise ValueError(f"Expected a packed uint8 expert matrix for {name}")
            # Both formats use two's complement. Only the nibble order differs.
            yield prefix + "weight", ((value >> 4) | (value << 4)).view(torch.int8)
        else:
            if value.dtype != torch.float16 or value.ndim != 2 or value.shape[1] != 1:
                raise ValueError(f"Expected a float16 per-channel expert scale for {name}")
            # Canonical SlimQuant scales describe a nibble shifted left by four.
            yield prefix + "weight_scale", value.float() / 16


def unpack_signed_int4(packed: torch.Tensor) -> torch.Tensor:
    """Decode high nibble first, keeping canonical signed [-8, 7] values."""
    if packed.dtype != torch.int8 or not packed.ndim:
        raise ValueError("SlimQuant packed weights must be non-scalar INT8 tensors")
    high = packed >> 4
    low = ((packed & 15) ^ 8) - 8
    return torch.stack((high, low), dim=-1).flatten(-2)


class SlimQuantInt8Linear(CompressedTensorsLinearMethod):
    """Reuse the official INT8 scheme and restore its transposed cache weights."""

    def create_weights(self, layer, *args, **kwargs):
        from vllm.model_executor.kernels.linear.int8.aiter import AiterInt8LinearKernel
        from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel

        super().create_weights(layer, *args, **kwargs)
        self._raw_weight_shape = tuple(layer.weight.shape)
        self.supports_pre_processed_weights = type(layer.scheme.kernel) in (
            AiterInt8LinearKernel,
            TritonInt8LinearKernel,
        )

    def process_weights_after_loading(self, layer):
        if not is_weights_pre_processed():
            return super().process_weights_after_loading(layer)

        n, k = self._raw_weight_shape
        if (
            not self.supports_pre_processed_weights
            or layer.weight.dtype != torch.int8
            or tuple(layer.weight.shape) != (k, n)
            or layer.weight.stride() != (1, k)
            or layer.weight_scale.dtype != torch.float32
            or tuple(layer.weight_scale.shape) != (n, 1)
            or not layer.weight_scale.is_contiguous()
            or any(
                getattr(layer, name, None) is not None
                for name in ("input_scale", "input_zero_point", "azp_adj")
            )
        ):
            raise RuntimeError("Invalid SlimQuant preprocessed INT8 linear layout")


class SlimQuantInt8Experts(CompressedTensorsW8A8Int8MoEMethod):
    """Convert packed bytes and high-nibble scales for the official INT8 loader."""

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        for name in ("w13_weight", "w2_weight"):
            parameter = getattr(layer, name)
            original_loader = parameter.weight_loader

            def load(
                param,
                loaded_weight,
                *loader_args,
                _loader=original_loader,
                **loader_kwargs,
            ):
                return _loader(
                    param,
                    unpack_signed_int4(loaded_weight),
                    *loader_args,
                    **loader_kwargs,
                )

            parameter.weight_loader = load

        for name in ("w13_weight_scale", "w2_weight_scale"):
            parameter = getattr(layer, name)
            original_loader = parameter.weight_loader

            def load_scale(
                param,
                loaded_weight,
                *loader_args,
                _loader=original_loader,
                **loader_kwargs,
            ):
                # Checkpoint scales describe signed nibbles shifted left by4.
                # Canonical INT4 weights need the corresponding scale times16.
                return _loader(
                    param,
                    loaded_weight.float() * 16.0,
                    *loader_args,
                    **loader_kwargs,
                )

            parameter.weight_loader = load_scale


class SlimQuantMarlinConfig(CompressedTensorsConfig):
    """Recognize the legacy explicit CT name without replacing official math."""

    @classmethod
    def get_name(cls):
        return "slimquant_marlin"

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if (
            hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and user_quant == cls.get_name()
        ):
            return cls.get_name()
        return None

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, RoutedExperts):
            from .quantization.deepseek_v3_fp8 import get_quant_method

            method = get_quant_method(self, layer, prefix)
            if method is not None:
                return method
        return super().get_quant_method(layer, prefix)


class SlimQuantConfig(CompressedTensorsConfig):
    """Distinct format; official CT quantization and MoE kernel selection remain owners."""

    expert_format = ("pack-int4-nibble", 4, "per_channel")

    def __init__(self, config):
        if config.get("activation_scheme", "dynamic") != "dynamic":
            raise ValueError("SlimQuant requires dynamic per-token activations")
        self.weight_quant = QuantizationArgs(
            num_bits=8, type="int", strategy="channel", symmetric=True, dynamic=False
        )
        self.input_quant = QuantizationArgs(
            num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True
        )
        super().__init__(
            target_scheme_map={
                "Linear": {
                    "weights": self.weight_quant,
                    "input_activations": self.input_quant,
                    "format": "int-quantized",
                }
            },
            ignore=list(config.get("ignore") or []),
            quant_format="int-quantized",
        )
        # Historical checkpoints declare only quant_method/activation_scheme.
        # They quantize applicable Linear layers and all routed experts, with
        # explicit ignores retained. A present but incomplete mixed_precision
        # map must still fail the declared-format checks below.
        self.legacy_format = "mixed_precision" not in config
        int8_layers = config.get("moe_int8_layers")
        if int8_layers is not None and (
            not isinstance(int8_layers, (list, tuple))
            or any(type(i) is not int or i < 0 for i in int8_layers)
        ):
            raise ValueError("SlimQuant moe_int8_layers must contain nonnegative layer indices")
        self._int8_expert_layers = frozenset(int8_layers or ())
        self._direct_int4 = (self.expert_format[1] == 4 and config.get("w4_dir") is True)
        if self._direct_int4 and not (
            config.get("weight_bits") == 4 and config.get("group_size") == -1
            and config.get("sym") is True
        ):
            raise ValueError("SlimQuant w4_dir requires symmetric per-channel INT4")
        if self.legacy_format:
            self.expert_modules = []
            self.dense_modules = []
            self.ngram_modules = []
            return
        mixed = config.get("mixed_precision") or {}
        experts = mixed.get("experts") or {}
        if (
            experts.get("format"),
            experts.get("weight_bits"),
            experts.get("scope"),
        ) != self.expert_format:
            raise ValueError(
                f"SlimQuant requires declared expert format {self.expert_format}"
            )
        self.expert_modules = list(experts.get("modules") or [])
        if (
            experts.get("activation_bits", 8) != 8
            or experts.get("activation_scheme", "dynamic_per_token")
            != "dynamic_per_token"
        ):
            raise ValueError("SlimQuant requires dynamic-token INT8 expert activations")
        dense = mixed.get("w8a8_include") or {}
        if "w8a8_include" in mixed and (
            dense.get("format"),
            dense.get("weight_bits"),
            dense.get("activation_bits"),
            dense.get("activation_scheme"),
            dense.get("scope", "per_channel"),
        ) != ("int8-per-channel", 8, 8, "dynamic_per_token", "per_channel"):
            raise ValueError(
                "SlimQuant requires declared dynamic-token INT8 dense modules"
            )
        self.dense_modules = list(dense.get("modules") or [])
        ngram = mixed.get("ngram_embedding") or {}
        if "ngram_embedding" in mixed and (
            ngram.get("format"),
            ngram.get("weight_bits"),
            ngram.get("scope"),
        ) != (
            "int8",
            8,
            "per_channel",
        ):
            raise ValueError("SlimQuant requires declared per-row INT8 n-gram tables")
        self.ngram_modules = list(ngram.get("modules") or [])
        if not self.expert_modules or any(
            name in mixed and not modules
            for name, modules in (
                ("w8a8_include", self.dense_modules),
                ("ngram_embedding", self.ngram_modules),
            )
        ):
            raise ValueError("SlimQuant mixed-precision module lists must be non-empty")

    @classmethod
    def from_config(cls, config):
        return cls(config)

    @classmethod
    def get_name(cls):
        return "slimquant_w4a8"

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_config_filenames(cls):
        return []

    def get_checkpoint_weight_mapper(self):
        from vllm.model_executor.models.utils import WeightsMapper

        mapper = super().get_checkpoint_weight_mapper()
        if self._direct_int4:
            mapper |= WeightsMapper(weights_transforms=[_canonical_experts])
        return mapper

    def apply_vllm_mapper(self, mapper):
        super().apply_vllm_mapper(mapper)
        self.expert_modules = mapper.apply_list(self.expert_modules)
        self.dense_modules = mapper.apply_list(self.dense_modules)
        self.ngram_modules = mapper.apply_list(self.ngram_modules)

    def _matches(self, prefix, patterns):
        return should_ignore_layer(
            prefix,
            ignore=patterns,
            fused_mapping=self.packed_modules_mapping,
            use_fnmatch=True,
        )

    def get_embedding_method(self, prefix, embedding_method_base):
        from vllm.models.qwen4_exp.common import ngram_embedding

        unquantized = ngram_embedding.Qwen4ExpPLEUnquantizedEmbeddingMethod

        if self._matches(prefix, self.ignore):
            return unquantized()
        if self.legacy_format:
            raise ValueError(
                "SlimQuant PLE requires explicit mixed_precision declarations"
            )
        if not self.ngram_modules:
            return unquantized()
        context = get_current_vllm_config_or_none()
        model_config = getattr(context, "model_config", None)
        text_config = getattr(model_config, "hf_text_config", None)
        parts = getattr(text_config, "split_ngram_parts", None)
        if isinstance(parts, bool) or not isinstance(parts, int) or parts <= 0:
            raise ValueError(
                "SlimQuant PLE requires positive split_ngram_parts from "
                "the current model's text configuration"
            )
        # One runtime PLE parameter stores every serialized shard. Evaluate the
        # actual names, preserving Core's glob/regex semantics and each model's
        # own shard count, rather than treating shard_0 as a format proxy.
        shards = [f"{prefix}.shard_{index}" for index in range(parts)]
        ignored = [self._matches(name, self.ignore) for name in shards]
        if all(ignored):
            return unquantized()
        if any(ignored):
            raise ValueError(
                f"SlimQuant does not support partially ignored PLE {prefix!r}"
            )
        declared = [self._matches(name, self.ngram_modules) for name in shards]
        if not any(declared):
            return unquantized()
        if not all(declared):
            raise ValueError(
                f"SlimQuant does not support partially declared PLE {prefix!r}"
            )
        per_row = getattr(ngram_embedding, "Qwen4ExpPLEPerRowEmbeddingMethod", None)
        if not callable(per_row):
            from .qwen4.ple import Qwen4ExpPLEPerRowEmbeddingMethod

            per_row = Qwen4ExpPLEPerRowEmbeddingMethod
        return per_row(torch.int8)

    def is_quantized_linear(self, prefix: str) -> bool:
        return not self._matches(prefix, self.ignore) and (
            self.legacy_format or self._matches(prefix, self.dense_modules)
        )

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts):
            if self._matches(prefix, self.ignore):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            projections = [f"{prefix}.{name}" for name in ("gate_up_proj", "down_proj")]
            ignored_projections = [
                self._matches(name, self.ignore) for name in projections
            ]
            if all(ignored_projections):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if any(ignored_projections):
                raise ValueError(
                    f"SlimQuant does not support partially ignored expert group {prefix!r}"
                )
            # RoutedExperts groups the serialized gate_up_proj/down_proj modules.
            if not self.legacy_format and not all(
                self._matches(name, self.expert_modules) for name in projections
            ):
                raise ValueError(f"Undeclared SlimQuant expert group {prefix!r}")
            # The serialized INT8 layers already have canonical weight and
            # weight_scale tensors. Resolve the group before selecting W4A8.
            from vllm.model_executor.models.utils import extract_layer_index

            if self.expert_format[1] == 8 or (
                self._int8_expert_layers and extract_layer_index(prefix) in self._int8_expert_layers
            ):
                return CompressedTensorsW8A8Int8MoEMethod(
                    self.weight_quant, self.input_quant, layer.moe_config
                )
            if getattr(layer.moe_config, "moe_backend", None) == "aiter":
                from .slimquant_packed_aiter import SlimQuantPackedAiterExperts

                method = SlimQuantPackedAiterExperts(layer.moe_config)
                method.prepare()
                return method
            return SlimQuantInt8Experts(
                self.weight_quant, self.input_quant, layer.moe_config
            )
        if isinstance(layer, LinearBase) and not self.is_quantized_linear(prefix):
            return UnquantizedLinearMethod()
        method = super().get_quant_method(layer, prefix)
        if type(method) is CompressedTensorsLinearMethod and isinstance(
            layer.scheme, CompressedTensorsW8A8Int8
        ):
            return SlimQuantInt8Linear(self)
        return method


class SlimQuantW8A8Config(SlimQuantConfig):
    """Per-channel INT8 experts with the shared INT8 dense and PLE policy."""

    expert_format = ("int8-per-channel", 8, "per_channel")

    def __init__(self, config):
        if config.get("quant_method") != self.get_name():
            raise ValueError("SlimQuant W8A8 requires quant_method=slimquant_w8a8")
        if "mixed_precision" not in config:
            raise ValueError("SlimQuant W8A8 requires explicit mixed_precision")
        super().__init__(config)

    @classmethod
    def get_name(cls):
        return "slimquant_w8a8"
