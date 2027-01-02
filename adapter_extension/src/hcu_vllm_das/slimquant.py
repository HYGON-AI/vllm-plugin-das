# SPDX-License-Identifier: Apache-2.0
"""SlimQuant checkpoint decoding with official CT linear and expert execution."""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
from glob import has_magic
import re
import sys
from types import MethodType

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import (
    RoutedExperts,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
    _map_regex_target,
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
from vllm.model_executor.layers.quantization.utils.config_utils import (
    is_equal_or_regex_match,
)
from vllm.model_executor.utils import is_weights_pre_processed

from .quantization.checkpoint_audit import _excluded_module
from .quantization.packed_names import expert_pair, packed_shards


_DIRECT_EXPERT = re.compile(r"(?:^|\.)experts\.\d+\.[^.]+\.(qweight|scales)$")


class _ExpertRules:
    """Index literal checkpoint names once, keeping Core's regex and glob semantics."""

    def __init__(self, names, scopes=()):
        self.names = frozenset(names)
        self.patterns = tuple(name for name in self.names if name.startswith("re:") or has_magic(name))
        self.scopes = scopes

    def matches(self, name):
        if self.scopes and _excluded_module(name, self.scopes):
            return True
        return name in self.names or any(
            is_equal_or_regex_match(name, pattern, use_fnmatch=True)
            for pattern in self.patterns
        )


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
        # Both renames and shard maps can be private to load_weights. Check
        # the matrix before copy_ can truncate it, leaving scale loaders alone.
        loader = layer.weight.weight_loader
        prefix = layer.prefix

        def check(loaded_weight):
            if loaded_weight.is_floating_point():
                raise ValueError(
                    f"Floating-point weight for SlimQuant INT8 layer {prefix!r}: "
                    "check checkpoint exclusions or use a mixed-precision projection loader"
                )

        # Core can detach a bound method from its owner in reload metadata.
        # Neither the closure nor __wrapped__ may retain that owner.
        if isinstance(loader, MethodType) and loader.__self__ is layer:
            original = loader.__func__

            @wraps(original)
            def bound(owner, param, loaded_weight, *args, **kwargs):
                check(loaded_weight)
                return original(owner, param, loaded_weight, *args, **kwargs)

            layer.weight.weight_loader = MethodType(bound, layer)
        else:
            @wraps(loader)
            def load(param, loaded_weight, *args, **kwargs):
                check(loaded_weight)
                return loader(param, loaded_weight, *args, **kwargs)

            layer.weight.weight_loader = load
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
        scopes = config.get("modules_to_not_convert", [])
        if not isinstance(scopes, list) or any(
            not isinstance(name, str) or not all(name.split(".")) for name in scopes
        ):
            raise ValueError("SlimQuant modules_to_not_convert requires a list of module paths")
        self.modules_to_not_convert = list(scopes)
        self._split_projections = {}
        self._source_prefixes = {}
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
            self._index_experts()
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
        self._index_experts()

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

        from .quantization.channel_projections import latent_projection_transform

        mapper = super().get_checkpoint_weight_mapper()
        latent = latent_projection_transform(self, get_current_vllm_config_or_none())
        if latent is not None:
            mapper |= WeightsMapper(weights_transforms=[latent])
        if self._direct_int4:
            mapper |= WeightsMapper(weights_transforms=[_canonical_experts])
        if self._split_projections:
            from .quantization.slimquant_kda import projection_transform

            mapper |= WeightsMapper(weights_transforms=[
                projection_transform(self._split_projections, self._source_prefixes),
            ])
        return mapper

    @staticmethod
    def _map_targets(names, mapper):
        mapped = []
        for name in names:
            if name.startswith("re:"):
                pattern = _map_regex_target(name[3:], mapper)
                if pattern is not None:
                    mapped.append("re:" + pattern)
            elif (target := mapper.map_name(name)) is not None:
                mapped.append(target)
        return mapped

    def apply_vllm_mapper(self, mapper):
        mapper = mapper.get_rename_mapper()
        super().apply_vllm_mapper(mapper)
        self._source_prefixes.update(mapper.orig_to_new_prefix)
        self.expert_modules = self._map_targets(self.expert_modules, mapper)
        if self.modules_to_not_convert:
            # These paths can start anywhere in a module name. An empty-prefix
            # namespace insertion must not turn a relative scope into a root.
            prefixes = {k: v for k, v in mapper.orig_to_new_prefix.items() if k}
            self.modules_to_not_convert = replace(mapper, orig_to_new_prefix=prefixes).apply_list(
                self.modules_to_not_convert
            )
        self._index_experts()
        self.dense_modules = self._map_targets(self.dense_modules, mapper)
        self.ngram_modules = self._map_targets(self.ngram_modules, mapper)

    def _index_experts(self):
        self._declared_experts = _ExpertRules(self.expert_modules)

    def _expert_coverage(self, layer, prefix, rules):
        """True for a complete group, False for no matches, None for a partial group."""
        if not rules.names and not rules.scopes:
            return False
        gate = getattr(layer, "ckpt_gate_proj_name", "gate_proj")
        up = getattr(layer, "ckpt_up_proj_name", "up_proj")
        down = getattr(layer, "ckpt_down_proj_name", "down_proj")
        # An EP rank sees only a subset of the weights, but all ranks must
        # agree on the method before the first expert shard is loaded.
        count = getattr(layer.moe_config, "num_logical_experts", 0)
        _, shards = expert_pair(self.packed_modules_mapping, prefix, gate, up)
        aliases = dict(zip((gate, up), shards)) if len(shards) == 2 else {}
        numbered = {
            rules.matches(f"{prefix}.{index}.{projection}")
            or (projection in aliases and rules.matches(f"{prefix}.{index}.{aliases[projection]}"))
            for index in range(count)
            for projection in (gate, up, down) if projection is not None
        }
        if numbered == {True}:
            return True
        # Keep the existing stacked checkpoint form and Core's packed-shard checks.
        stacked = [("gate_up_proj", "down_proj")]
        if (gate, up, down) == ("w1", "w3", "w2"):
            stacked.append(("w13", "w2"))
        for pair in stacked:
            hits = [self._matches(f"{prefix}.{name}", rules.names, rules.scopes) for name in pair]
            if all(hits):
                return True
            if any(hits):
                return None
        return None if True in numbered else False

    def _ignored(self, prefix):
        return self._matches(prefix, self.ignore, self.modules_to_not_convert)

    def _matches(self, prefix, patterns, scopes=(), *, layer=None):
        parent, dot, leaf = prefix.rpartition(".")
        parts = packed_shards(self.packed_modules_mapping, prefix)
        # Some Core loaders only declare the two shards inside load_weights.
        # Keep the inferred mapping local to this merged linear, never the
        # shared config or a same-named standalone checkpoint tensor.
        if (
            leaf == "gate_up_proj" and not parts
            and isinstance(layer, MergedColumnParallelLinear)
            and layer.shard_ids == (0, 1)
        ):
            parts = ["gate_proj", "up_proj"]
        if scopes:
            if _excluded_module(prefix, scopes):
                return True
            # Combine the two exclusion sources before Core checks for a
            # partially quantized fused projection. Scopes are literal paths.
            if parts:
                shards = (parent + dot + part for part in parts)
                patterns = [*patterns, *(name for name in shards if _excluded_module(name, scopes))]
        return should_ignore_layer(
            prefix,
            ignore=patterns,
            fused_mapping={leaf: parts} if parts else {},
            use_fnmatch=True,
        )

    def get_embedding_method(self, prefix, embedding_method_base):
        from vllm.models.qwen4_exp.common import ngram_embedding

        unquantized = ngram_embedding.Qwen4ExpPLEUnquantizedEmbeddingMethod

        if self._ignored(prefix):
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
        ignored = [self._ignored(name) for name in shards]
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

    def _dsa_checkpoint_names(self, prefix):
        # Some Core loaders rename DSA projections only inside load_weights,
        # after the public mapper has been applied. Consult the current text
        # model's table without changing a config shared with the draft.
        context = get_current_vllm_config_or_none()
        model = getattr(context, "model_config", None)
        if (getattr(context, "quant_config", None) is not self
                or getattr(getattr(model, "hf_config", None), "dsa_config", None) is None):
            return
        from vllm.model_executor.model_loader.utils import get_model_cls

        owner = sys.modules.get(get_model_cls(model).__module__)
        rules = getattr(owner, "_DSA_RENAME_PARAMS_MAPPING", ())
        if not rules:
            return
        if not all(isinstance(pair, (list, tuple)) and len(pair) == 2
                   and all(isinstance(path, str) and path.startswith(".")
                           and path.endswith(".") and path.strip(".") for path in pair)
                   for pair in rules):
            raise ValueError("Unexpected Core DSA projection rename table")
        runtime = f".{prefix}."
        for target, source in rules:
            if target not in runtime:
                continue
            candidate = runtime.replace(target, source)
            # A general rule can overlap a more specific projection. Only
            # count aliases Core would actually load into this layer.
            for dst, src in rules:
                if src in candidate:
                    if candidate.replace(src, dst) == runtime:
                        yield candidate[1:-1]
                    break

    def is_quantized_linear(self, prefix: str, *, layer=None) -> bool:
        if self._matches(prefix, self.ignore, self.modules_to_not_convert, layer=layer):
            return False
        selected = self.legacy_format or self._matches(prefix, self.dense_modules, layer=layer)
        if selected and not self.ignore and not self.modules_to_not_convert:
            return True
        for alias in self._dsa_checkpoint_names(prefix):
            if self._ignored(alias):
                return False
            selected = selected or self._matches(alias, self.dense_modules)
        return selected

    def get_quant_method(self, layer: nn.Module, prefix: str):
        if isinstance(layer, RoutedExperts):
            if self._ignored(prefix):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            # Draft configs can remap exclusions after copying the original
            # config. Read them at layer construction, never in forward.
            ignored = self._expert_coverage(
                layer, prefix, _ExpertRules(self.ignore, self.modules_to_not_convert)
            )
            if ignored:
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if ignored is None:
                raise ValueError(
                    f"SlimQuant does not support partially ignored expert group {prefix!r}"
                )
            if not self.legacy_format and not self._expert_coverage(
                layer, prefix, self._declared_experts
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
            if getattr(layer.moe_config, "moe_backend", None) == "humming":
                from .moe.humming_w4a8 import (
                    HcuHummingChannelW4A8MoEMethod,
                    supports_humming_w4a8_moe,
                )
                if supports_humming_w4a8_moe(None, layer.moe_config):
                    return HcuHummingChannelW4A8MoEMethod(
                        self.weight_quant,
                        self.input_quant,
                        layer.moe_config,
                        prefix,
                        slimquant_format=True,
                        quant_config=self,
                    )
            activation = getattr(layer.moe_config, "activation", None)
            if getattr(activation, "value", activation) == "situ":
                from .moe.slimquant_situ import select_packed_situ

                method = select_packed_situ(layer)
                if method is not None:
                    return method
            return SlimQuantInt8Experts(
                self.weight_quant, self.input_quant, layer.moe_config
            )
        if isinstance(layer, LinearBase):
            if prefix.endswith(".in_proj_qkvgfab"):
                from .quantization.slimquant_kda import select_projection

                method = select_projection(self, layer, prefix)
                if method is not None:
                    return method
            if not self.is_quantized_linear(prefix, layer=layer):
                return UnquantizedLinearMethod()
        return self._ct_method(layer, prefix)

    def _ct_method(self, layer, prefix):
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
