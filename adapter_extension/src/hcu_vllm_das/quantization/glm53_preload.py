# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 SlimQuant checkpoint loading for the official preload producer."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
import re

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    FusedMoeWeightScaleSupported,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.utils import set_weight_attrs

METHOD = "slimquant_w4a8"
LOAD_FORMAT = "hcu_glm53_slimquant_preload"
RAW_LOAD_FORMAT = "hcu_glm53_slimquant_preload_raw"
PRELOAD_FORMATS = (LOAD_FORMAT, RAW_LOAD_FORMAT)
MODEL_TYPES = ("glm5_next", "glm5_next_mtp")
EXPERT_MODEL_TYPES = (*MODEL_TYPES, "glm5_next_text")
MTP_LAYER = 45
NUM_EXPERTS = 288
HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 2048
_EXPERT = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(\w+)"
)
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.mtp_block)?\.mlp\.experts$")
_LINEAR = re.compile(
    r"model\.language_model\.layers\.\d+\."
    r"(?:mlp\.(?:shared_experts\.)?(?:gate_proj|up_proj|down_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj"
    r"|kv_a_proj_with_mqa|kv_b_proj|indexer\.(?:wk|wq_b)))\.(weight|weight_scale)"
)


def validate_format(config):
    expected = {
        "quant_method": METHOD,
        "weight_bits": 4,
        "group_size": -1,
        "sym": True,
        "w4_dir": True,
        "moe_int8_layers": [MTP_LAYER],
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("GLM-5.3 preload requires the audited SlimQuant W4A8/W8A8 format")


def _expert_weight(name, tensor, match):
    layer, expert, projection, field = match.groups()
    layer = int(layer)
    if not 3 <= layer <= MTP_LAYER or not 0 <= int(expert) < NUM_EXPERTS:
        raise ValueError(f"unexpected GLM-5.3 routed expert {name}")
    rows, columns = ((HIDDEN_SIZE, INTERMEDIATE_SIZE) if projection == "down_proj"
                     else (INTERMEDIATE_SIZE, HIDDEN_SIZE))
    fields = ({
        "qweight": ("weight", torch.uint8, (rows, columns // 2)),
        "scales": ("weight_scale", torch.float16, (rows, 1)),
    } if layer < MTP_LAYER else {
        "weight": ("weight", torch.int8, (rows, columns)),
        "weight_scale": ("weight_scale", torch.float32, (rows, 1)),
    })
    if field not in fields:
        raise ValueError(f"unexpected GLM-5.3 routed expert field {name}")
    target, dtype, shape = fields[field]
    if tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise ValueError(f"bad GLM-5.3 expert tensor {name}: {tensor.dtype}, {tuple(tensor.shape)}")
    return f"{name.rsplit('.', 1)[0]}.{target}", tensor


def translate_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Retain expert bytes and materialize the preload probe's BF16 linears."""
    pending = {}
    seen = set()
    seen_experts = set()
    for name, tensor in weights:
        expert = _EXPERT.fullmatch(name)
        if expert is not None:
            target, value = _expert_weight(name, tensor, expert)
            if target in seen_experts:
                raise ValueError(f"duplicate GLM-5.3 expert tensor {target}")
            seen_experts.add(target)
            yield target, value
            continue

        linear = _LINEAR.fullmatch(name)
        if linear is None:
            if name.startswith("model.language_model.") and (
                ".mlp.experts." in name or tensor.dtype in (torch.int8, torch.uint8)
            ):
                raise ValueError(f"unhandled GLM-5.3 quantized tensor {name}")
            yield name, tensor
            continue

        field = linear.group(1)
        prefix = name.rsplit(".", 1)[0]
        if name in seen:
            raise ValueError(f"duplicate GLM-5.3 linear tensor {name}")
        seen.add(name)
        if field == "weight" and tensor.dtype != torch.int8:
            if tensor.dtype != torch.bfloat16 or prefix in pending:
                raise ValueError(f"unexpected precision for {name}")
            yield name, tensor
            continue
        if field == "weight_scale" and f"{prefix}.weight" in seen and prefix not in pending:
            raise ValueError(f"scale follows an unquantized GLM-5.3 linear {name}")

        entry = pending.setdefault(prefix, {})
        entry[field] = tensor
        if len(entry) == 2:
            weight, scale = entry["weight"], entry["weight_scale"]
            if weight.ndim != 2 or scale.dtype != torch.float32 or scale.shape != (weight.shape[0], 1):
                raise ValueError(f"bad GLM-5.3 per-channel scale for {prefix}")
            yield f"{prefix}.weight", (weight.float() * scale).to(torch.bfloat16)
            del pending[prefix]
    if pending:
        example = next(iter(pending))
        raise ValueError(f"unpaired GLM-5.3 INT8 linear tensors: {len(pending)}; first {example}")


class Glm53RawExperts(FusedMoEMethodBase):
    """Load raw checkpoint experts and optionally pack target weights for IPC."""

    supports_pre_processed_weights = True

    def __init__(self, moe_config, *, mtp: bool, pack_hipc: bool = False):
        super().__init__(moe_config)
        self.mtp = mtp
        self.pack_hipc = pack_hipc

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        h, i = hidden_size, intermediate_size_per_partition
        if h != HIDDEN_SIZE or i <= 0 or i % 2 or INTERMEDIATE_SIZE % i:
            raise ValueError("unexpected GLM-5.3 expert shard dimensions")
        if not callable(attrs.get("weight_loader")) or not 0 < num_experts <= NUM_EXPERTS:
            raise ValueError("GLM-5.3 preload requires an official local expert loader")
        divisor = 1 if self.mtp else 2
        weight_dtype = torch.int8 if self.mtp else torch.uint8
        scale_dtype = torch.float32 if self.mtp else torch.float16
        for name, shape in (
            ("w13_weight", (num_experts, 2 * i, h // divisor)),
            ("w2_weight", (num_experts, h, i // divisor)),
        ):
            param = nn.Parameter(torch.empty(shape, dtype=weight_dtype), requires_grad=False)
            layer.register_parameter(name, param)
            set_weight_attrs(param, dict(attrs))
        for name, shape in (("w13_weight_scale", (num_experts, 2 * i, 1)),
                            ("w2_weight_scale", (num_experts, h, 1))):
            param = nn.Parameter(torch.empty(shape, dtype=scale_dtype), requires_grad=False)
            layer.register_parameter(name, param)
            set_weight_attrs(param, {
                **attrs, "quant_method": FusedMoeWeightScaleSupported.CHANNEL.value,
            })
        layer.register_parameter("w13_input_scale", None)
        layer.register_parameter("w2_input_scale", None)

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        if self.mtp or not self.pack_hipc:
            return
        from .glm53_packed_w4a8 import get_ops, pack_glm53_hipc

        entries = [(getattr(layer, f"{name}_weight"), getattr(layer, f"{name}_weight_scale"))
                   for name in ("w13", "w2")]
        if all(scale.dtype == torch.float32 for _, scale in entries):
            return
        pack = get_ops().pack
        prepared = [pack_glm53_hipc(weight, scale, pack) for weight, scale in entries]
        for (weight, scale), (packed, scaled) in zip(entries, prepared, strict=True):
            # Preserve the legacy parameter shape used by the native MoE
            # router. HIPC consumers reinterpret the packed storage in place.
            weight.data = packed.view(weight.shape).view(torch.uint8)
            scale.data = scaled

    def get_fused_moe_quant_config(self, layer):
        return None

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        raise RuntimeError("GLM-5.3 raw preload requires a serving quantization provider")


class Glm53PreloadConfig(QuantizationConfig):
    @classmethod
    def get_name(cls):
        return METHOD

    @classmethod
    def get_supported_act_dtypes(cls):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @classmethod
    def get_config_filenames(cls):
        return []

    @classmethod
    def from_config(cls, config):
        validate_format(config)
        return cls()

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        if not isinstance(layer, RoutedExperts):
            return None
        vllm_config = get_current_vllm_config()
        config = vllm_config.model_config.hf_config
        match = _LAYER.search(prefix)
        if getattr(config, "model_type", None) not in EXPERT_MODEL_TYPES or match is None:
            raise ValueError(f"unsupported GLM-5.3 expert path {prefix}")
        index = int(match.group(1))
        if not 3 <= index <= MTP_LAYER:
            raise ValueError(f"unsupported GLM-5.3 expert layer {index}")
        return Glm53RawExperts(
            layer.moe_config,
            mtp=index == MTP_LAYER,
            pack_hipc=vllm_config.load_config.load_format == LOAD_FORMAT,
        )


def _draft_checkpoint_weights(
    weights: Iterable[tuple[str, torch.Tensor]], vocab_size: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Route the single shared checkpoint embedding through the native MTP loader."""
    embedding = "model.language_model.embed_tokens.weight"
    mtp_prefix = f"model.language_model.layers.{MTP_LAYER}."
    mtp_embedding = f"{mtp_prefix}embed_tokens.weight"
    loaded_embedding = False
    for name, tensor in weights:
        if name == embedding:
            if loaded_embedding:
                raise ValueError("duplicate GLM-5.3 shared embedding")
            if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (vocab_size, HIDDEN_SIZE):
                raise ValueError("unexpected GLM-5.3 shared embedding shape or dtype")
            loaded_embedding = True
            yield mtp_embedding, tensor
        elif name.startswith(mtp_prefix):
            if name == mtp_embedding:
                raise ValueError("unexpected separate GLM-5.3 MTP embedding")
            yield name, tensor
    if not loaded_embedding:
        raise ValueError("GLM-5.3 checkpoint has no shared embedding for MTP")


class Glm53PreloadLoader(DefaultModelLoader):
    def __init__(self, load_config):
        super().__init__(replace(load_config, load_format="safetensors"))
        self.enable_weights_track = True

    def get_all_weights(self, model_config, model):
        config = model_config.hf_config
        if getattr(config, "model_type", None) not in MODEL_TYPES:
            raise ValueError("GLM-5.3 preload loader requires a GLM-5.3 target or MTP config")
        validate_format(config.quantization_config)
        weights = super().get_all_weights(model_config, model)
        if config.model_type == "glm5_next_mtp":
            weights = _draft_checkpoint_weights(weights, model_config.hf_text_config.vocab_size)
        yield from translate_weights(weights)
