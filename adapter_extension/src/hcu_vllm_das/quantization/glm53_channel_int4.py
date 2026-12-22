# SPDX-License-Identifier: Apache-2.0
"""Explicit GLM-5.3 packed CT experts. Core owns model, routing and TP."""
from functools import partial, wraps
from types import MethodType

import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (
    CompressedTensorsWNA16MoEMethod,
)
from vllm.platforms import current_platform

from ..environment import optional_custom_ops_allowed
from ..glm53_channel_int4_activation import QUANTIZATION
from ..models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Method
from ..moe.int8_experts import _device_architecture
from ..qwen4.w4a8_policy import packed_channel

_GROUP_SIZE = 128


def _profile(hf, *, worker=False):
    text = getattr(hf, "text_config", hf)
    family = getattr(hf, "model_type", None)
    # Glm5NextForConditionalGeneration passes only text_config to its
    # registered inner model. Retain the outer check at CLI admission.
    if (worker and text is hf and family == "glm5_next_text"
            and getattr(hf, "architectures", None) == ["Glm5NextForCausalLM"]):
        family = "glm5_next"
    shape = (getattr(text, "hidden_size", None), getattr(text, "n_routed_experts", None))
    if (
        (family, getattr(text, "model_type", None),
         getattr(text, "num_hidden_layers", None), shape) not in (
            ("glm_moe_dsa", "glm_moe_dsa", 78, (6144, 256)),
            ("glm5_next", "glm5_next_text", 45, (4096, 288)),
        )
        or getattr(text, "moe_intermediate_size", None) != 2048
        or getattr(text, "num_experts_per_tok", None) != 8
        or getattr(text, "hidden_act", None) != "silu"
    ):
        raise ValueError("GLM INT4 requires a supported GLM-5.3 text configuration")
    return shape


def _validate(config, moe):
    p = moe.moe_parallel_config
    offload = config.offload_config
    if not (
        optional_custom_ops_allowed() and current_platform.device_name == "hcu"
        and _device_architecture() == "gfx936"
        and config.speculative_config is None and config.parallel_config.pipeline_parallel_size == 1
        and config.load_config.load_format in ("auto", "safetensors")
        and (offload is None or (
            offload.uva.cpu_offload_gb == 0 and offload.prefetch.offload_group_size == 0
        ))
        and p.tp_size == 8 and p.dp_size == p.pcp_size == p.sp_size == 1
        and not p.use_ep and not p.enable_eplb
        and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU and not moe.has_bias and not moe.is_lora_enabled
        and moe.intermediate_size_per_partition == 256 and moe.experts_per_token == 8
        and moe.num_logical_experts == moe.num_local_experts
        and (moe.hidden_dim, moe.num_logical_experts) == _profile(
            config.model_config.hf_config, worker=True
        )
    ):
        raise ValueError("GLM INT4 requires gfx936 BF16 TP8 without EP, MTP or offload")


def _channel_w4a16(scheme):
    w = scheme["weights"]
    return (
        scheme.get("format") == "pack-quantized" and scheme.get("input_activations") is None
        and scheme.get("output_activations") is None and w is not None
        and w.num_bits == 4 and w.type == "int" and w.strategy == "channel"
        and w.symmetric and not w.dynamic and w.group_size in (None, -1)
        and w.actorder is None and w.block_structure is None and w.scale_dtype is None
    )


class Glm53PackedConfig(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION:
            return None
        _profile(hf_config)
        if (hf_quant_cfg.get("quant_method") != "compressed-tensors"
                or hf_quant_cfg.get("format") != "pack-quantized"):
            raise ValueError("GLM INT4 requires a packed compressed-tensors checkpoint")
        return QUANTIZATION

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        moe = layer.moe_config
        _validate(get_current_vllm_config(), moe)
        if (self.kv_cache_scheme is not None or self.transform_config is not None
                or self.online_quantization_config is not None):
            raise ValueError("GLM INT4 does not support CT KV, transform or online quantization")
        self._add_fused_moe_to_target_scheme_map()
        projections = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
        first = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
        if not first or any(
            self.get_scheme_dict(layer, f"{prefix}.{i}.{proj}") != first
            for i in range(moe.num_logical_experts) for proj in projections
        ):
            raise ValueError("GLM INT4 requires uniform non-ignored expert projections")
        if moe.moe_backend == "aiter" and packed_channel(first, self.quant_format):
            return Glm53PackedMethod(moe)
        if moe.moe_backend == "triton" and moe.hidden_dim == 6144 and _channel_w4a16(first):
            # Core Triton accepts group scales. Repeating each channel scale
            # over its K groups does not requantize weights or activations.
            grouped = QuantizationArgs.model_validate({
                **first["weights"].model_dump(), "strategy": "group", "group_size": _GROUP_SIZE,
            })
            return Glm53W4A16Method(grouped, None, moe, prefix)
        raise ValueError("GLM requires AITER for W4A8 or Triton for H6144 W4A16")


class _CheckpointInputs:
    _group_scales = False

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        for name, param in self._inputs(layer):
            param.weight_loader = self._track(param.weight_loader, name)

    @staticmethod
    def _inputs(layer):
        for stem in ("w13", "w2"):
            for kind in ("packed", "shape", "scale"):
                name = f"{stem}_weight_{kind}"
                yield name, getattr(layer, name)

    def _track(self, loader, name):
        # Core receives full checkpoint tensors, then slices each TP rank.
        # Gate and up share the destination shape buffer. Track both inputs.
        down = name.startswith("w2_")
        shards = ("w2",) if down else ("w1", "w3")
        full_i = self.moe.intermediate_size_per_partition * self.moe.tp_size
        hidden = self.moe.hidden_dim
        n, k = (hidden, full_i) if down else (full_i, hidden)
        kind = name.rsplit("_", 1)[1]
        shape, dtype = {
            "packed": ((n, k // 8), torch.int32),
            "shape": ((2,), torch.int64 if self._group_scales else torch.int32),
            "scale": ((n, 1), torch.bfloat16),
        }[kind]

        # Core sanitizes bound methods in reload metadata. Do not retain the
        # original layer or its quantization method via a closure or __wrapped__.
        num_experts = self.moe.num_logical_experts
        group_scales = self._group_scales

        def checked(load, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if (shard_id not in shards or not 0 <= expert_id < num_experts
                    or loaded_weight.shape != shape or loaded_weight.dtype != dtype):
                raise ValueError(f"Invalid GLM packed expert {expert_id} {shard_id} for {name}")
            if getattr(param, "_glm_processed", False):
                raise ValueError(f"GLM INT4 already processed; refusing late shard for {name}")
            if kind == "shape":
                expected = loaded_weight.new_tensor((n, k))
                torch._assert_async(torch.all(loaded_weight == expected), "Invalid GLM expert dimensions")
            if kind == "scale" and group_scales:
                loaded_weight = loaded_weight.expand(n, k // _GROUP_SIZE)
            ok = load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
            # Core reuses the loader across reloads, including a counting pass
            # on meta. Only credit writes to this round's materialized tensor.
            if ok and not param.is_meta:
                param.__dict__.setdefault("_glm_loaded_shards", set()).add((expert_id, shard_id))
            return ok if return_success else None

        if not isinstance(loader, MethodType):
            return wraps(loader)(partial(checked, loader))
        unbound = loader.__func__

        @wraps(unbound)
        def load(layer, *args, **kwargs):
            return checked(unbound.__get__(layer), *args, **kwargs)

        return MethodType(load, loader.__self__)

    def process_weights_after_loading(self, layer):
        # Each of the three input kinds needs w1 and w3 in w13, and w2
        # separately. Consume all receipts before packing, even on failure.
        missing = 0
        for name, param in self._inputs(layer):
            expected = self.moe.num_logical_experts * (2 if name.startswith("w13_") else 1)
            missing += expected - len(param.__dict__.pop("_glm_loaded_shards", ()))
        if missing:
            raise ValueError(f"GLM INT4 incomplete expert checkpoint ({missing} missing)")
        return super().process_weights_after_loading(layer)


class Glm53W4A16Method(_CheckpointInputs, CompressedTensorsWNA16MoEMethod):
    _group_scales = True

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        # Core counts both gate and up writes to the same shape parameter.
        shape = layer.w13_weight_shape
        shape.weight_loader_numel = 2 * shape.numel()

    def _setup_kernel(self, layer):
        from vllm.model_executor.model_loader.reload import layerwise

        # During checkpoint reload Core copies the converted tensors into the
        # original parameters after this hook. Rebuilding here would bind the
        # Triton kernel to temporary scales, missing later in-place updates.
        if (self.moe_kernel is not None
                and layerwise.get_layerwise_info(layer).kernel_tensors is not None):
            return
        super()._setup_kernel(layer)

    def process_weights_after_loading(self, layer):
        inputs = tuple(self._inputs(layer))
        result = super().process_weights_after_loading(layer)
        # Core can restore runtime parameters before the last checkpoint chunk.
        # Seal both sides of the int32 -> uint8 view, not the loader or method:
        # the next reload reuses those with fresh tensors from the meta snapshot.
        for name, param in inputs:
            param._glm_processed = True
            getattr(layer, name)._glm_processed = True
        return result


class Glm53PackedMethod(_CheckpointInputs, HYV4FlashAiterW4A8Method):
    def _admit_graph(self, config):
        mode = config.compilation_config.cudagraph_mode
        if mode == CUDAGraphMode.NONE:
            return False
        if mode not in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.PIECEWISE):
            raise ValueError("Unsupported GLM W4A8 graph mode")
        return True

    def _check_graph_worker(self, device):
        if device.index != torch.cuda.current_device() or self.moe.tp_size != 8:
            raise RuntimeError("GLM W4A8 graph capture requires local TP8 weights")
