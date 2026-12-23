# SPDX-License-Identifier: Apache-2.0
"""Qwen4 channel-INT4/token-INT8 compressed-tensors on native AITER."""
from __future__ import annotations

import os
import re
from types import MethodType

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.utils import set_weight_attrs

from ..quantization.ct_w4a8_schema import schema_matches
from ..slimquant_packed_aiter import SlimQuantPackedAiterExperts

NAME = "hcu_qwen4_ct_w4a8"


def _wrap_mtp_fc_hidden(method):
    """Let the W8A8 MTP fc_hidden accept the multi-stream [T, hc, H] input."""
    original = method.apply

    def apply(layer, x, bias=None):
        if x.ndim <= 2:
            return original(layer, x, bias)
        leading = x.shape[:-1]
        out = original(layer, x.reshape(-1, x.shape[-1]), bias)
        if isinstance(out, tuple):
            return (out[0].reshape(*leading, out[0].shape[-1]), *out[1:])
        return out.reshape(*leading, out.shape[-1])

    method.apply = apply
    return method


def ct_to_signed_bytes(packed):
    """Reorder CT offset-binary, low-first nibbles without changing values."""
    if packed.dtype != torch.int32 or packed.ndim != 2 or not packed.is_contiguous():
        raise ValueError("Qwen4 CT experts require contiguous rank-2 packed INT32")
    raw = packed.view(torch.uint8)
    return (((raw << 4) | (raw >> 4)) ^ 0x88).view(torch.int8)


class Qwen4CTW4A8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return NAME

    def get_embedding_method(self, prefix, embedding_method_base):
        # vLLM 0.33 has no generic embedding hook. Let the plugin's CT PLE
        # selector resolve every serialized shard and preserve BF16 tables.
        return None

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        from vllm.platforms import current_platform

        if user_quant not in (None, "compressed-tensors", NAME):
            return None
        if not current_platform.is_rocm() or getattr(hf_config, "model_type", "") not in (
            "qwen4_moe", "qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp",
        ):
            return None
        if not isinstance(hf_quant_cfg, dict) or hf_quant_cfg.get("quant_method") != "compressed-tensors":
            return None
        groups = hf_quant_cfg.get("config_groups", {})
        if any(
            schema_matches(g.get("weights"), g.get("input_activations"))
            and g.get("format", hf_quant_cfg.get("format")) == "pack-quantized"
            for g in groups.values()
        ):
            return NAME
        return None

    def get_scheme_dict(self, layer, layer_name=None):
        # Core 0.33 moves draft layer0 to runtime layer40, but preserves CT
        # regexes verbatim. Match against checkpoint MTP paths, including its
        # BF16 fc/attention/router ignores, before native CT scheme selection.
        ctx = get_current_vllm_config_or_none()
        model = getattr(ctx, "model_config", None)
        arches = getattr(getattr(model, "hf_config", None), "architectures", ()) or ()
        if "Qwen4ExpMTP" in arches and layer_name and layer_name.startswith("model."):
            layer_name = "mtp." + layer_name.removeprefix("model.")
            start = model.hf_text_config.num_hidden_layers
            layer_name = re.sub(
                r"(?<=\.layers\.)\d+",
                lambda m: str(int(m.group()) - start), layer_name,
            )
        return super().get_scheme_dict(layer, layer_name)

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            method = super().get_quant_method(layer, prefix)
            if (
                isinstance(layer, LinearBase)
                and (prefix == "fc_hidden" or prefix.endswith(".fc_hidden"))
                and isinstance(method, CompressedTensorsLinearMethod)
            ):
                # PLE-mtp no longer ignores mtp.fc_hidden: it is W8A8 INT8 and
                # Qwen4ExpMTP calls it on [T, hc_count, H]. Only this linear is
                # flattened and restored here; BF16 runs still pass through.
                method = _wrap_mtp_fc_hidden(method)
            return method
        # RoutedExperts also covers MTP experts. Resolve schemes targeted at
        # ``Linear`` through the native CT fused-module mapping; this is a
        # no-op for the explicit group_int4 regex used by the main experts.
        self._add_fused_moe_to_target_scheme_map()
        schemes = [self.get_scheme_dict(layer, f"{prefix}.0.{name}") for name in (
            layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
        )]
        if not all(
            s is not None and schema_matches(s.get("weights"), s.get("input_activations"))
            and s.get("format") == "pack-quantized" for s in schemes
        ) or not all(s == schemes[0] for s in schemes):
            s = schemes[0]
            if (
                s is not None
                and all(s == other for other in schemes)
                and self._is_dynamic_token_w8a8(
                    s.get("weights"), s.get("input_activations")
                )
            ):
                # PLE-mtp checkpoints quantize the MTP experts to W8A8 INT8
                # instead of W4A8. Keep the native CT INT8 MoE loader/runner
                # for those layers (DMTp) while main experts stay on W4A8.
                return super().get_quant_method(layer, prefix)
            raise ValueError(f"Qwen4 CT experts require uniform channel INT4/token INT8: {prefix}: {schemes}")
        if os.environ.get("HCU_QWEN4_CT_DEEPEP_LL") == "1":
            from ..quantization.ct_w4a8 import validate_topology
            from ..quantization.ct_w4a8_method import HcuCTW4A8MoEMethod

            config = get_current_vllm_config_or_none()
            moe = layer.moe_config
            parallel = moe.moe_parallel_config
            if (config is None or config.model_config.enforce_eager
                    or config.parallel_config.expert_placement_strategy != "linear"
                    or parallel.all2all_backend != "deepep_low_latency"
                    or (parallel.tp_size, parallel.dp_size, parallel.ep_size) != (1, 2, 2)
                    or moe.hidden_dim != 2048 or moe.intermediate_size != 512
                    or moe.num_experts != 256 or moe.experts_per_token != 8
                    or os.environ.get("HCU_QWEN4_CT_DEEPEP_HT") == "1"):
                raise ValueError("Qwen4 CT LL is restricted to graph-enabled TP1 DP2 EP2 on the verified W4A8 geometry")
            validate_topology(config, moe)
            return HcuCTW4A8MoEMethod(
                schemes[0]["weights"], schemes[0]["input_activations"], moe, config)
        method = Qwen4CTPackedAiterExperts(layer.moe_config)
        method.prepare()
        return method


class Qwen4CTPackedAiterExperts(SlimQuantPackedAiterExperts):
    """Convert only serialization; retain native routing and INT4 execution."""

    # vLLM 0.33 has no weight-reload API. These fixed plain-TP topologies
    # load one complete generation and reject subsequent writes.
    _static_qwen4_tp_sizes = (1, 2)

    def __init__(self, moe):
        self._qwen4_ct_ht = os.environ.get("HCU_QWEN4_CT_DEEPEP_HT") == "1"
        if self._qwen4_ct_ht:
            from .ct_w4a8_ht import check_ht_config

            check_ht_config(moe, get_current_vllm_config_or_none())
        super().__init__(moe)

    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        tp = self.moe.moe_parallel_config.tp_size
        if self._qwen4_ct_ht:
            from .ct_w4a8_ht import check_local_map

            self._ct_global_to_local = check_local_map(
                self.moe, layer, num_experts, hidden_size,
                intermediate_size_per_partition, params_dtype,
            )
        else:
            self._ct_global_to_local = None
            if tp not in self._static_qwen4_tp_sizes or self._use_ep:
                raise ValueError("Qwen4 CT packed loading requires TP1/TP2 with EP1")
        super().create_weights(layer, num_experts, hidden_size,
                               intermediate_size_per_partition, params_dtype, **attrs)
        width = intermediate_size_per_partition
        self._ct_shapes_seen = set()
        original_mapping = layer.get_expert_mapping

        def mapping(_layer, *args, **kwargs):
            result = []
            for param, weight, expert, shard in original_mapping(*args, **kwargs):
                if not re.search(r"experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.$", weight):
                    continue
                for source, target in (("weight_packed", "weight"),
                                       ("weight_scale", "weight_scale"),
                                       ("weight_shape", "weight_shape")):
                    result.append((param + target, weight + source, expert, shard))
            return result

        layer.get_expert_mapping = MethodType(mapping, layer)
        ct_map = self._ct_global_to_local

        def ht_local_slot(expert_id):
            if not 0 <= expert_id < len(ct_map):
                raise ValueError("Qwen4 CT checkpoint expert ID outside the global map")
            return ct_map[expert_id]

        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            parameter = getattr(layer, name)
            loader = parameter.weight_loader
            is_scale = name.endswith("_scale")

            def load(param, loaded_weight, weight_name, shard_id, expert_id,
                     return_success=False, *, _loader=loader, _scale=is_scale):
                if ct_map is not None:
                    if layer._slimquant_ready:
                        raise RuntimeError("Static Qwen4 INT4 weights require restart to update")
                    if ht_local_slot(expert_id) < 0:
                        return False if return_success else None
                # The underlying Core callback still consumes the GLOBAL ID.
                if _scale:
                    if loaded_weight.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError("Qwen4 CT channel scales must be BF16/FP32")
                    # The reused provider multiplies its serialized scale by16.
                    # This exact power-of-two conversion restores native CT units.
                    value = loaded_weight.float() / 16.0
                else:
                    value = ct_to_signed_bytes(loaded_weight.to(param.device))
                return _loader(param, value, weight_name, shard_id, expert_id, return_success)

            parameter.weight_loader = load

        for name in ("w13_weight_shape", "w2_weight_shape"):
            parameter = torch.nn.Parameter(
                torch.empty((num_experts, 2), dtype=torch.int64), requires_grad=False,
            )

            def load_shape(param, loaded_weight, weight_name, shard_id, expert_id,
                           return_success=False):
                if layer._slimquant_ready:
                    raise RuntimeError("Qwen4 CT metadata reload requires restart")
                if ct_map is not None:
                    expert_id = ht_local_slot(expert_id)
                    if expert_id < 0:
                        return False if return_success else None
                # weight_shape describes the full checkpoint projection;
                # the existing Core loader slices packed weights and channel
                # scales into rank-local storage using its TP rank.
                expected = ((hidden_size, width * tp) if shard_id == "w2"
                            else (width * tp, hidden_size))
                if (loaded_weight.dtype != torch.int64 or tuple(loaded_weight.shape) != (2,)
                        or tuple(loaded_weight.tolist()) != expected
                        or shard_id not in ("w1", "w2", "w3") or not 0 <= expert_id < num_experts):
                    raise ValueError("Invalid Qwen4 CT expert weight_shape metadata")
                param.data[expert_id].copy_(loaded_weight)
                self._ct_shapes_seen.add((expert_id, shard_id))
                return True if return_success else None

            set_weight_attrs(parameter, dict(weight_loader=load_shape))
            layer.register_parameter(name, parameter)

    def process_weights_after_loading(self, layer):
        expected = {(e, s) for e in range(self.moe.num_local_experts) for s in ("w1", "w2", "w3")}
        if self._ct_shapes_seen != expected:
            raise ValueError("Incomplete Qwen4 CT expert shape metadata")
        super().process_weights_after_loading(layer)
        if self._qwen4_ct_ht:
            from .ct_w4a8_ht import build_ht_kernel

            self.moe_kernel = build_ht_kernel(self)

    def get_fused_moe_quant_config(self, layer):
        if self._qwen4_ct_ht:
            from .ct_w4a8_ht import TRANSPORT_QUANT_CONFIG

            return TRANSPORT_QUANT_CONFIG
        return super().get_fused_moe_quant_config(layer)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None,
              shared_experts_input=None):
        if not self._qwen4_ct_ht:
            return super().apply(layer, x, topk_weights, topk_ids,
                                 shared_experts, shared_experts_input)
        from .ct_w4a8_ht import dispatch_ht

        return dispatch_ht(self, layer, x, topk_weights, topk_ids,
                           shared_experts, shared_experts_input)
