# SPDX-License-Identifier: Apache-2.0
"""Compose Qwen4's explicit channel-FP8 AITER choice with the HCU provider."""

from copy import copy, deepcopy

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterFp8ChannelExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8MoEMethod,
)

from hcu_vllm_das.environment import optional_custom_ops_allowed
from hcu_vllm_das.moe import aiter_fp8 as common

logger = init_logger(__name__)

_EXPERT_WEIGHT_NAMES = (
    "w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"
)


def _offloads_expert_weights(offload):
    # This is a conservative configuration guard: construction precedes Core's
    # offload traversal, so a mixed selector is rejected even if another tensor
    # might exhaust the byte budget before Core reaches the experts.
    backend = offload.offload_backend
    if backend == "auto":
        backend = "prefetch" if offload.prefetch.offload_group_size else "uva"
    if backend == "prefetch":
        if not offload.prefetch.offload_group_size:
            return False
        selectors = offload.prefetch.offload_params
    elif backend == "uva":
        if not offload.uva.cpu_offload_gb:
            return False
        selectors = offload.uva.cpu_offload_params
    else:
        return False
    # Core make_layers offloads decoder modules using these relative names.
    return not selectors or any(
        f".{selector}." in f".mlp.experts.routed_experts.{name}."
        for selector in selectors
        for name in _EXPERT_WEIGHT_NAMES
    )


def _is_hcu_gfx938():
    from vllm.platforms import current_platform

    return (
        current_platform.device_name == "hcu"
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    )


def _problem(tokens):
    return common.Problem(
        tokens, 256, 1024, 2048, 2048, 8, torch.bfloat16, architecture="gfx938"
    )


def _validate(moe):
    p = moe.moe_parallel_config
    if not (
        moe.moe_backend == "aiter"
        and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU
        and p.tp_size == p.dp_size == p.pcp_size == p.sp_size == 1
        and not p.use_ep
        and not p.enable_eplb
        and moe.num_logical_experts == 256
        and moe.hidden_dim == 2048
        and moe.intermediate_size_per_partition == 512
        and moe.experts_per_token == 8
        and not moe.has_bias
        and not moe.is_lora_enabled
    ):
        raise ValueError("Qwen4 HCU FP8 AITER requires TP1/DP1, BF16 gated SiLU, H2048/I512/E256/top8")


class Qwen4ChannelExperts(AiterFp8ChannelExperts):
    @staticmethod
    def _supports_current_device():
        return _is_hcu_gfx938()

    @staticmethod
    def _supports_parallel_config(p):
        return p.tp_size == p.dp_size == p.pcp_size == p.sp_size == 1 and not p.use_ep

    def __init__(self, moe_config, quant_config):
        _validate(moe_config)
        super().__init__(moe_config, quant_config)
        self.prepared = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (
            activation != MoEActivation.SILU or global_num_experts != 256
            or expert_map is not None or a1q_scale is not None or a2_scale is not None
            or expert_tokens_meta is not None or apply_router_weight_on_input
        ):
            raise ValueError("Unsupported Qwen4 HCU FP8 AITER routing or activation")
        if self.prepared is None:
            raise RuntimeError("Qwen4 HCU FP8 AITER weights have not been prepared")
        self.prepared.validate_bindings(
            (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale)
        )
        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        config = common.shared_config(_problem(tokens), use_shuffle=False, solution_type=None)
        common.run(hidden_states, topk_weights, topk_ids, self.prepared,
                   config, output=output)


class Qwen4ChannelMethod(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe):
        _validate(moe)
        config = get_current_vllm_config_or_none()
        if config is not None and _offloads_expert_weights(config.offload_config):
            raise ValueError(
                "Qwen4 HCU FP8 AITER requires resident expert weights; mixed CPU "
                "offload selectors that include experts are conservatively rejected "
                "even if non-expert parameters may exhaust the budget first"
            )
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Qwen4ChannelExperts
        self.prepared = None

    def process_weights_after_loading(self, layer):
        if not _is_hcu_gfx938():
            raise ValueError("Qwen4 HCU FP8 AITER requires a genuine gfx938 device")
        if (
            layer.apply_router_weight_on_input or layer.expert_map is not None
            or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
            or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
            or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
        ):
            raise ValueError("Qwen4 HCU FP8 AITER does not support custom SwiGLU or input routing weights")
        names = _EXPERT_WEIGHT_NAMES
        tensors = tuple(getattr(layer, name) for name in names)
        if self.prepared is not None and self.prepared.is_current(tensors):
            return
        selected = common.shared_config(_problem(1), use_shuffle=False, solution_type=None)
        self.prepared = common.prepare_weights(*tensors, selected).copy_into(tensors)
        from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            retained = tuple(info.kernel_tensors[0][name] for name in names)
            self.prepared = self.prepared.copy_into(retained)
            for name, parameter in zip(names, retained):
                layer.register_parameter(name, parameter)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_fp8_moe_kernel(
            self.moe_quant_config, self.moe, self.experts_cls, self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.prepared = self.prepared
        logger.info_once("Using Qwen4 HCU AITER channel-FP8 MoE with canonical weights")


def _is_channel_fp8_scheme(scheme, quant_format):
    if scheme is None:
        return False
    w, a = scheme.get("weights"), scheme.get("input_activations")
    return (
        (scheme.get("format") or quant_format) == "float-quantized"
        and scheme.get("output_activations") is None
        and w is not None and a is not None
        and w.type == a.type == "float" and w.num_bits == a.num_bits == 8
        and w.strategy == "channel" and a.strategy == "token"
        and w.symmetric and a.symmetric and not w.dynamic and a.dynamic
        and w.block_structure is None and a.block_structure is None
    )


class Qwen4ChannelConfig(CompressedTensorsConfig):
    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        # A promoted Linear target would let the Qwen4 method claim this
        # layer before the base CT selector can see stacked overrides.
        if (getattr(self, "_qwen4_channel_fp8", False) and optional_custom_ops_allowed()
                and _is_channel_fp8_scheme(self.target_scheme_map.get("Linear"), self.quant_format)):
            from ..quantization.ct_aiter_fp8 import resolved_expert_config

            resolved = resolved_expert_config(self, layer, prefix)
            if resolved is not None:
                scoped, scheme = resolved
                return scoped._expert_method(layer, prefix, [scheme])
        schemes = [
            self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}")
            for expert in range(layer.moe_config.num_logical_experts)
            for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name,
                               layer.ckpt_down_proj_name)
        ]
        return self._expert_method(layer, prefix, schemes)

    def _expert_method(self, layer, prefix, schemes):
        # Dense FP8 targets do not imply that routed experts use FP8 as well.
        # Let Core retain dispatch (and validation) for every other scheme.
        if not self._qwen4_channel_fp8 or not optional_custom_ops_allowed() or not all(
            _is_channel_fp8_scheme(s, self.quant_format) for s in schemes
        ):
            return super().get_quant_method(layer, prefix)
        if not schemes or schemes[0] is None or any(s != schemes[0] for s in schemes[1:]):
            raise ValueError("Qwen4 HCU AITER requires identical non-ignored expert schemes")
        if (self.kv_cache_scheme is not None or self.transform_config is not None
                or self.online_quantization_config is not None
                or self._qwen4_pipeline_parallel_size != 1):
            raise ValueError("Qwen4 HCU FP8 AITER requires PP1 without CT KV, transforms or online quantization")
        _validate(layer.moe_config)
        scheme = schemes[0]
        w, a = scheme["weights"], scheme["input_activations"]
        return Qwen4ChannelMethod(w, a, layer.moe_config)


def local_config(config):
    if (config.kernel_config.moe_backend != "aiter"
            or config.model_config.quantization != "compressed-tensors"
            or isinstance(config.quant_config, Qwen4ChannelConfig)):
        return config
    source = config.quant_config
    if not isinstance(source, CompressedTensorsConfig):
        return config
    from .w4a8_policy import packed_channel

    if any(packed_channel(s, source.quant_format) for s in source.target_scheme_map.values()):
        from .w4a8_moe import packed_config

        return packed_config(config, source)
    if not _is_hcu_gfx938():
        return config
    if not any(_is_channel_fp8_scheme(s, source.quant_format)
               for s in source.target_scheme_map.values()):
        return config
    return _copy_config(config, source, Qwen4ChannelConfig, channel_fp8=True)


def _copy_config(config, source, cls, *, channel_fp8):
    quant = cls(
        target_scheme_map=deepcopy(source.target_scheme_map), ignore=deepcopy(source.ignore),
        quant_format=source.quant_format, config=deepcopy(source.config),
        kv_cache_scheme=deepcopy(source.kv_cache_scheme),
        total_num_heads=source.total_num_heads, total_num_kv_heads=source.total_num_kv_heads,
    )
    quant.transform_config = deepcopy(source.transform_config)
    quant.online_quantization_config = deepcopy(source.online_quantization_config)
    quant._qwen4_channel_fp8 = channel_fp8
    quant._qwen4_pipeline_parallel_size = config.parallel_config.pipeline_parallel_size
    quant.packed_modules_mapping = deepcopy(source.packed_modules_mapping)
    quant._add_fused_moe_to_target_scheme_map()
    result = copy(config)
    result.quant_config = quant
    return result
