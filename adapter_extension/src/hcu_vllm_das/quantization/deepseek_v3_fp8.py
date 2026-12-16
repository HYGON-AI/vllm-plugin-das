"""Scoped TP8 channel-FP8 AITER leaf; Core retains models, loading and routing."""

from functools import lru_cache

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterFp8ChannelExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend, make_fp8_moe_kernel
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import CompressedTensorsMoEMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod

from hcu_vllm_das.adapter_api import adapter_module
from hcu_vllm_das.moe import aiter_fp8 as native
from hcu_vllm_das.moe.packed_reload import require_update_preflight
from hcu_vllm_das.quantization import deepseek_v3_fp8_policy as policy
from hcu_vllm_das.qwen4.fp8_moe import _offloads_expert_weights


def require_resident_experts():
    context = get_current_vllm_config_or_none()
    offload = getattr(context, 'offload_config', None)
    if offload is not None and _offloads_expert_weights(offload):
        raise ValueError(
            'DeepSeek channel-FP8 AITER requires resident expert weights; '
            'CPU offload selectors that include experts are not supported')


def is_hcu_gfx938():
    from vllm.platforms import current_platform

    return (
        current_platform.device_name == "hcu" and torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        == "gfx938"
    )


def problem(tokens):
    return native.Problem(tokens, 256, 512, 7168, 7168, 8, torch.bfloat16,
                          architecture="gfx938")


def validate_moe(moe):
    parallel = moe.moe_parallel_config
    if not (
        moe.moe_backend == "aiter" and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU
        and parallel.tp_size == 8 and parallel.dp_size == 1
        and parallel.pcp_size == 1 and parallel.sp_size == 1
        and not parallel.use_ep and not parallel.enable_eplb
        and moe.num_logical_experts == 256 and moe.hidden_dim == 7168
        and moe.intermediate_size_per_partition == 256
        and moe.experts_per_token == 8 and not moe.has_bias and not moe.is_lora_enabled
    ):
        raise ValueError("DeepSeek channel-FP8 AITER requires TP8/DP1/PCP1, H7168/I256/E256/top8, BF16 SiLU")


def get_quant_method(config, layer, prefix):
    context = get_current_vllm_config_or_none()
    if (context is None or context.kernel_config.moe_backend != "aiter"
            or not is_hcu_gfx938()):
        return None
    model = context.model_config.hf_config
    if (
        getattr(model, "model_type", None) not in ("deepseek_v3", "deepseek_mtp")
        or (getattr(model, "hidden_size", None), getattr(model, "n_routed_experts", None),
            getattr(model, "moe_intermediate_size", None)) != (7168, 256, 2048)
        or config.quant_format != "float-quantized"
    ):
        return None
    if adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe"):
        return None
    if context.parallel_config.pipeline_parallel_size != 1:
        raise ValueError("DeepSeek channel-FP8 AITER currently requires PP1")
    validate_moe(layer.moe_config)
    if any(getattr(config, name, None) is not None for name in (
        "kv_cache_scheme", "transform_config", "online_quantization_config",
    )):
        raise ValueError("DeepSeek AITER does not admit CT KV/transform/online quantization")
    config._add_fused_moe_to_target_scheme_map()
    schemes = [
        config.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}")
        for expert in range(layer.moe_config.num_logical_experts)
        for projection in (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name,
                           layer.ckpt_down_proj_name)
    ]
    if all(scheme is None for scheme in schemes):
        return None
    if schemes[0] is None or any(scheme != schemes[0] for scheme in schemes[1:]):
        raise ValueError("DeepSeek AITER requires identical non-ignored expert schemes")
    scheme = schemes[0]
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    if not (
        weight is not None and activation is not None
        and scheme["format"] == "float-quantized" and scheme.get("output_activations") is None
        and weight.type == activation.type == "float"
        and weight.num_bits == activation.num_bits == 8
        and weight.strategy == "channel" and activation.strategy == "token"
        and weight.symmetric and activation.symmetric
        and not weight.dynamic and activation.dynamic
        and weight.block_structure is None and activation.block_structure is None
    ):
        raise ValueError("DeepSeek AITER requires channel-FP8 weights and dynamic token-FP8 input")
    require_resident_experts()
    return DeepseekV3ChannelMethod(weight, activation, layer.moe_config)


@lru_cache(maxsize=512)
def _config(device, geometry, *, use_shuffle=True, solution_type=None):
    return native.get_config(geometry, use_shuffle=use_shuffle, solution_type=solution_type)


class DeepseekV3ChannelExperts(AiterFp8ChannelExperts):
    @staticmethod
    def _supports_current_device():
        return is_hcu_gfx938()

    @staticmethod
    def _supports_parallel_config(parallel):
        return (parallel.tp_size == 8 and parallel.dp_size == 1
                and parallel.pcp_size == 1 and not parallel.use_ep)

    def __init__(self, moe_config, quant_config):
        validate_moe(moe_config)
        super().__init__(moe_config, quant_config)
        self.prepared = None

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        policy.check_health()
        if (
            activation != MoEActivation.SILU or global_num_experts != 256
            or expert_map is not None or a1q_scale is not None or a2_scale is not None
            or expert_tokens_meta is not None or apply_router_weight_on_input
        ):
            raise ValueError("DeepSeek AITER input/routing mode is unsupported")
        if self.prepared is None:
            raise RuntimeError("DeepSeek AITER weights have not been prepared")
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale,
                                         self.quant_config.w2_scale))
        tokens = hidden_states.shape[0]
        if tokens == 0:
            return
        selected = _config(hidden_states.device, problem(tokens))
        native.run(hidden_states, topk_weights, topk_ids, self.prepared,
                   selected, output=output)


class DeepseekV3ChannelMethod(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, weight_quant, input_quant, moe):
        validate_moe(moe)
        require_resident_experts()
        require_update_preflight()
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = weight_quant, input_quant
        self.weight_block_size = None
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = DeepseekV3ChannelExperts
        self.prepared = None

    def validate_weight_update(self, layer, *, operation):
        if operation == "kernel_reload":
            raise RuntimeError("DeepSeek AITER requires checkpoint reload to rebind prepared weights")
        return super().validate_weight_update(layer, operation=operation)

    def process_weights_after_loading(self, layer):
        policy.check_health()
        require_resident_experts()
        if not is_hcu_gfx938():
            raise ValueError("DeepSeek channel-FP8 AITER requires genuine gfx938 HCU")
        if (
            layer.apply_router_weight_on_input or layer.expert_map is not None
            or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
            or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
            or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
        ):
            raise ValueError("DeepSeek AITER does not admit clamped/custom SwiGLU")
        tensors = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
                   layer.w2_weight_scale)
        if self.prepared is not None and self.prepared.is_current(tensors):
            return
        selected = _config(tensors[0].device, problem(1))
        self.prepared = native.prepare_weights(*tensors, selected).copy_into(tensors)
        from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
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
