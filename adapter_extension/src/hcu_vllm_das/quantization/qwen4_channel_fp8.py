# SPDX-License-Identifier: Apache-2.0
"""Raw channel-FP8 AITER experts for Qwen4 Flash Next TP2 on gfx938."""

import torch
from compressed_tensors.quantization import QuantizationStrategy, QuantizationType
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterFp8ChannelExperts,
    AiterUnquantizedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoeBackend,
    make_fp8_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8MoEMethod,
)
from ..strict_preload.host_weights import (
    get_host_weight_handle,
    is_exporting_host_weights,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEPinnedHostEmbedding,
    Qwen4ExpPLEUnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

from ..adapter_api import adapter_module
from ..moe import aiter_fp8
from ..qwen4_channel_fp8_activation import QUANTIZATION

logger = init_logger(__name__)
EXPERTS = 512
HIDDEN = 2560
LOCAL_INTERMEDIATE = 320
TOPK = 10
ARCHITECTURE = "gfx938"


def _is_gfx938():
    return (
        current_platform.device_name == "hcu"
        and torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(torch.cuda.current_device())
        .gcnArchName.split(":")[0] == ARCHITECTURE
    )


def _validate_moe(moe):
    parallel = moe.moe_parallel_config
    if not (
        moe.moe_backend == "aiter"
        and moe.in_dtype == torch.bfloat16
        and moe.activation == MoEActivation.SILU
        and moe.is_act_and_mul
        and not moe.has_bias
        and not moe.is_lora_enabled
        and parallel.tp_size == 2
        and parallel.dp_size == parallel.pcp_size == parallel.sp_size == 1
        and not parallel.use_ep
        and not parallel.enable_eplb
        and moe.num_logical_experts == EXPERTS
        and moe.experts_per_token == TOPK
        and moe.hidden_dim == HIDDEN
        and moe.intermediate_size_per_partition == LOCAL_INTERMEDIATE
    ):
        raise ValueError(
            "Qwen4 Flash Next requires AITER TP2 with BF16 SiLU, "
            "512 routed experts, top-10, H2560 and local I320"
        )


def _resolve(tokens):
    problem = aiter_fp8.Problem(
        tokens, EXPERTS, 2 * LOCAL_INTERMEDIATE, HIDDEN, HIDDEN, TOPK,
        torch.bfloat16, architecture=ARCHITECTURE,
    )
    config = aiter_fp8.get_config(problem, use_shuffle=False, solution_type=None)
    vendor = config.vendor_config
    if vendor.need_shuffle or vendor.need_shuffle_scale:
        raise ValueError("Qwen4 channel FP8 requires canonical AITER expert storage")
    return config


def _resolve_bf16(tokens):
    from aiter import moe as vendor

    found, config = vendor.get_aiter_moe_config(
        tokens, EXPERTS, 2 * LOCAL_INTERMEDIATE, HIDDEN, HIDDEN, TOPK, 0,
        torch.bfloat16, vendor.MoeQuantType.W16A16, activation="silu", gated=True,
        spec_sol_type=vendor.MoeSolutionType.TRITON, use_shuffle=0,
    )
    if (
        not found
        or config.quant_type != vendor.MoeQuantType.W16A16
        or config.solution_type != vendor.MoeSolutionType.TRITON
        or not isinstance(config.config, dict)
        or config.need_shuffle
        or config.need_shuffle_scale
        or config.dtype not in (None, torch.bfloat16)
    ):
        raise ValueError("AITER has no canonical BF16 config for Qwen4 Flash Next MTP")
    return config


def _validate_layer(layer):
    if not _is_gfx938():
        raise ValueError("Qwen4 Flash Next AITER requires gfx938 HCU")
    if (
        layer.apply_router_weight_on_input
        or layer.expert_map is not None
        or getattr(layer, "swiglu_alpha", None) not in (None, 1.0)
        or getattr(layer, "swiglu_beta", None) not in (None, 0.0)
        or getattr(layer, "swiglu_limit", None) not in (None, 0.0)
    ):
        raise ValueError("Unsupported Qwen4 Flash Next AITER routing or SwiGLU constants")


def _is_channel_fp8(scheme):
    weight = scheme.get("weights")
    activation = scheme.get("input_activations")
    return (
        weight is not None
        and activation is not None
        and scheme.get("format") == "float-quantized"
        and scheme.get("output_activations") is None
        and weight.type == activation.type == QuantizationType.FLOAT
        and weight.num_bits == activation.num_bits == 8
        and weight.strategy == QuantizationStrategy.CHANNEL
        and activation.strategy == QuantizationStrategy.TOKEN
        and weight.symmetric and activation.symmetric
        and not weight.dynamic and activation.dynamic is True
        and weight.block_structure is None and activation.block_structure is None
    )


class Qwen4ChannelFp8Config(CompressedTensorsConfig):
    @classmethod
    def get_name(cls):
        return QUANTIZATION

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, *, hf_config=None):
        if user_quant != QUANTIZATION or hf_config is None:
            return None
        if getattr(hf_config, "model_type", None) not in {
            "qwen4_exp", "qwen4_exp_text", "qwen4_exp_mtp",
        }:
            return None
        config = hf_config.get_text_config()
        if (
            hf_quant_cfg.get("quant_method") == "compressed-tensors"
            and hf_quant_cfg.get("format") == "float-quantized"
            and getattr(config, "hidden_size", None) == HIDDEN
            and getattr(config, "moe_intermediate_size", None) == 2 * LOCAL_INTERMEDIATE
            and getattr(config, "num_experts", None) == EXPERTS
            and getattr(config, "num_experts_per_tok", None) == TOPK
        ):
            return QUANTIZATION
        return None

    def get_embedding_method(self, prefix, embedding_method_base):
        config = get_current_vllm_config_or_none()
        if (
            config is not None
            and embedding_method_base is Qwen4ExpPLEEmbeddingMethod
            and prefix.endswith(".ple.ple_embedding.ngram_embedding")
        ):
            text_config = config.model_config.hf_text_config
            parts = int(getattr(text_config, "split_ngram_parts", 512))
            linear = torch.nn.Linear(1, 1, bias=False, device="meta")
            if parts > 0 and all(
                self.get_scheme_dict(linear, f"{prefix}.shard_{part}") is None
                for part in range(parts)
            ):
                return Qwen4Bf16PleMethod()
        return super().get_embedding_method(prefix, embedding_method_base)

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)

        self._add_fused_moe_to_target_scheme_map()
        projections = (
            layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name,
        )
        first = self.get_scheme_dict(layer, f"{prefix}.0.{projections[0]}")
        if any(
            self.get_scheme_dict(layer, f"{prefix}.{expert}.{projection}") != first
            for expert in range(layer.moe_config.num_logical_experts)
            for projection in projections
        ):
            raise ValueError("Qwen4 channel FP8 requires identical expert projection schemes")
        _validate_moe(layer.moe_config)
        if adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe"):
            raise ValueError("Qwen4 channel FP8 AITER operator is disabled")
        if first is None and "mtp" in prefix.split("."):
            return Qwen4MtpBf16Method(layer.moe_config)
        if first is None or not _is_channel_fp8(first):
            raise ValueError(
                "Qwen4 channel FP8 requires symmetric channel weights and dynamic token FP8 inputs"
            )
        return Qwen4ChannelFp8Method(
            first["weights"], first["input_activations"], layer.moe_config
        )


class Qwen4Bf16PleMethod(Qwen4ExpPLEUnquantizedEmbeddingMethod):
    """BF16 PLE through the Plugin pinned host weight transport."""

    supports_pre_processed_weights = True

    def create_weights(
        self, layer, input_size_per_partition, output_partition_sizes,
        input_size, output_size, params_dtype, **extra_weight_attrs,
    ):
        if params_dtype != torch.bfloat16:
            raise ValueError("Qwen4 Channel FP8 requires BF16 PLE tables")
        if isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding):
            config = get_current_vllm_config_or_none()
            # Set the pinned embedding's allocation mode before Core calls
            # allocate_embedding_weight and creates its initial UVA view.
            layer._host_weight_producer = is_exporting_host_weights()
            layer._host_weight_consumer = (
                config is not None
                and config.load_config.load_format == "ipc_cache"
                and torch.get_default_device().type == "meta"
            )
        super().create_weights(
            layer, input_size_per_partition, output_partition_sizes,
            input_size, output_size, params_dtype, **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer):
        if not isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding):
            return
        if is_weights_pre_processed():
            if not layer._host_weight_consumer or not layer.weight.is_pinned():
                raise RuntimeError("Qwen4 PLE requires a mapped pinned IPC weight")
            layer._uva_weight = get_accelerator_view_from_cpu_tensor(layer.weight)
            logger.info_once("Qwen4 IPC rebuilt the UVA view of the mapped BF16 PLE table")
        elif layer._host_weight_producer:
            if get_host_weight_handle(layer.weight) is None:
                raise RuntimeError("Qwen4 PLE producer has no pinned IPC weight handle")
            logger.info_once("Qwen4 preload exported a pinned BF16 PLE weight handle")


class Qwen4AiterExpertsMixin:
    @staticmethod
    def _supports_current_device():
        return _is_gfx938()

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        self.configs = {}

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
        expert_tokens_meta, apply_router_weight_on_input,
    ):
        if (
            activation != MoEActivation.SILU
            or global_num_experts != EXPERTS
            or expert_map is not None
            or a1q_scale is not None
            or a2_scale is not None
            or expert_tokens_meta is not None
            or apply_router_weight_on_input
        ):
            raise ValueError("Unsupported Qwen4 Flash Next AITER routing or activation")
        if hidden_states.shape[0]:
            self.run(output, hidden_states, w1, w2, topk_weights, topk_ids)


class Qwen4ChannelFp8Experts(Qwen4AiterExpertsMixin, AiterFp8ChannelExperts):
    prepared = None

    def run(self, output, hidden_states, w1, w2, topk_weights, topk_ids):
        if self.prepared is None:
            raise RuntimeError("Qwen4 channel FP8 AITER expert storage has not been bound")
        tokens = hidden_states.shape[0]
        self.prepared.validate_bindings(
            (w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale)
        )
        if tokens not in self.configs:
            self.configs[tokens] = _resolve(tokens)
        aiter_fp8.run(
            hidden_states, topk_weights, topk_ids, self.prepared,
            self.configs[tokens], output=output,
        )


class Qwen4MtpBf16Experts(Qwen4AiterExpertsMixin, AiterUnquantizedExperts):
    def run(self, output, hidden_states, w1, w2, topk_weights, topk_ids):
        from aiter import moe as vendor

        tokens = hidden_states.shape[0]
        if tokens not in self.configs:
            self.configs[tokens] = _resolve_bf16(tokens)
        result = vendor.aiter_moe(
            hidden_states, w1, w2, topk_weights.to(torch.float32),
            topk_ids.to(torch.int32), self.configs[tokens], activation="silu",
            global_num_experts=EXPERTS, output_dtype=torch.bfloat16,
        )
        output.copy_(result)


class Qwen4MtpBf16Method(UnquantizedFusedMoEMethod):
    supports_pre_processed_weights = True

    def __init__(self, moe):
        FusedMoEMethodBase.__init__(self, moe)
        self.unquantized_backend = UnquantizedMoeBackend.AITER
        self.experts_cls = Qwen4MtpBf16Experts

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config,
    ):
        # AITER's raw W16A16 solution accepts the original TP2 shard widths.
        return hidden_size, intermediate_size_per_partition

    def process_weights_after_loading(self, layer):
        _validate_layer(layer)
        w1, w2 = layer.w13_weight, layer.w2_weight
        if (
            tuple(w1.shape) != (EXPERTS, 2 * LOCAL_INTERMEDIATE, HIDDEN)
            or tuple(w2.shape) != (EXPERTS, HIDDEN, LOCAL_INTERMEDIATE)
            or w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16
            or not w1.is_contiguous() or not w2.is_contiguous()
        ):
            raise ValueError("Qwen4 MTP requires canonical BF16 expert tensors")
        selected = _resolve_bf16(1)
        self._init_moe_kernel(layer)
        self.moe_kernel.fused_experts.configs = {1: selected}
        logger.info_once(
            "Qwen4 MTP bound canonical BF16 tensors to AITER (%s)", selected.solution_type
        )


class Qwen4ChannelFp8Method(CompressedTensorsW8A8Fp8MoEMethod):
    # AITER uses the registered Core CT tensors directly. The IPC consumer
    # rebuilds the process-local kernel and binds its own mapped tensors.
    supports_pre_processed_weights = True

    def __init__(self, weight_quant, input_quant, moe):
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.weight_block_size = None
        self.block_quant = False
        self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = Qwen4ChannelFp8Experts

    def process_weights_after_loading(self, layer):
        _validate_layer(layer)
        selected = _resolve(1)
        prepared = aiter_fp8.prepare_weights(
            layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
            layer.w2_weight_scale, selected,
        )
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        self.moe_kernel = make_fp8_moe_kernel(
            self.moe_quant_config, self.moe, self.experts_cls, self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = self.moe_kernel.fused_experts
        experts.prepared = prepared
        experts.configs = {1: selected}
        logger.info_once(
            "Qwen4 channel FP8 bound canonical CT tensors to AITER (%s, %s)",
            selected.provenance, selected.vendor_config.solution_type,
        )
