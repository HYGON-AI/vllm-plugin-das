"""Named INT8 ASM experts retaining Core CT loading and prepare/finalize."""

import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kInt8DynamicTokenSym, kInt8StaticChannelSym,
)


def _device_architecture(device=None):
    try:
        if device is None:
            device = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device)
        return properties.gcnArchName.strip().split(':', 1)[0]
    except (AttributeError, AssertionError, RuntimeError, ValueError):
        return None


def _parallel_supported(p):
    # PassThrough declares output reduced; this expert delegates AR to Core.
    if (p.use_passthrough_all2all or p.enable_eplb or p.dp_size != 1
            or p.pcp_size != 1 or p.is_sequence_parallel):
        return False
    return not p.use_ep or (p.ep_size in (2, 4, 8) and p.tp_size == 1
                           and p.all2all_backend == "allgather_reducescatter")


def is_deepseek_v4_clamped_profile(config):
    parallel = config.moe_parallel_config
    return (
        parallel.use_ep and parallel.ep_size == 8 and parallel.tp_size == 1
        and config.in_dtype == torch.bfloat16
        and (config.num_experts, config.num_logical_experts,
             config.num_local_experts, config.hidden_dim,
             config.intermediate_size_per_partition, config.experts_per_token)
        == (256, 256, 32, 4096, 2048, 6)
        and config.routing_method == RoutingMethodType.DeepseekV4
        and config.swiglu_limit == 10
    )


def _channel_clamp_supported(m):
    """Core owns routing. Query AITER with the actual local shard at dispatch."""
    p = m.moe_parallel_config
    return (
        m.swiglu_limit == 10 and m.moe_backend == 'aiter'
        and m.in_dtype == torch.bfloat16
        and m.routing_method == RoutingMethodType.DeepSeekV3
        and 0 <= p.ep_rank < p.ep_size and 0 <= p.tp_rank < p.tp_size
        and (p.use_ep or p.ep_size == 1)
        and m.num_local_experts * p.ep_size == m.num_experts == m.num_logical_experts
        and 0 < m.experts_per_token <= m.num_experts
        and m.hidden_dim > 0 and m.intermediate_size_per_partition > 0
        and m.intermediate_size_per_partition * p.tp_size == m.intermediate_size
    )


_CHANNEL_INT8_2048_EP4 = (4, 256, 256, 64, 2048, 512, 8)
_QWEN3_235B_EP4 = (4, 128, 128, 32, 4096, 1536, 8)


def _ep_geometry(m):
    return (m.moe_parallel_config.ep_size, m.num_experts, m.num_logical_experts,
            m.num_local_experts, m.hidden_dim, m.intermediate_size_per_partition,
            m.experts_per_token)


def config_rejection(config):
    m = config
    if m.in_dtype not in (torch.bfloat16, torch.float16):
        return 'INT8 ASM requires BF16/FP16 inputs'
    if m.activation is not MoEActivation.SILU or not m.is_act_and_mul:
        return 'INT8 ASM currently supports gated SiLU only'
    if m.has_bias or m.is_lora_enabled or getattr(m, 'apply_router_weight_on_input', False):
        return 'INT8 ASM does not support bias, LoRA or router-weight-on-input'
    p = m.moe_parallel_config
    clamped = is_deepseek_v4_clamped_profile(m) or _channel_clamp_supported(m)
    if not _parallel_supported(p):
        return 'INT8 ASM topology is not validated (TP-only EP2/EP4/EP8 with allgather_reducescatter or ordinary TP)'
    if m.swiglu_limit not in (None, 0.0):
        if not clamped or _device_architecture() not in ('gfx936', 'gfx938'):
            return 'INT8 ASM activation parameters are unsupported'
        if m.elastic_ep_max_dp_size not in (None, 1):
            return 'INT8 clamp10 does not support elastic EP'
    elif p.use_ep:
        geometry = _ep_geometry(m)
        profiles = {
            (2, 256, 256, 128, 2048, 512, 8),
            (8, 256, 256, 32, 4096, 2048, 8),
            (8, 192, 192, 24, 4096, 1536, 8),
            (8, 256, 256, 32, 3072, 1536, 8),
        }
        bw1000_qwen = geometry in {
            _CHANNEL_INT8_2048_EP4,
            (4, 256, 256, 64, 3072, 1024, 8),
            _QWEN3_235B_EP4,
            (8, 512, 512, 64, 4096, 1024, 10),
            (8, 160, 160, 20, 6144, 2560, 8),  # Qwen3-Coder-480B W8A8
        }
        if bw1000_qwen and (m.moe_backend != 'aiter' or not 0 <= p.ep_rank < p.ep_size):
            return 'BW1000 INT8 Qwen EP requires explicit AITER and a valid EP rank'
        if (m.in_dtype != torch.bfloat16 or m.elastic_ep_max_dp_size not in (None, 1)
                or not (geometry in profiles or bw1000_qwen)):
            return 'INT8 EP requires a qualified BF16 EP2, EP4 or EP8 geometry'
        arches = ('gfx936',) if bw1000_qwen or m.num_experts == 192 else ('gfx936', 'gfx938')
        if _device_architecture() not in arches:
            return 'INT8 EP worker architecture is not qualified for this profile'
    if (getattr(m, 'is_fused_shared_expert_requested', False)
            or getattr(m, 'aiter_fmoe_shared_expert_enabled', False)):
        return 'INT8 ASM shared expert fusion is not validated'
    if (m.hidden_dim != m.hidden_dim_unpadded
            or m.intermediate_size_per_partition != m.intermediate_size_per_partition_unpadded
            or m.intermediate_pad not in (None, 0) or m.tp_shard_with_padding):
        return 'INT8 ASM padded weight storage is unsupported'
    if any(value is not None for value in (
        m.swiglu_alpha, m.swiglu_beta, m.activation_situ_beta, m.activation_situ_linear_beta,
    )):
        return 'INT8 ASM activation parameters are unsupported'
    return None


def _require_active():
    # Host check stays outside the owner lock; owner health never calls the host.
    from hcu_adapter.bridges.vllm import require_extension_healthy
    from hcu_vllm_das.int8_activation import CAPABILITY, require_published
    require_extension_healthy(CAPABILITY)
    return require_published()


def convert_weights(*, w13, w2, layer=None, w13_scale=None):
    _require_active()
    for weight in (w13, w2):
        if (weight.dtype != torch.int8 or weight.ndim != 3 or not weight.is_contiguous()
                or getattr(weight, 'is_shuffled', False)
                or getattr(weight, 'weight_layout', 'raw') not in (None, 'raw')):
            raise ValueError('INT8 ASM requires canonical contiguous raw INT8 weights')
    return w13, w2


class HcuAiterInt8Experts(mk.FusedMoEExpertsModular):
    consumes_expert_mask = False
    required_vendor_solution: str | None = None
    _tp_layout = None

    def process_weights_after_loading(self, layer):
        if self.required_vendor_solution is None and not self.moe_config.moe_parallel_config.use_ep:
            from .int8_moec import prepare

            self._tp_layout = prepare(self.moe_config, layer)

    def __init__(self, moe_config, quant_config):
        published_architecture = _require_active()
        if _device_architecture() != published_architecture:
            raise ValueError('INT8 ASM worker device differs from the published provider architecture')
        reason = config_rejection(moe_config)
        if reason or not quant_config.use_int8_w8a8 or not quant_config.per_act_token_quant:
            raise ValueError(reason or 'INT8 ASM requires dynamic token INT8 W8A8')
        if any(getattr(quant_config, name) is not None for name in (
            'w1_bias', 'w2_bias', 'w1_zp', 'w2_zp', 'a1_scale', 'a2_scale',
        )):
            raise ValueError('INT8 ASM requires symmetric weights/dynamic activations without bias')
        super().__init__(moe_config, quant_config)
        self._triton_fallback = None
        if published_architecture != 'gfx936':
            return
        from . import minimax_int8_boltops

        if minimax_int8_boltops.target_geometry(moe_config, published_architecture):
            from vllm.config import get_current_vllm_config
            from ..int8_activation import check_minimax_fp32_request

            vllm_config = get_current_vllm_config()
            model_config = vllm_config.model_config
            hf_config = getattr(model_config, 'hf_config', None)
            check_minimax_fp32_request()
            if (minimax_int8_boltops.enabled_for_model(hf_config)
                    and vllm_config.parallel_config.expert_placement_strategy == 'linear'):
                self._triton_fallback = minimax_int8_boltops.prepare()

    @staticmethod
    def is_supported_config(cls, moe_config, weight_key, activation_key, activation_format):
        reason = config_rejection(moe_config)
        if reason:
            return False, reason
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format,
        )

    @staticmethod
    def _supports_current_device():
        published_architecture = _require_active()
        return _device_architecture() == published_architecture

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_activation(activation):
        return activation is MoEActivation.SILU

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return weight_key == kInt8StaticChannelSym and activation_key == kInt8DynamicTokenSym

    @staticmethod
    def _supports_parallel_config(p):
        return _parallel_supported(p)

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self):
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts,
                         expert_tokens_meta, activation):
        return (0,), (0,), (M, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
              global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
              workspace2, expert_tokens_meta, apply_router_weight_on_input):
        published_architecture = _require_active()
        tensor_architecture = _device_architecture(hidden_states.device)
        if tensor_architecture is None or tensor_architecture != published_architecture:
            raise ValueError('INT8 ASM tensor device differs from the published provider architecture')
        if (expert_tokens_meta is not None or apply_router_weight_on_input
                or a1q_scale is not None or a2_scale is not None
                or global_num_experts != self.moe_config.num_experts):
            raise ValueError('INT8 ASM received an unsupported routing/quantization contract')
        ep = self.moe_config.moe_parallel_config.use_ep
        if ep:
            if (tensor_architecture not in ('gfx936', 'gfx938')
                    or not isinstance(expert_map, torch.Tensor) or expert_map.ndim != 1
                    or expert_map.numel() != global_num_experts
                    or expert_map.dtype != torch.int32 or not expert_map.is_contiguous()
                    or expert_map.device != hidden_states.device
                    or tuple(w1.shape) != (self.moe_config.num_local_experts,
                        2 * self.moe_config.intermediate_size_per_partition, self.moe_config.hidden_dim)
                    or tuple(w2.shape) != (self.moe_config.num_local_experts,
                        self.moe_config.hidden_dim, self.moe_config.intermediate_size_per_partition)
                    or hidden_states.ndim != 2 or hidden_states.shape[1] != self.moe_config.hidden_dim
                    or hidden_states.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
                    or tuple(topk_ids.shape) != (hidden_states.shape[0], self.moe_config.experts_per_token)):
                raise ValueError('INT8 ASM received an unsupported EP routing contract')
        elif expert_map is not None:
            raise ValueError('INT8 ASM received an unexpected non-EP routing map')
        tp_layout = getattr(self, '_tp_layout', None)
        if tp_layout is not None and not hidden_states.shape[0]:
            return
        if tp_layout is not None and tp_layout.solution is not None:
            output.copy_(tp_layout.apply(
                hidden_states, w1, w2, topk_weights, topk_ids, self.quant_config))
            return
        from .fused_moe_aiter import apply_aiter_int8_moe
        result = apply_aiter_int8_moe(
            hidden_states=hidden_states, w1=w1, w2=w2, topk_weights=topk_weights,
            topk_ids=topk_ids, moe_config=self.moe_config, quant_config=self.quant_config,
            activation=activation, expert_map=expert_map, output_dtype=output.dtype,
            # Ordinary CT TP uses AITER's automatic plan. Preserve the qualified
            # raw ASM profiles, IPC owner and clamped activation paths.
            tp_layout=tp_layout,
            asm_only=tp_layout is None and self.required_vendor_solution is None and not (
                (ep and self.moe_config.moe_parallel_config.ep_size == 8
                 and self.moe_config.hidden_dim != 3072)
                # Local EP4 weights have a raw AITER Triton plan but no ASM plan.
                or (ep and _ep_geometry(self.moe_config) == _QWEN3_235B_EP4)
                or self.moe_config.swiglu_limit == 10
            ),
            required_vendor_solution=self.required_vendor_solution,
            allow_ep_global_profile=ep and (
                self.moe_config.moe_parallel_config.ep_size == 2
                or _ep_geometry(self.moe_config) == _CHANNEL_INT8_2048_EP4
            ),
            output=output,
            fallback_impl=self._triton_fallback,
        )
        if result is not output:
            output.copy_(result)
