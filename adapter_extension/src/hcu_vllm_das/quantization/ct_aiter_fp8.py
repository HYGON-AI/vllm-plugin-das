# SPDX-License-Identifier: Apache-2.0
"""Explicit HCU AITER for ordinary, resident CT channel-FP8 routed experts."""
from copy import copy
from dataclasses import replace

import torch
from hcu_adapter.bridges.vllm_capabilities import use_local_aiter_moe
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterFp8ChannelExperts
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    Fp8MoEKernelOracle, Fp8MoeBackend, make_fp8_moe_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8StaticChannelSym

from ..adapter_api import adapter_module
from ..moe import aiter_fp8
from ..moe.aiter_plans import resolve_gemm1_limit
from ..moe.int8_asm import _prepare_sorting_routes
from ..moe.packed_reload import require_update_preflight
from ..slimquant_routes import prepare_packed_provider_inputs
from . import deepseek_v3_fp8_policy as policy
from .channel_fp8_linear import is_channel_fp8
from .packed_names import expert_pair

logger = init_logger(__name__)
_FP8_WEIGHT_ARCH = "gfx938"


def _supported_device():
    from vllm.platforms import current_platform

    if current_platform.device_name != "hcu" or not torch.version.hip or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    # FP8 weights have a narrower qualification than the common AITER policy.
    return arch == _FP8_WEIGHT_ARCH and use_local_aiter_moe(arch, "aiter")


def _parallel_supported(p):
    if (p.dp_size != 1 or p.pcp_size != 1 or p.sp_size != 1 or p.enable_eplb
            or getattr(p, "use_passthrough_all2all", False)
            or not 0 <= p.tp_rank < p.tp_size):
        return False
    # For TP+EP Core gives each rank whole experts and reduces their outputs.
    if p.use_ep:
        return p.tp_size == 1 and p.ep_size > 1 and 0 <= p.ep_rank < p.ep_size
    return p.ep_size == 1


def _validate_expert_map(moe, expert_map, device, *, check_values=True):
    p = moe.moe_parallel_config
    if not p.use_ep:
        if expert_map is not None:
            raise ValueError("Unexpected AITER channel FP8 expert map without EP")
        return
    if (not isinstance(expert_map, torch.Tensor) or expert_map.shape != (moe.num_experts,)
            or expert_map.dtype != torch.int32 or not expert_map.is_contiguous()
            or expert_map.device != device):
        raise ValueError("AITER channel FP8 EP requires a contiguous int32 expert map on the worker")
    # Compare values only at load time, never synchronize inside a captured forward.
    if check_values:
        local = moe.num_local_experts
        start = p.ep_rank * local
        expected = torch.full_like(expert_map, -1)
        expected[start:start + local] = torch.arange(local, dtype=torch.int32, device=device)
        if not torch.equal(expert_map, expected):
            raise ValueError("AITER channel FP8 EP requires the canonical linear expert map")


_MISSING = object()


def _expert_rules(config, layer):
    """Keep CT subclass name remapping and ignores in the same lookup."""
    # Core can already have added RoutedExperts on an earlier layer. A real
    # class target takes precedence even if its scheme equals Linear's.
    targets = config.target_scheme_map
    declared = any("RoutedExperts" in group["targets"]
                   for group in (config.config or {}).get("config_groups", {}).values())
    inferred = (not declared and "Linear" in targets
                and targets.get("RoutedExperts") is targets["Linear"])
    direct = copy(config)
    # Core writes the default format back to the selected dict.
    direct.target_scheme_map = rules = {
        key: dict(value, format=value.get("format") or config.quant_format)
        for key, value in targets.items()
    }
    direct.packed_modules_mapping = {}  # never collapse shards into shard zero
    candidate = next((s for s in rules.values() if is_channel_fp8(s)), None)
    if candidate is None:
        return None
    if inferred:
        del rules["RoutedExperts"]
    # Check each spelling separately after CT subclass remapping. Core's
    # packed check would see only one spelling for each logical shard.
    probe = copy(direct)
    # CT tries paths before class names. Mark the first class match by
    # identity, including when the checkpoint has a class-name regex.
    cls = type(layer).__name__
    fallback = dict(candidate)
    probe.target_scheme_map = {cls: fallback}
    probe.target_scheme_map.update((k, v) for k, v in rules.items() if k != cls)

    def lookup(name, *, alias=None):
        if alias is not None:
            primary = probe.get_scheme_dict(layer, name)
            alternate = probe.get_scheme_dict(layer, alias)
            if primary is not fallback:
                if alternate is not fallback and primary != alternate:
                    raise ValueError(f"conflicting expert rules for {name} and {alias}")
                return primary
            if alternate is not fallback:
                return alternate
            # Neither spelling has a path rule. Keep the real class
            # default, if declared, or proceed to the stacked lookup.
        scheme = direct.get_scheme_dict(layer, name)
        if scheme is None:
            if probe.get_scheme_dict(layer, name) is None:
                return None
            return _MISSING
        return scheme

    def ignored(name):
        return probe.get_scheme_dict(layer, name) is None

    return direct, lookup, ignored


def resolved_expert_config(config, layer, prefix):
    """Resolve one fused layer without exposing its Linear default to Core again."""
    names = (layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name)
    projections = tuple(name for name in names if name is not None)
    fused, shards = expert_pair(config.packed_modules_mapping, prefix, *names[:2])
    query = _expert_rules(config, layer)
    if not projections or query is None:
        return None
    direct, lookup, ignored = query
    aliases = dict(zip(names[:2], shards)) if shards and len(shards) == 2 else {}
    stacked = {}

    def projection(parent, proj):
        # Check both spellings in the same expert and the same checkpoint
        # coordinates (including draft-layer renames) before using defaults.
        alias = aliases.get(proj, proj)
        return lookup(f"{parent}.{proj}", alias=f"{parent}.{alias}" if alias != proj else None)

    def resolve(proj):
        if fused and proj in names[:2]:
            # A fused declaration wins over shard targets, never exclusions.
            # Resolve both spellings once per stacked projection, not per expert.
            if fused not in stacked:
                stacked[fused] = lookup(f"{prefix}.{fused}")
            if stacked[fused] is not _MISSING:
                if stacked[fused] is not None and config.ignore and any(
                    ignored(f"{prefix}.{name}") for name in {proj, aliases.get(proj, proj)}
                ):
                    return None
                return stacked[fused]
        return projection(prefix, proj)

    scheme = _MISSING
    for index in range(layer.moe_config.num_logical_experts):
        for proj in projections:
            current = projection(f"{prefix}.{index}", proj)
            if current is _MISSING:
                if proj not in stacked:
                    stacked[proj] = resolve(proj)
                current = stacked[proj]
                if current is _MISSING:
                    current = direct.target_scheme_map.get("Linear")
            if scheme is _MISSING:
                scheme = current
            elif current != scheme:
                raise ValueError("AITER channel FP8 requires uniform, non-ignored expert projections")
    if scheme is _MISSING:
        return None
    # Core otherwise promotes Linear and retries stacked aliases against raw
    # MTP names. Use the verified class only for this projection group.
    direct.target_scheme_map = {} if scheme is None else {"RoutedExperts": scheme}
    direct.ignore = []
    return direct, scheme


def channel_method(config, layer, prefix):
    moe = layer.moe_config
    p = moe.moe_parallel_config
    try:
        resolve_gemm1_limit(moe, layer)
    except ValueError:
        return None  # Preserve Core dispatch for unsupported activations.
    if (moe.moe_backend != "aiter" or not _parallel_supported(p)
            or config.online_quantization_config is not None or config.transform_config is not None
            or config.kv_cache_scheme is not None or moe.in_dtype != torch.bfloat16
            or moe.activation != MoEActivation.SILU or not moe.is_act_and_mul
            or moe.has_bias or moe.is_lora_enabled or layer.apply_router_weight_on_input
            or moe.num_logical_experts != moe.num_experts
            or moe.num_experts != moe.num_local_experts * p.ep_size
            or not 0 < moe.experts_per_token <= moe.num_local_experts
            or (p.use_ep and layer.expert_placement_strategy != "linear")
            or moe.hidden_dim != moe.hidden_dim_unpadded
            or moe.intermediate_size_per_partition != moe.intermediate_size_per_partition_unpadded
            or moe.require_partial_expert_execution or moe.is_fused_shared_expert_requested
            or any(getattr(obj, name, None) is not None for obj in (layer, moe)
                   for name in ("swiglu_alpha", "swiglu_beta"))
            or adapter_module("kill_switch").op_disabled("vllm_aiter_fp8_moe")
            or not _supported_device() or AiterFp8ChannelExperts._supports_current_device()
            or Fp8MoEKernelOracle.maybe_skip_for_requantization_source() is not None):
        return None
    context = get_current_vllm_config_or_none()
    # Pipeline stages own disjoint layers. Expert ownership is local to the
    # stage and is checked against the TP/EP layout above.
    if context is None or context.load_config.load_format not in ("auto", "safetensors"):
        return None
    offload = context.offload_config
    if offload and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        return None
    resolved = resolved_expert_config(config, layer, prefix)
    if resolved is None:
        return None
    scoped, scheme = resolved
    if not is_channel_fp8(scheme):
        return CompressedTensorsMoEMethod.get_moe_method(scoped, layer, layer_name=prefix)
    return CTChannelFp8Method(scheme, moe, context.compilation_config.cudagraph_capture_sizes)


def channel_megamoe_method(config, layer, prefix):
    """Select unified DeepGEMM MegaMoE for eligible CT Channel-FP8 EP layers."""
    moe = layer.moe_config
    if (
        moe.moe_backend != "deep_gemm_mega_moe"
        or config.online_quantization_config is not None
        or config.transform_config is not None
        or config.kv_cache_scheme is not None
    ):
        return None
    from ..moe.deepgemm_megamoe import (
        HcuDeepGemmMegaMoEMethod,
        supports_deepgemm_megamoe,
    )

    if not supports_deepgemm_megamoe(moe, quant_mode="fp8", layer=layer):
        return None
    resolved = resolved_expert_config(config, layer, prefix)
    if resolved is None:
        return None
    _, scheme = resolved
    if not is_channel_fp8(scheme):
        return None
    return HcuDeepGemmMegaMoEMethod(
        scheme["weights"],
        scheme["input_activations"],
        moe,
        prefix,
        quant_mode="fp8",
    )


def _plan(problem, tokens):
    return aiter_fp8.shared_config(replace(problem, tokens=tokens), solution_type=None)


class CTChannelFp8Experts(AiterFp8ChannelExperts):
    # Core's ROCm AITER uses a binary ownership mask. The HCU sorter needs local IDs.
    consumes_expert_mask = False
    _supports_current_device = staticmethod(_supported_device)
    _supports_parallel_config = staticmethod(_parallel_supported)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        if (activation != MoEActivation.SILU or global_num_experts != self.moe_config.num_experts
                or a1q_scale is not None or a2_scale is not None
                or expert_tokens_meta is not None or apply_router_weight_on_input):
            raise ValueError("Unsupported AITER channel FP8 routing or activation")
        _validate_expert_map(self.moe_config, expert_map, hidden_states.device, check_values=False)
        self.prepared.validate_bindings((w1, w2, self.quant_config.w1_scale, self.quant_config.w2_scale))
        tokens = hidden_states.shape[0]
        if not tokens:
            return
        if expert_map is not None:
            if (hidden_states.shape != (tokens, self.problem.k) or hidden_states.dtype != self.problem.dtype
                    or topk_ids.shape != (tokens, self.problem.topk) or topk_weights.shape != topk_ids.shape
                    or topk_ids.dtype not in (torch.int32, torch.int64)
                    or topk_weights.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or topk_ids.device != hidden_states.device or topk_weights.device != hidden_states.device):
                raise ValueError("Invalid AITER channel FP8 EP routing tensors")
            local_ids, _ = _prepare_sorting_routes(
                topk_ids.contiguous(), expert_map, global_num_experts, self.problem.experts)
            # Each remote slot needs a distinct unused ID and zero weight. The
            # shared helper also clears padded / all-remote rows before quantization.
            hidden_states, topk_weights, topk_ids = prepare_packed_provider_inputs(
                hidden_states, topk_weights, local_ids)
        aiter_fp8.run(hidden_states, topk_weights, topk_ids, self.prepared,
                      _plan(self.problem, tokens), output=output)


class CTChannelFp8Method(CompressedTensorsW8A8Fp8MoEMethod):
    def __init__(self, scheme, moe, sizes):
        require_update_preflight()
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant, self.input_quant = scheme["weights"], scheme["input_activations"]
        self.weight_block_size = None
        self.weight_quant_key = kFp8StaticChannelSym
        self.block_quant = self.static_input_scales = False
        self.fp8_backend = Fp8MoeBackend.AITER
        self.experts_cls = CTChannelFp8Experts
        self.problem = aiter_fp8.Problem(
            1, moe.num_local_experts, 2 * moe.intermediate_size_per_partition,
            moe.hidden_dim, moe.hidden_dim, moe.experts_per_token, moe.in_dtype,
            gemm1_limit=resolve_gemm1_limit(moe), architecture=_FP8_WEIGHT_ARCH,
        )
        self._sizes = tuple(sizes or ())
        self.prepared = None

    def validate_weight_update(self, layer, *, operation):
        raise NotImplementedError(f"AITER channel FP8 requires restart for {operation}")

    def process_weights_after_loading(self, layer):
        policy.check_health()
        weights = (layer.w13_weight, layer.w2_weight, layer.w13_weight_scale, layer.w2_weight_scale)
        if not _supported_device() or weights[0].device.index != torch.cuda.current_device():
            raise ValueError("AITER channel FP8 requires resident local weights")
        _validate_expert_map(self.moe, layer.expert_map, weights[0].device)
        if self.prepared is not None:
            self.prepared.validate_bindings(weights)
            return
        selected = _plan(self.problem, 1)
        for tokens in (self.moe.max_num_tokens, *self._sizes):
            if (1 < tokens <= self.moe.max_num_tokens
                    and _plan(self.problem, tokens).layout_key != selected.layout_key):
                raise ValueError(f"Incompatible AITER channel FP8 layout at M={tokens}")
        quant = self.get_fused_moe_quant_config(layer)
        kernel = make_fp8_moe_kernel(
            quant, self.moe, self.experts_cls, self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        experts = kernel.fused_experts
        if experts.activation_config.clamp_limit != self.problem.gemm1_limit:
            raise ValueError("AITER channel FP8 activation limit differs from Core")
        # Commit the in-place layout only after validating Core's activation.
        prepared = aiter_fp8.prepare_weights(*weights, selected).copy_into(weights)
        experts.problem, experts.prepared = self.problem, prepared
        self.moe_quant_config, self.moe_kernel, self.prepared = quant, kernel, prepared
        logger.info_once("HCU CT channel FP8 AITER prepared E=%d H=%d I=%d topk=%d TP=%d EP=%d (%s)",
                         self.problem.experts, self.problem.k, self.problem.n1 // 2,
                         self.problem.topk, self.moe.tp_size, self.moe.ep_size, selected.provenance)
