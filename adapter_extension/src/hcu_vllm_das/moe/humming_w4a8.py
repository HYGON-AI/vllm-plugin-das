# SPDX-License-Identifier: Apache-2.0
"""Unified HCU Humming W4A8 MoE & MegaMoE method for CT and SlimQuant.

Keeps 4-bit weights packed on device (no INT4->INT8 memory doubling) and routes
explicit `--moe-backend humming` across all models, TP/EP/DP/PCP topologies, and
HCU architectures via Adapter's `humming_dtk`:
  - When `humming.ops.hip_megamoe` is installed and EP MegaMoE is eligible (and
    not disabled via `HCU_DISABLE_OPS=humming_megamoe`), registers a conforming
    internal reduced-output `FusedMoEKernel` backed by model-agnostic Humming
    MegaMoE prefill/decode IPC runners and packs W4A8 weights via
    `humming_dtk.pack_megamoe_w4a8` (supporting both CT `pack-quantized` and
    SlimQuant checkpoints).
  - Otherwise delegates to official vLLM Humming MoE experts
    (`HummingIndexedExperts`, `HummingGroupedExperts`,
    `BatchedHummingGroupedExperts`).
"""
from __future__ import annotations

import torch
from compressed_tensors.quantization import QuantizationArgs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    RoutedExperts,
    SharedExperts,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt4Static,
    kInt8DynamicTokenSym,
)

from ..adapter_api import adapter_module as _adapter_module
from ..quantization.ct_w4a8_weights import RawCTParameters

_MEGAMOE_SILU_ACTIVATIONS = frozenset({"silu", "swiglu"})
_MEGAMOE_SWIGLUOAI_ACTIVATIONS = frozenset({"swigluoai_uninterleave"})


def _device_architecture() -> str | None:
    detect = _adapter_module("bridges.vllm").detect_hcu()
    return detect.architecture if detect.detected else None


def _swiglu_params(
    moe: FusedMoEConfig, layer: torch.nn.Module | None = None
) -> tuple[float | None, float | None, float | None]:
    alpha = getattr(layer, "swiglu_alpha", None) if layer is not None else None
    if alpha is None:
        alpha = getattr(moe, "swiglu_alpha", None)
    beta = getattr(layer, "swiglu_beta", None) if layer is not None else None
    if beta is None:
        beta = getattr(moe, "swiglu_beta", None)
    limit = getattr(layer, "swiglu_limit", None) if layer is not None else None
    if limit is None:
        limit = getattr(moe, "swiglu_limit", None)
    return alpha, beta, limit


def _megamoe_activation_clamp_mode(
    moe: FusedMoEConfig, layer: torch.nn.Module | None = None
) -> str | None:
    """Map supported packed [gate, up] activations to MegaMoE clamp mode.

    Returns None for activations MegaMoE cannot execute (e.g. GELU, GELU_TANH,
    RELU2, SITU, SWIGLUSTEP, interleaved SWIGLUOAI, or non-gated activations)
    so callers cleanly fall back to ordinary Humming MoE experts.
    """
    act = getattr(moe, "activation", None)
    if act is None:
        return None
    act_name = getattr(act, "value", str(act)).lower()
    if act_name in _MEGAMOE_SWIGLUOAI_ACTIVATIONS:
        return "swigluoai"
    if act_name in _MEGAMOE_SILU_ACTIVATIONS:
        alpha, beta, limit = _swiglu_params(moe, layer)
        if alpha is not None or beta is not None or limit is not None:
            return "swigluoai"
        return "silu"
    return None


def _has_linear_ep_placement(
    moe: FusedMoEConfig, layer: torch.nn.Module | None = None
) -> bool:
    """Verify EP experts follow contiguous linear rank ownership expected by MegaMoE."""
    parallel = getattr(moe, "moe_parallel_config", None)
    if parallel is None:
        return False
    ep_size = int(getattr(parallel, "ep_size", 1) or 1)
    num_experts = int(getattr(moe, "num_experts", 0) or 0)
    if ep_size <= 1 or num_experts <= 0 or num_experts % ep_size != 0:
        return False
    if layer is None:
        return True

    local_experts = num_experts // ep_size

    placement = getattr(layer, "expert_placement_strategy", None)
    if placement is not None:
        placement_name = getattr(placement, "value", str(placement)).lower()
        if placement_name != "linear":
            return False

    local_num_experts = getattr(layer, "local_num_experts", None)
    if local_num_experts is not None and int(local_num_experts) != local_experts:
        return False

    for attr in ("w13_weight", "w13_weight_packed"):
        weight = getattr(layer, attr, None)
        if isinstance(weight, torch.Tensor) and weight.ndim >= 1:
            if int(weight.shape[0]) != local_experts:
                return False

    expert_map = getattr(layer, "_expert_map", None)
    if expert_map is None:
        expert_map = getattr(layer, "expert_map", None)
    if expert_map is not None:
        if (
            not isinstance(expert_map, torch.Tensor)
            or expert_map.ndim != 1
            or int(expert_map.numel()) != num_experts
        ):
            return False
        ep_rank = getattr(parallel, "ep_rank", None)
        if ep_rank is None:
            return False
        ep_rank = int(ep_rank)
        if not (0 <= ep_rank < ep_size):
            return False
        expected = torch.full(
            (num_experts,), -1, dtype=expert_map.dtype, device=expert_map.device
        )
        start = ep_rank * local_experts
        expected[start : start + local_experts] = torch.arange(
            local_experts, dtype=expert_map.dtype, device=expert_map.device
        )
        if not torch.equal(expert_map, expected):
            return False

    global_to_physical = getattr(layer, "expert_global_to_physical", None)
    if isinstance(global_to_physical, torch.Tensor):
        ident = torch.arange(
            num_experts,
            dtype=global_to_physical.dtype,
            device=global_to_physical.device,
        )
        if global_to_physical.shape != ident.shape or not torch.equal(
            global_to_physical, ident
        ):
            return False

    return True


def _synchronized_megamoe_max_tokens(
    moe: FusedMoEConfig, local_rows: int
) -> int | None:
    """Return a rank-synchronized max token count across EP peers, or None.

    Under DP/SP/PCP, local `x.shape[0]` can differ across EP participants
    (e.g. idle or decode-sized DP ranks paired with a prefill-sized peer).
    Prefer Core's synchronized `DPMetadata` (`local_sizes` inside
    `MoERunner._sequence_parallel_context()` or `num_tokens_across_dp_cpu`).
    If no synchronized descriptor is available on a potentially uneven EP
    topology, return None so every rank unconditionally selects the common
    prefill runner rather than branching on rank-local row counts.
    """
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    parallel = getattr(moe, "moe_parallel_config", None)
    dp_size = int(getattr(parallel, "dp_size", 1) or 1)
    pcp_size = int(getattr(parallel, "pcp_size", 1) or 1)
    is_sp = bool(getattr(parallel, "is_sequence_parallel", False))

    if is_forward_context_available():
        dp_meta = getattr(get_forward_context(), "dp_metadata", None)
        if dp_meta is not None:
            local_sizes = getattr(dp_meta, "local_sizes", None)
            if local_sizes:
                return max(int(s) for s in local_sizes)
            across_dp = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
            if across_dp is not None and across_dp.numel() > 0:
                raw_max = int(across_dp.max().item())
                if is_sp:
                    sp_size = max(int(getattr(moe, "sp_size", 1) or 1), 1)
                    return (raw_max + sp_size - 1) // sp_size
                return raw_max

    if dp_size > 1 or pcp_size > 1 or is_sp:
        return None

    return int(local_rows)


def supports_humming_w4a8_moe(scheme, moe: FusedMoEConfig) -> bool:
    """Model-agnostic eligibility check for `--moe-backend humming` W4A8 MoE."""
    caps = _adapter_module("bridges.vllm_capabilities")
    arch = _device_architecture()
    if not caps.use_local_humming(arch, moe.moe_backend):
        return False
    provider = _adapter_module("kernels.humming_dtk")
    ok, _ = provider.check_available(arch, weight_kind="w4a8")
    if not ok:
        return False
    if (
        moe.in_dtype not in (torch.bfloat16, torch.float16)
        or moe.has_bias
        or not moe.is_act_and_mul
        or moe.is_lora_enabled
    ):
        return False
    if scheme is not None:
        if not isinstance(scheme, dict):
            return False
        from ..quantization.ct_w4a8_schema import schema_matches

        def _field(obj, key, default=None):
            if obj is None:
                return default
            return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

        fmt = scheme.get("format")
        if fmt is not None and fmt != "pack-quantized":
            return False
        if scheme.get("output_activations"):
            return False
        weights = scheme.get("weights")
        inputs = scheme.get("input_activations")
        if not schema_matches(weights, inputs):
            return False
        if _field(inputs, "group_size") not in (None, -1):
            return False
        if any(
            _field(q, key) is not None
            for q in (weights, inputs)
            for key in ("actorder", "scale_dtype")
        ):
            return False
    return True


def _close_megamoe_supports_scope(
    fn,
    *,
    require_group: bool = False,
    require_role: bool = False,
    require_key: bool = False,
    require_collective: bool = False,
) -> bool:
    import inspect

    if not callable(fn):
        return False
    kwargs: dict[str, object] = {}
    if require_group:
        kwargs["group"] = None
    if require_role:
        kwargs["role"] = None
    if require_key:
        kwargs["key"] = None
    if require_collective:
        kwargs["collective"] = False
    try:
        inspect.signature(fn).bind(**kwargs)
    except (TypeError, ValueError):
        return False
    return True


def supports_humming_megamoe(
    moe: FusedMoEConfig, layer: torch.nn.Module | None = None
) -> bool:
    """Model-agnostic eligibility check for Humming native EP MegaMoE."""
    parallel = getattr(moe, "moe_parallel_config", None)
    if parallel is None or not getattr(parallel, "use_ep", False):
        return False
    if getattr(parallel, "ep_size", 1) <= 1 or getattr(parallel, "enable_eplb", False):
        return False
    if (
        moe.in_dtype != torch.bfloat16
        or moe.has_bias
        or not moe.is_act_and_mul
        or moe.is_lora_enabled
        or getattr(moe, "skip_final_all_reduce", False)
    ):
        return False
    if _megamoe_activation_clamp_mode(moe, layer) is None:
        return False
    if layer is not None and bool(getattr(layer, "apply_router_weight_on_input", False)):
        return False
    if not _has_linear_ep_placement(moe, layer):
        return False
    arch = _device_architecture()
    provider = _adapter_module("kernels.humming_dtk")
    if not bool(provider.megamoe_available(arch)):
        return False
    acquire_fn = getattr(provider, "acquire_megamoe_runner", None)
    close_fn = getattr(provider, "close_megamoe_runners", None)
    pack_fn = getattr(provider, "pack_megamoe_w4a8", None)
    if not (callable(acquire_fn) and callable(close_fn) and callable(pack_fn)):
        return False
    if not _close_megamoe_supports_scope(
        close_fn,
        require_group=True,
        require_role=True,
        require_key=True,
        require_collective=True,
    ):
        return False
    return True


def slimquant_bytes_to_humming_int32(packed: torch.Tensor) -> torch.Tensor:
    """Convert SlimQuant signed high-nibble-first INT8 [E,N,K/2] to CT/Humming INT32 [E,N,K/8].

    SlimQuant stores two signed two's-complement nibbles per byte with even K in
    the high nibble. Humming/CT pack-quantized INT32 stores 8 offset-binary
    nibbles (u = w + 8) per uint32 with even K in the low nibble.
    """
    if packed.dtype not in (torch.int8, torch.uint8) or packed.ndim != 3:
        raise ValueError("Expected SlimQuant packed bytes [E, N, K/2]")
    if packed.shape[-1] % 4 != 0:
        raise ValueError("SlimQuant K/2 must be divisible by 4 to pack into INT32")
    raw = packed.contiguous().view(torch.uint8)
    swapped = (((raw & 0x0F) << 4) | (raw >> 4)) ^ 0x88
    return swapped.view(torch.int32)


def humming_int32_to_slimquant_bytes(packed_i32: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `slimquant_bytes_to_humming_int32`: CT INT32 [E,N,K/8] -> INT8 [E,N,K/2].

    Used when packing compressed-tensors `pack-quantized` W4A8 weights into
    Humming MegaMoE (`prepare_slimquant_w4a8_n32`), which expects signed
    high-nibble-first INT8 bytes with scales in the INT8 (scale / 16) domain.
    """
    if packed_i32.dtype != torch.int32 or packed_i32.ndim != 3:
        raise ValueError("Expected CT/Humming packed INT32 weights [E, N, K/8]")
    raw = packed_i32.contiguous().view(torch.uint8) ^ 0x88
    swapped = ((raw & 0x0F) << 4) | (raw >> 4)
    return swapped.view(torch.int8)


class _HummingMegaMoEPrepareAndFinalize(PassThroughPrepareAndFinalize):
    """Pass-through prepare/finalize exposing MegaMoE EP communication semantics.

    Native MegaMoE owns both EP dispatch and EP combine/reduction internally, so
    Core's `MoERunner` must treat routed outputs as already reduced (skipping
    duplicate TP/EP all-reduce) and skip naive DP/EP dispatch/combine.
    """

    def __init__(self, ep_size: int):
        self._ep_size = max(int(ep_size), 1)

    def topk_indices_dtype(self) -> torch.dtype | None:
        return torch.int32

    def num_dispatchers(self) -> int:
        return self._ep_size

    def output_is_reduced(self) -> bool:
        return True

    def supports_async(self) -> bool:
        return False

    def supports_deferred_moe_finalize(self) -> bool:
        return False


class _HummingMegaMoEExperts(mk.FusedMoEExpertsModular):
    """Conforming internal `FusedMoEExpertsModular` wrapper for native MegaMoE."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        *,
        decode_runner,
        prefill_runner,
        decode_capacity: int,
        w13,
        w2,
    ):
        super().__init__(moe_config, quant_config)
        self.decode_runner = decode_runner
        self.prefill_runner = prefill_runner
        self.decode_capacity = int(decode_capacity)
        self.w13 = w13
        self.w2 = w2

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        arch = _device_architecture()
        provider = _adapter_module("kernels.humming_dtk")
        return bool(provider.megamoe_available(arch))

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kInt4Static and activation_key == kInt8DynamicTokenSym

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        act_name = getattr(activation, "value", str(activation)).lower()
        return (
            act_name in _MEGAMOE_SILU_ACTIVATIONS
            or act_name in _MEGAMOE_SWIGLUOAI_ACTIVATIONS
        )

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return bool(
            moe_parallel_config.use_ep
            and moe_parallel_config.ep_size > 1
            and not moe_parallel_config.enable_eplb
        )

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        ep_size = max(int(self.moe_config.moe_parallel_config.ep_size), 1)
        E = int(self.moe_config.num_experts) // ep_size
        M = int(a1.shape[0])
        N = 2 * int(self.moe_config.intermediate_size_per_partition)
        K = int(a1.shape[-1])
        top_k = int(topk_ids.shape[-1])
        return E, M, N, K, top_k

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # MegaMoE owns its IPC workspaces; only the final (M, K) output view is needed.
        return ((1,), (1,), (M, K))

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def run_megamoe(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        sync_max = _synchronized_megamoe_max_tokens(
            self.moe_config, int(hidden_states.shape[0])
        )
        if sync_max is not None and sync_max <= self.decode_capacity:
            return self.decode_runner(
                hidden_states,
                topk_ids,
                topk_weights,
                self.w13,
                self.w2,
                shared_out=None,
                rounds=1,
            )
        return self.prefill_runner(
            hidden_states,
            topk_ids,
            topk_weights,
            self.w13,
            self.w2,
            shared_out=None,
            global_max_tokens=sync_max,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        if apply_router_weight_on_input:
            raise ValueError(
                "Humming MegaMoE does not support apply_router_weight_on_input=True"
            )
        if not self._supports_activation(activation):
            raise ValueError(
                f"Humming MegaMoE does not support activation {activation!r}"
            )
        fused = self.run_megamoe(hidden_states, topk_ids, topk_weights)
        output.copy_(fused)
        return None


class HcuHummingChannelW4A8MoEMethod(FusedMoEMethodBase):
    """Packed per-channel INT4 x dynamic token INT8 MoE executed via Humming or Humming MegaMoE."""

    @classmethod
    def from_slimquant(
        cls,
        moe: FusedMoEConfig,
        prefix: str = "",
        *,
        quant_config=None,
    ) -> "HcuHummingChannelW4A8MoEMethod":
        """Construct the unified Humming W4A8 MoE method for any SlimQuant checkpoint."""
        return cls(
            None,
            None,
            moe,
            prefix,
            slimquant_format=True,
            quant_config=quant_config,
        )

    @staticmethod
    def close_megamoe(
        *,
        group=None,
        role: str | None = None,
        key=None,
        collective: bool = True,
    ) -> None:
        """Release cached Humming MegaMoE IPC workspaces (all, or filtered by group/role/key)."""
        import inspect

        provider = _adapter_module("kernels.humming_dtk")
        fn = getattr(provider, "close_megamoe_runners", None)
        if not callable(fn):
            raise RuntimeError(
                "Installed Humming adapter is missing callable close_megamoe_runners"
            )
        if not _close_megamoe_supports_scope(
            fn,
            require_group=group is not None,
            require_role=role is not None,
            require_key=key is not None,
            require_collective=not collective,
        ):
            raise RuntimeError(
                "Installed Humming adapter close_megamoe_runners cannot honor "
                f"requested cleanup scope (group={group is not None}, "
                f"role={role!r}, key={key is not None}, collective={collective})"
            )
        params = inspect.signature(fn).parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        call_kwargs: dict[str, object] = {}
        if group is not None:
            call_kwargs["group"] = group
        if role is not None:
            call_kwargs["role"] = role
        if key is not None:
            call_kwargs["key"] = key
        if has_var_kw or "collective" in params:
            call_kwargs["collective"] = bool(collective)
        # Validate exact argument binding before invoking so incompatible
        # providers fail closed without widening or silently dropping filters.
        try:
            inspect.signature(fn).bind(**call_kwargs)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Installed Humming adapter close_megamoe_runners rejected kwargs {sorted(call_kwargs)}"
            ) from exc
        fn(**call_kwargs)

    def __init__(
        self,
        weight_quant: QuantizationArgs | None,
        input_quant: QuantizationArgs | None,
        moe: FusedMoEConfig,
        prefix: str = "",
        *,
        slimquant_format: bool = False,
        quant_config=None,
    ):
        super().__init__(moe)
        self.quant_config = quant_config
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.prefix = prefix
        self.slimquant_format = slimquant_format
        self.packed: RawCTParameters | None = None
        self.experts_cls = None
        self.moe_kernel = None
        self._megamoe_active = False
        self._megamoe_experts: _HummingMegaMoEExperts | None = None
        self._megamoe_prefill = None
        self._megamoe_decode = None
        self._megamoe_decode_capacity = 128
        self._megamoe_w13 = None
        self._megamoe_w2 = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.moe.has_bias or not self.moe.is_act_and_mul:
            raise ValueError("Humming Channel W4A8 requires bias-free gated experts")
        if self.slimquant_format:
            from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
            from vllm.model_executor.utils import set_weight_attrs

            w13 = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // 2,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
            w2 = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // 2,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
            w13_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
                ),
                requires_grad=False,
            )
            w2_scale = torch.nn.Parameter(
                torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
                requires_grad=False,
            )
            for name, param in (("w13_weight", w13), ("w2_weight", w2)):
                set_weight_attrs(param, extra_weight_attrs)
                layer.register_parameter(name, param)
            scale_attrs = dict(extra_weight_attrs)
            scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value
            for name, param in (("w13_weight_scale", w13_scale), ("w2_weight_scale", w2_scale)):
                set_weight_attrs(param, scale_attrs)
                layer.register_parameter(name, param)
            self.packed = None
        else:
            self.packed = RawCTParameters(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                extra_weight_attrs["weight_loader"],
            )
        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def _setup_megamoe(self, layer: torch.nn.Module) -> None:
        from vllm.distributed import get_ep_group

        provider = _adapter_module("kernels.humming_dtk")
        arch = _device_architecture()

        clamp_mode = _megamoe_activation_clamp_mode(self.moe, layer)
        if clamp_mode is None:
            raise ValueError(
                f"Humming MegaMoE does not support activation {self.moe.activation!r}"
            )
        ep_group = get_ep_group()
        device_group = getattr(ep_group, "device_group", ep_group)
        cpu_group = getattr(ep_group, "cpu_group", None)
        alpha, beta, limit = _swiglu_params(self.moe, layer)

        # Register group-scoped collective cleanup before ep_group.destroy()
        # so unloading/recreating models or EP groups never leaks IPC arenas.
        if not getattr(ep_group, "_hcu_humming_megamoe_cleanup_bound", False):
            destroy_group = getattr(ep_group, "destroy", None)
            if callable(destroy_group):
                from contextlib import ExitStack

                def _destroy_with_megamoe():
                    with ExitStack() as cleanup:
                        cleanup.callback(destroy_group)
                        cleanup.callback(
                            HcuHummingChannelW4A8MoEMethod.close_megamoe,
                            group=device_group,
                        )

                ep_group.destroy = _destroy_with_megamoe
                ep_group._hcu_humming_megamoe_cleanup_bound = True

        max_tokens = max(int(getattr(self.moe, "max_num_tokens", 128) or 128), 1)
        decode_cap = min(max_tokens, 128)
        prefill_cap = max(max_tokens, decode_cap)

        common = dict(
            group=device_group,
            control_group=cpu_group,
            num_experts=int(self.moe.num_experts),
            topk=int(self.moe.experts_per_token),
            hidden=int(self.moe.hidden_dim),
            inter=int(self.moe.intermediate_size_per_partition),
            activation_clamp_mode=clamp_mode,
            activation_alpha=alpha,
            activation_beta=beta,
            activation_limit=limit,
            arch=arch,
        )
        # Helper to synchronize success/error across the EP group so no single
        # rank ever enters collective workspace creation or cleanup unilaterally.
        def _sync_ep_error(local_err: BaseException | None) -> list[str | None]:
            import torch.distributed as dist

            sync_group = cpu_group if cpu_group is not None else device_group
            err_text = None if local_err is None else f"{type(local_err).__name__}: {local_err}"
            if sync_group is None or not dist.is_initialized():
                return [err_text]
            try:
                world_size = dist.get_world_size(sync_group)
            except Exception:
                return [err_text]
            if world_size <= 1:
                return [err_text]
            statuses: list[str | None] = [None] * world_size
            with torch.inference_mode(False):
                dist.all_gather_object(statuses, err_text, group=sync_group)
            return statuses

        # Phase 1: complete all local weight conversion/packing BEFORE creating
        # any collective IPC workspaces. Synchronize status across EP ranks so
        # a single-rank local packing error aborts cleanly with zero IPC leaks.
        w13_packed = None
        w2_packed = None
        raw_param_names: tuple[str, ...] = ()
        pack_err: BaseException | None = None
        try:
            # Pack w13 then w2 sequentially so CT nibble conversion never holds
            # both temporary SlimQuant-byte buffers at once, and drop raw source
            # weight/scale parameters once native packing commits so layers do not
            # retain two full routed-weight copies on device.
            if self.slimquant_format:
                w13_packed = provider.pack_megamoe_w4a8(
                    layer.w13_weight.data, layer.w13_weight_scale.data.float(), arch=arch
                )
                w2_packed = provider.pack_megamoe_w4a8(
                    layer.w2_weight.data, layer.w2_weight_scale.data.float(), arch=arch
                )
                raw_param_names = (
                    "w13_weight",
                    "w2_weight",
                    "w13_weight_scale",
                    "w2_weight_scale",
                )
            else:
                w13_raw = humming_int32_to_slimquant_bytes(layer.w13_weight_packed.data)
                w13_scale = layer.w13_weight_scale.data.float() / 16.0
                w13_packed = provider.pack_megamoe_w4a8(w13_raw, w13_scale, arch=arch)
                del w13_raw, w13_scale

                w2_raw = humming_int32_to_slimquant_bytes(layer.w2_weight_packed.data)
                w2_scale = layer.w2_weight_scale.data.float() / 16.0
                w2_packed = provider.pack_megamoe_w4a8(w2_raw, w2_scale, arch=arch)
                del w2_raw, w2_scale

                raw_param_names = (
                    "w13_weight_packed",
                    "w2_weight_packed",
                    "w13_weight_scale",
                    "w2_weight_scale",
                    "w13_weight_shape",
                    "w2_weight_shape",
                )
        except BaseException as exc:
            pack_err = exc

        pack_statuses = _sync_ep_error(pack_err)
        if any(status is not None for status in pack_statuses):
            if pack_err is not None:
                raise pack_err
            failed = [f"rank {i}: {msg}" for i, msg in enumerate(pack_statuses) if msg is not None]
            raise RuntimeError(
                "Humming MegaMoE local weight packing failed on peer EP rank(s): "
                + "; ".join(failed)
            )

        # Phase 2a: acquire collective decode runner with exact cache-key
        # ownership and synchronize BEFORE entering prefill creation so a
        # single-rank decode failure rolls back ONLY a runner newly created by
        # this layer without disturbing workspaces shared with earlier layers.
        decode_runner = None
        decode_key = None
        decode_created = False
        decode_err: BaseException | None = None
        try:
            decode_runner, decode_key, decode_created = provider.acquire_megamoe_runner(
                role="decode", capacity=decode_cap, **common
            )
        except BaseException as exc:
            decode_err = exc

        decode_statuses = _sync_ep_error(decode_err)
        if any(status is not None for status in decode_statuses):
            if decode_created and decode_key is not None:
                HcuHummingChannelW4A8MoEMethod.close_megamoe(
                    group=device_group, role="decode", key=decode_key, collective=False
                )
            if decode_err is not None:
                raise decode_err
            failed = [f"rank {i}: {msg}" for i, msg in enumerate(decode_statuses) if msg is not None]
            raise RuntimeError(
                "Humming MegaMoE decode runner creation failed on peer EP rank(s): "
                + "; ".join(failed)
            )

        # Phase 2b: acquire collective prefill runner after every rank committed
        # decode. On failure, release only a newly created local prefill runner
        # non-collectively first, then symmetrically close this layer's newly
        # created decode runner collectively (preserving any reused runner).
        prefill_runner = None
        prefill_key = None
        prefill_created = False
        prefill_err: BaseException | None = None
        try:
            prefill_runner, prefill_key, prefill_created = provider.acquire_megamoe_runner(
                role="prefill", capacity=prefill_cap, **common
            )
        except BaseException as exc:
            prefill_err = exc

        prefill_statuses = _sync_ep_error(prefill_err)
        if any(status is not None for status in prefill_statuses):
            try:
                if prefill_created and prefill_key is not None:
                    HcuHummingChannelW4A8MoEMethod.close_megamoe(
                        group=device_group, role="prefill", key=prefill_key, collective=False
                    )
            finally:
                if decode_created and decode_key is not None:
                    HcuHummingChannelW4A8MoEMethod.close_megamoe(
                        group=device_group, role="decode", key=decode_key, collective=True
                    )
            if prefill_err is not None:
                raise prefill_err
            failed = [f"rank {i}: {msg}" for i, msg in enumerate(prefill_statuses) if msg is not None]
            raise RuntimeError(
                "Humming MegaMoE prefill runner creation failed on peer EP rank(s): "
                + "; ".join(failed)
            )

        quant_config = FusedMoEQuantConfig.make(
            quant_dtype=torch.int8,
            per_act_token_quant=True,
            per_out_ch_quant=True,
            gemm1_alpha=alpha,
            gemm1_beta=beta,
            gemm1_clamp_limit=limit,
        )
        experts = _HummingMegaMoEExperts(
            self.moe,
            quant_config,
            decode_runner=decode_runner,
            prefill_runner=prefill_runner,
            decode_capacity=decode_cap,
            w13=w13_packed,
            w2=w2_packed,
        )
        ep_size = int(self.moe.moe_parallel_config.ep_size)
        self._megamoe_decode_capacity = decode_cap
        self._megamoe_decode = decode_runner
        self._megamoe_prefill = prefill_runner
        self._megamoe_w13 = w13_packed
        self._megamoe_w2 = w2_packed
        self.experts_cls = _HummingMegaMoEExperts
        self._megamoe_experts = experts
        self.moe_quant_config = quant_config
        self.moe_kernel = mk.FusedMoEKernel(
            prepare_finalize=_HummingMegaMoEPrepareAndFinalize(ep_size=ep_size),
            fused_experts=experts,
        )
        self._megamoe_active = True

        for name in raw_param_names:
            if hasattr(layer, name):
                delattr(layer, name)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.packed is not None:
            if self.packed.state != "loaded":
                raise RuntimeError("Humming Channel W4A8 experts already converted")
            self.packed.state = "converting"

        if supports_humming_megamoe(self.moe, layer):
            try:
                self._setup_megamoe(layer)
            except BaseException:
                if self.packed is not None and not self._megamoe_active:
                    self.packed.state = "loaded"
                raise
            if self.packed is not None:
                self.packed.state = "ready"
            return

        from vllm.model_executor.layers.quantization.utils.humming import (
            convert_to_humming_moe_kernel_format,
            get_humming_moe_quant_config,
            make_humming_moe_kernel,
            select_humming_moe_experts,
        )
        from vllm.model_executor.utils import replace_parameter
        from vllm.utils.humming import (
            CompressedTensorsInputSchema,
            CompressedTensorsWeightSchema,
        )

        if self.slimquant_format:
            for name in ("w13", "w2"):
                raw = getattr(layer, f"{name}_weight")
                packed_i32 = slimquant_bytes_to_humming_int32(raw.data)
                layer.register_parameter(
                    f"{name}_weight_packed",
                    torch.nn.Parameter(packed_i32, requires_grad=False),
                )
                delattr(layer, f"{name}_weight")
                scale = getattr(layer, f"{name}_weight_scale")
                replace_parameter(layer, f"{name}_weight_scale", scale.data.float() * 16.0)

        weight_schema = CompressedTensorsWeightSchema(
            num_bits=4,
            type="int",
            strategy="channel",
            symmetric=True,
            format="pack-quantized",
        )
        input_schema = CompressedTensorsInputSchema(
            num_bits=8,
            type="int",
            dynamic=True,
            symmetric=True,
            format="int-quantized",
        )
        experts_cls = select_humming_moe_experts(
            config=self.moe,
            weight_key=kInt4Static,
            activation_key=kInt8DynamicTokenSym,
        )
        if experts_cls is None:
            raise RuntimeError(
                "No Humming MoE experts class supports this W4A8 configuration"
            )
        self.experts_cls = experts_cls
        convert_to_humming_moe_kernel_format(
            layer,
            weight_schema=weight_schema,
            input_schema=input_schema,
            allow_input_schema_fallback=False,
        )
        alpha, beta, limit = _swiglu_params(self.moe, layer)
        moe_quant_config = get_humming_moe_quant_config(
            layer,
            gemm1_alpha=alpha,
            gemm1_beta=beta,
            gemm1_clamp_limit=limit,
        )
        self.moe_kernel = make_humming_moe_kernel(
            moe_quant_config=moe_quant_config,
            moe_config=self.moe,
            experts_cls=experts_cls,
        )
        if self.packed is not None:
            self.packed.state = "ready"

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        if self._megamoe_active:
            return self.moe_quant_config
        if not hasattr(layer, "humming_configs"):
            return None
        from vllm.model_executor.layers.quantization.utils.humming import (
            get_humming_moe_quant_config,
        )

        alpha, beta, limit = _swiglu_params(self.moe, layer)
        return get_humming_moe_quant_config(
            layer,
            gemm1_alpha=alpha,
            gemm1_beta=beta,
            gemm1_clamp_limit=limit,
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        if self._megamoe_active:
            if bool(getattr(layer, "apply_router_weight_on_input", False)):
                raise ValueError(
                    "Humming MegaMoE does not support apply_router_weight_on_input=True"
                )
            if shared_experts is not None:
                if not (
                    isinstance(shared_experts, SharedExperts)
                    and not getattr(
                        shared_experts, "_mk_can_overlap_shared_experts", lambda: True
                    )()
                ):
                    raise ValueError(
                        "Humming MegaMoE apply() does not execute or overlap shared_experts"
                    )
            assert self._megamoe_experts is not None
            # Dispatch through the native MegaMoE runner directly rather than
            # `FusedMoEKernelModularImpl._fused_experts`, because Core skips
            # zero-row ranks unless `all2all_backend=="passthrough"`, whereas
            # idle DP peers must still enter MegaMoE's EP collective. Core's
            # `MoERunner` runs and TP-reduces `shared_experts` independently
            # because `self.moe_kernel.output_is_reduced()` is True and
            # `can_overlap_shared_experts` is False.
            return self._megamoe_experts.run_megamoe(x, topk_ids, topk_weights)

        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=self.moe.activation,
            global_num_experts=self.moe.num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )
