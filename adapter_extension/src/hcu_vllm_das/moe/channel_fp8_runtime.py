# SPDX-License-Identifier: Apache-2.0
"""Owned Channel-FP8 DeepGEMM HT/LL experts and physical-layout contract."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from vllm import envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceDelegate, TopKWeightAndReduceNoOP
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym, kFp8StaticChannelSym
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import current_workspace_manager

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed
from .lightop_ep_permute import (
    ep_gather_fast as ep_gather,
    ep_scatter_fast as ep_scatter,
)


class ChannelFP8RuntimeError(RuntimeError):
    """An owned Channel-FP8 ABI or layout contract failed."""


def _witness(t):
    return (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(), t.data_ptr(),
            t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.device, t.dtype)


@dataclass(frozen=True)
class ChannelFP8PackedWeights:
    w1: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s2: torch.Tensor
    layout: str
    logical_shape: tuple[int, int, int, int]  # E, 2N, N, K, before packing
    witnesses: tuple[tuple, ...]

    def validate(self, w1, w2, s1, s2):
        if tuple(_witness(t) for t in (w1, w2, s1, s2)) != self.witnesses:
            raise ChannelFP8RuntimeError("Channel-FP8 installed storage/shape/stride/device/dtype witness mismatch")


def _provider_pack(weight, layout):
    import deepgemm
    name = f"marlin_fp8_{layout}_weight"
    provider = getattr(deepgemm, name, None)
    if not callable(provider):
        raise ChannelFP8RuntimeError(f"deepgemm provider lacks {name}")
    return provider(weight)


def _physical_shape(e, n, k, rank):
    if k % 64 or n % (32 if rank == 7 else 16):
        raise ChannelFP8RuntimeError("Channel-FP8 logical N/K do not fit provider tile layout")
    if rank == 6:
        return (e, k // 64, n // 16, 4, 16, 16)
    return (e, k // 64, n // 32, 2, 4, 16, 16)


def pack_channel_weights(w1, w2, s1, s2, *, layout, prior=None, max_tokens=None, num_dispatchers=None):
    if layout not in ("contiguous", "masked"):
        raise ChannelFP8RuntimeError("unknown Channel-FP8 DeepGEMM layout")
    if prior is not None:
        if prior.layout != layout:
            raise ChannelFP8RuntimeError("Channel-FP8 installed weight layout mismatch")
        prior.validate(w1, w2, s1, s2)
        return prior
    if not all(isinstance(t, torch.Tensor) for t in (w1, w2, s1, s2)):
        raise ChannelFP8RuntimeError("Channel-FP8 weights/scales must be tensors")
    if w1.ndim != 3 or w2.ndim != 3:
        raise ChannelFP8RuntimeError("Channel-FP8 raw weights must be rank-3 [E,N,K]")
    e, two_n, k = map(int, w1.shape)
    n = int(w2.shape[-1])
    if e <= 0 or n <= 0 or k <= 0 or tuple(w2.shape) != (e, k, n) or two_n != 2 * n:
        raise ChannelFP8RuntimeError("Channel-FP8 logical expert dimensions disagree")
    if any(t.dtype != torch.float8_e4m3fn for t in (w1, w2)):
        raise ChannelFP8RuntimeError("Channel-FP8 weights must be float8_e4m3fn")
    for scale, width in ((s1, two_n), (s2, k)):
        if tuple(scale.shape) not in ((e, width, 1), (e, width)) or scale.dtype != torch.float32:
            raise ChannelFP8RuntimeError("Channel-FP8 scales must be FP32 [E,N,1] or [E,N]")
    if any(t.device != w1.device or not t.is_contiguous() for t in (w1, w2, s1, s2)):
        raise ChannelFP8RuntimeError("Channel-FP8 raw weights/scales must be contiguous on one device")
    if layout == "masked" and (not isinstance(max_tokens, int) or max_tokens <= 0 or not isinstance(num_dispatchers, int) or num_dispatchers <= 0):
        raise ChannelFP8RuntimeError("masked Channel-FP8 requires positive token/dispatcher capacities")
    _physical_shape(e, two_n, k, 6)
    _physical_shape(e, k, n, 6)
    p1, p2 = _provider_pack(w1, layout), _provider_pack(w2, layout)
    if not all(isinstance(t, torch.Tensor) for t in (p1, p2)):
        raise ChannelFP8RuntimeError("Channel-FP8 packer must return tensors")
    rank = p1.ndim
    if rank not in (6, 7) or p2.ndim != rank:
        raise ChannelFP8RuntimeError("Channel-FP8 provider requires matching rank-6 or rank-7 layouts")
    for packed, width, inner in ((p1, two_n, k), (p2, k, n)):
        if (tuple(packed.shape) != _physical_shape(e, width, inner, rank) or packed.dtype != w1.dtype or packed.device != w1.device or not packed.is_contiguous()):
            raise ChannelFP8RuntimeError("Channel-FP8 provider physical shape/stride/device/dtype mismatch")
    s1, s2 = s1.view(e, two_n), s2.view(e, k)
    tensors = (p1, p2, s1, s2)
    return ChannelFP8PackedWeights(*tensors, layout, (e, two_n, n, k), tuple(_witness(t) for t in tensors))


def install_channel_weights(layer, packed: ChannelFP8PackedWeights) -> ChannelFP8PackedWeights:
    """Bind the first pack to the storage vLLM actually installed on the layer."""
    from vllm.model_executor.utils import replace_parameter

    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    tensors = (packed.w1, packed.w2, packed.s1, packed.s2)
    packed.validate(*tensors)
    installed = []
    for name, tensor, expected in zip(names, tensors, packed.witnesses):
        # v0.36 can copy a repack into the checkpoint allocation to keep graph
        # addresses stable. Only the destination may change, never the layout.
        before = _witness(getattr(layer, name))
        replace_parameter(layer, name, tensor)
        current = getattr(layer, name)
        actual = _witness(current)
        if actual != expected and actual != before[:4] + expected[4:]:
            raise ChannelFP8RuntimeError(f"Channel-FP8 unexpected installed storage or layout for {name}")
        installed.append(current)
    return ChannelFP8PackedWeights(
        *installed, packed.layout, packed.logical_shape, tuple(_witness(t) for t in installed)
    )


def validate_packed_layout(weight, packed):
    if _witness(weight) not in packed.witnesses[:2]:
        raise ChannelFP8RuntimeError("Channel-FP8 packed weight storage/layout witness mismatch")


def select_channel_backend(parallel, *, requested=None):
    if getattr(parallel, "all2all_backend", None) == "deepep_auto":
        if requested != "deep_gemm":
            raise ChannelFP8RuntimeError("DeepEP auto channel-FP8 requires explicit deep_gemm")
        return "auto"
    if getattr(parallel, "all2all_backend", None) == "allgather_reducescatter":
        # Core target and private DSpark draft both use contiguous DeepGEMM.
        if requested not in (None, "auto", "deep_gemm"):
            raise ChannelFP8RuntimeError("Channel-FP8 requires the owned deep_gemm backend")
        return "agrs"
    ht, ll = bool(parallel.use_deepep_ht_kernels), bool(parallel.use_deepep_ll_kernels)
    if ht and ll:
        raise ChannelFP8RuntimeError("DeepEP HT and LL Channel-FP8 routes overlap")
    if requested not in (None, "auto", "deep_gemm"):
        raise ChannelFP8RuntimeError("Channel-FP8 requires the owned deep_gemm backend")
    if ht:
        return "ht"
    if ll:
        return "ll"
    raise ChannelFP8RuntimeError("Channel-FP8 DeepGEMM requires DeepEP HT/LL or AG-RS")


def deepgemm_contiguous(*args, **kwargs):
    import deepgemm
    return deepgemm.m_grouped_fp8_gemm_nt_contiguous(*args, **kwargs)


def deepgemm_masked(*args, **kwargs):
    import deepgemm
    return deepgemm.m_grouped_fp8_gemm_nt_masked(*args, **kwargs)


_MASKED_ACT_QUANT_UNSET = object()
_MASKED_ACT_QUANT_FN: object = _MASKED_ACT_QUANT_UNSET


def _get_deepgemm_masked_act_quant():
    global _MASKED_ACT_QUANT_FN
    if _MASKED_ACT_QUANT_FN is not _MASKED_ACT_QUANT_UNSET:
        return _MASKED_ACT_QUANT_FN
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    try:
        import deepgemm

        fn = getattr(deepgemm, "m_grouped_fp8_gemm_nt_masked_act_quant_fused", None)
        _MASKED_ACT_QUANT_FN = fn if callable(fn) else None
    except Exception:
        _MASKED_ACT_QUANT_FN = None
    return _MASKED_ACT_QUANT_FN


def _can_use_masked_act_quant_fused(limit) -> bool:
    if (
        limit is not None
        or not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
    ):
        return False
    try:
        if adapter_module("kill_switch").op_disabled("vllm_deepgemm_masked_act_quant"):
            return False
    except Exception:
        pass
    return _get_deepgemm_masked_act_quant() is not None


def fuse_silu_mul_fp8_quant(*args, **kwargs):
    from lightop.activation import fuse_silu_mul_fp8_quant as provider
    return provider(*args, **kwargs)


def fuse_silu_mul_fp8_quant_ep(*args, **kwargs):
    from lightop.activation import fuse_silu_mul_fp8_quant_ep as provider
    return provider(*args, **kwargs)


_DEFAULT_DEEPGEMM_MASKED = deepgemm_masked
_DEFAULT_FUSE_SILU_EP = fuse_silu_mul_fp8_quant_ep


def _token_scale(scale, shape):
    if (not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32 or not scale.is_contiguous() or tuple(scale.shape) not in (tuple(shape), (*shape, 1))):
        raise ChannelFP8RuntimeError("Channel-FP8 token scale requires contiguous FP32 with one scale per token")
    return scale.view(shape)


def compute_aligned_M(M, num_topk, local_num_experts, alignment, expert_tokens_meta):
    counts_cpu = getattr(expert_tokens_meta, "expert_num_tokens_cpu", None)
    if counts_cpu is not None:
        return int((((counts_cpu.to(torch.int64) + alignment - 1) // alignment) * alignment).sum())
    bound = M * num_topk + min(M * num_topk, local_num_experts) * (alignment - 1)
    return (bound + alignment - 1) // alignment * alignment


def reserve_ht_workspace(experts, moe):
    """Reserve the per-rank routing upper bound before Core locks the workspace."""
    limit = moe.max_num_tokens * moe.dp_size
    w13, w2, _ = experts.workspace_shapes(
        limit, 2 * moe.intermediate_size_per_partition, moe.hidden_dim,
        moe.experts_per_token, moe.num_experts, moe.num_local_experts,
        None, moe.activation,
    )
    current_workspace_manager().get_simultaneous((w13, moe.in_dtype), (w2, moe.in_dtype))


class ChannelFP8ContiguousExperts(mk.FusedMoEExpertsModular):
    ALIGNMENT = 256
    WEIGHT_LAYOUT = "contiguous"

    def __init__(self, moe_config, quant_config, max_num_tokens=None, num_dispatchers=None):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        self.packed = None
        # Pre-resolve LightOp EP scatter/gather providers outside graph capture.
        from . import lightop_ep_permute

        lightop_ep_permute.warmup()

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device():
        return current_platform.is_rocm() and current_platform.device_name == "hcu"

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return (weight_key, activation_key) == (kFp8StaticChannelSym, kFp8DynamicTokenSym)

    @staticmethod
    def _supports_activation(activation):
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(parallel):
        # Both Core AG-RS targets and DSpark drafts have neither DeepEP flag.
        if getattr(parallel, "all2all_backend", None) == "allgather_reducescatter":
            return bool(getattr(parallel, "use_ep", True))
        return parallel.use_deepep_ht_kernels and not parallel.use_deepep_ll_kernels

    def supports_expert_map(self):
        return True

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        if self.packed is None:
            raise ChannelFP8RuntimeError("Channel-FP8 weights are not installed")
        self.packed.validate(w1, w2, self.w1_scale, self.w2_scale)
        e, two_n, n, k = self.packed.logical_shape
        if a1.shape[-1] != k or topk_ids.ndim != 2:
            raise ChannelFP8RuntimeError("Channel-FP8 activation/routing logical shape mismatch")
        return e, a1.shape[-2], two_n, k, topk_ids.shape[1]

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation):
        aligned = compute_aligned_M(M=M, num_topk=topk, local_num_experts=local_num_experts, alignment=self.ALIGNMENT, expert_tokens_meta=expert_tokens_meta)
        return (aligned, K), (aligned, max(N, K)), (M, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        e, m, two_n, k, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if activation != MoEActivation.SILU or hidden_states.dtype != torch.float8_e4m3fn:
            raise ChannelFP8RuntimeError("Channel-FP8 contiguous experts require SiLU and FP8 input")
        scale = _token_scale(a1q_scale, (m, 1))
        if m == 0:
            return
        # DeepEP HT supplies counts; AG-RS does not. Mirror CT and
        # derive local expert occupancy from topk_ids + expert_map.
        counts = getattr(expert_tokens_meta, "expert_num_tokens", None)
        if counts is None:
            from vllm.model_executor.layers.fused_moe.utils import count_expert_num_tokens

            counts = count_expert_num_tokens(topk_ids, e, expert_map)
        if counts.dtype != torch.int32:
            counts = counts.to(torch.int32)
        if not counts.is_contiguous():
            counts = counts.contiguous()
        aligned = compute_aligned_M(M=m, num_topk=topk, local_num_experts=e, alignment=self.ALIGNMENT, expert_tokens_meta=expert_tokens_meta)
        q = _resize_cache(workspace13.view(dtype=hidden_states.dtype), (aligned, k))
        scales = torch.zeros((aligned, 1), dtype=torch.float32, device=q.device)
        ids = torch.full((aligned,), -1, dtype=torch.int32, device=q.device)
        inverse = torch.empty(topk_ids.shape, dtype=torch.int32, device=q.device)
        starts = torch.empty((e,), dtype=torch.int32, device=q.device)
        ep_scatter(recv_x=hidden_states, recv_x_scale=scale, recv_topk=topk_ids,
                   num_recv_tokens_per_expert=counts, expert_start_loc=starts,
                   expert_map=expert_map, output_tensor=q, output_tensor_scale=scales,
                   m_indices=ids, output_index=inverse, align_m=256, block_size=k,
                   pack_ue8m0=False, use_psum_layout=False)
        gateup = _resize_cache(workspace2, (aligned, two_n))
        deepgemm_contiguous((q, scales), (w1, self.w1_scale), gateup, ids)
        q2, s2 = fuse_silu_mul_fp8_quant(gateup, fp8type=0, expert_ids=ids, limit=self.quant_config.gemm1_clamp_limit)
        s2 = _token_scale(s2, (aligned, 1))
        down = _resize_cache(workspace2, (aligned, k))
        deepgemm_contiguous((q2, s2), (w2, self.w2_scale), down, ids)
        reduction_weights = torch.ones_like(topk_weights) if apply_router_weight_on_input else topk_weights
        ep_gather(input_tensor=down, recv_topk_ids=topk_ids, recv_topk_weight=reduction_weights, input_index=inverse, expert_map=expert_map, output_tensor=output, num_local_experts=e)


class ChannelFP8MaskedExperts(ChannelFP8ContiguousExperts):
    WEIGHT_LAYOUT = "masked"

    def __init__(self, moe_config, quant_config, max_num_tokens=None, num_dispatchers=None):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        # Pre-resolve fused masked GEMM+act+quant provider outside HIP Graph capture.
        if quant_config.gemm1_clamp_limit is None:
            _get_deepgemm_masked_act_quant()

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_parallel_config(parallel):
        return parallel.use_deepep_ll_kernels and not parallel.use_deepep_ht_kernels

    def supports_expert_map(self):
        return False

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceDelegate()

    def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation):
        capacity = self.max_num_tokens * self.num_dispatchers
        return (0,), (local_num_experts, capacity, max(N, K)), (local_num_experts, capacity, K)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        e, capacity, two_n, k, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
        if hidden_states.ndim != 3 or hidden_states.shape[0] != e or activation != MoEActivation.SILU:
            raise ChannelFP8RuntimeError("Channel-FP8 LL requires SiLU and [E,T,K] input")
        # LL prepare owns global-to-physical routing. The canonical map from
        # RoutedExperts is intentionally unused by batched expert kernels.
        if hidden_states.dtype != torch.float8_e4m3fn:
            raise ChannelFP8RuntimeError("Channel-FP8 LL requires FP8 input")
        counts = getattr(expert_tokens_meta, "expert_num_tokens", None)
        if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.int32 or tuple(counts.shape) != (e,) or not counts.is_contiguous() or counts.device != hidden_states.device):
            raise ChannelFP8RuntimeError("Channel-FP8 LL metadata requires contiguous int32 counts [E]")
        scale = _token_scale(a1q_scale, (e, capacity))
        if capacity == 0:
            return
        expected_m = min(capacity, (topk_ids.shape[0] * self.num_dispatchers * topk + global_num_experts) // global_num_experts)
        # For unclamped SwiGLU on gfx938, DeepGEMM's fused GEMM+SwiGLU+FP8 quant
        # is 1.15x-1.28x faster than unfused GEMM + LightOp quant (clamped
        # swiglustep stays on the unfused path where it is faster).
        if (
            activation == MoEActivation.SILU
            and deepgemm_masked is _DEFAULT_DEEPGEMM_MASKED
            and fuse_silu_mul_fp8_quant_ep is _DEFAULT_FUSE_SILU_EP
            and _can_use_masked_act_quant_fused(self.quant_config.gemm1_clamp_limit)
        ):
            fused_fn = _get_deepgemm_masked_act_quant()
            n_half = two_n // 2
            ws = _resize_cache(workspace2, (e, capacity, n_half))
            q2 = torch.empty((e, capacity, n_half), dtype=torch.float8_e4m3fn, device=hidden_states.device)
            s2 = torch.empty((e, capacity, 1), dtype=torch.float32, device=hidden_states.device)
            fused_fn(
                (hidden_states, scale.unsqueeze(-1)),
                (w1, self.w1_scale),
                (q2, s2),
                counts,
                expected_m,
                activation="swiglu",
                workspace=ws,
            )
            s2 = _token_scale(s2, (e, capacity))
            deepgemm_masked((q2, s2), (w2, self.w2_scale), output, counts, expected_m)
            return
        gateup = _resize_cache(workspace2, (e, capacity, two_n))
        deepgemm_masked((hidden_states, scale), (w1, self.w1_scale), gateup, counts, expected_m)
        q2, s2 = fuse_silu_mul_fp8_quant_ep(gateup, fp8type=0, tokens_per_expert=counts, limit=self.quant_config.gemm1_clamp_limit)
        s2 = _token_scale(s2, (e, capacity))
        deepgemm_masked((q2.view(e, capacity, two_n // 2), s2), (w2, self.w2_scale), output, counts, expected_m)
