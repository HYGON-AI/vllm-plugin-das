# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Unified, model-agnostic DeepGEMM MegaMoE backend for vLLM 0.36 on HCU.

Supports ``--moe-backend deep_gemm_mega_moe`` across:
  - CT Channel-FP8 (``quant_mode="fp8"`` on gfx938; unified W6 and pair32
    phased decode + HIP Graph capture across TP+EP, DP+EP, and PCP+EP)
  - CT Channel-W4A8 & SlimQuant W4A8 (``quant_mode="w4a8"``: gfx938 W4A8 MLS
    with 5D U1_OFFSET_BIN single-copy packing and HIP Graph capture for any
    H%256==0, IH%256==0 model; gfx936 W4A8 HangFix / eager fallback)

Existing DSV4.1 PCP4/8 HT and HY4 EP16 MegaMoE methods remain untouched for
their specialized topologies; this module handles all other eligible EP
topologies and checkpoints without model-name routing or redundant env vars.
"""

from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache, wraps
import inspect
import logging
import math
import os
import re
from typing import Any

import torch
import torch.distributed as dist
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.passthrough import (
    PassThroughPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kInt4Static,
    kInt8DynamicTokenSym,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform

from ..adapter_api import adapter_module
from ..environment import optional_custom_ops_allowed
from ..quantization.ct_w4a8_weights import (
    RawCTParameters,
    convert_ct_int4_to_hipc_bytes_,
)
from .packed_reload import require_update_preflight

logger = init_logger(f"vllm.{__name__}")
_FALLBACK_LOG = logging.getLogger(__name__)

_SUPPORTED_ARCHS = frozenset({"gfx936", "gfx938"})
_DEFAULT_MAX_TOKENS_CAP = 4096
_DEFAULT_COMPILED_FP8_SHAPES = frozenset({
    (3, 5120, 2304),
    (6, 4096, 2048),
    (6, 5120, 2304),
    (6, 7168, 3072),
    (8, 4096, 1536),
    (8, 6144, 2048),
})
_FP8_KERNEL_SHAPE_RE = re.compile(
    rb"mega_moe_fp8_kernel(?!_decode)\w*ILj(\d+)ELj(\d+)ELj(\d+)E"
)


@lru_cache(maxsize=8)
def _scan_fp8_binary_shapes(so_path: str) -> frozenset[tuple[int, int, int]]:
    try:
        with open(so_path, "rb") as fh:
            data = fh.read()
    except OSError:
        return frozenset()
    return frozenset(
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for m in _FP8_KERNEL_SHAPE_RE.finditer(data)
    )


def _fp8_shape_supported(mega: Any, moe: FusedMoEConfig, capacity: int) -> bool:
    check = getattr(mega, "fp8_enabled_for_config", None)
    if callable(check):
        return bool(
            check(
                num_experts=int(moe.num_experts),
                num_max_tokens_per_rank=int(capacity),
                num_topk=int(moe.experts_per_token),
                hidden=int(moe.hidden_dim),
                intermediate_hidden=int(moe.intermediate_size_per_partition),
                num_ranks=int(moe.moe_parallel_config.ep_size),
            )
        )
    key = (
        int(moe.experts_per_token),
        int(moe.hidden_dim),
        int(moe.intermediate_size_per_partition),
    )
    native = getattr(mega, "_C", None)
    so_path = getattr(native, "__file__", None)
    if isinstance(so_path, str) and os.path.isfile(so_path):
        shapes = _scan_fp8_binary_shapes(so_path)
        if shapes:
            return key in shapes
    return key in _DEFAULT_COMPILED_FP8_SHAPES


def _device_architecture() -> str | None:
    if not torch.version.hip or not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0].strip()
    return arch or None


def _op_disabled() -> bool:
    try:
        return bool(adapter_module("kill_switch").op_disabled("vllm_deepgemm_megamoe"))
    except Exception:
        return False


def _load_mega_provider():
    try:
        import deepgemm.mega as mega
    except Exception:
        return None
    for name in (
        "get_symm_buffer_for_mega_moe",
        "transform_weights_for_mega_moe",
        "mega_moe_preprocess",
        "fp8_mega_moe",
    ):
        if not callable(getattr(mega, name, None)):
            return None
    return mega


def _resolve_capacity(moe: FusedMoEConfig, config: Any = None) -> int:
    """Resolve a per-rank symmetric buffer token capacity safely across ranks."""
    cap = int(getattr(moe, "max_num_tokens", 0) or 0)
    if config is not None:
        sched = getattr(config, "scheduler_config", None)
        sched_max = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
        if sched_max > 0:
            cap = min(cap, sched_max) if cap > 0 else sched_max
        comp = getattr(config, "compilation_config", None)
        capture_sizes = getattr(comp, "cudagraph_capture_sizes", None) or ()
        if capture_sizes:
            max_cg = max(int(s) for s in capture_sizes)
            cap = max(cap, max_cg)
    if cap <= 0:
        cap = _DEFAULT_MAX_TOKENS_CAP
    # Keep per-rank IPC pool bounded for huge scheduler limits while covering
    # all capture buckets (oversize eager prefills chunk cleanly across rounds).
    max_cg = 0
    if config is not None:
        comp = getattr(config, "compilation_config", None)
        capture_sizes = getattr(comp, "cudagraph_capture_sizes", None) or ()
        if capture_sizes:
            max_cg = max(int(s) for s in capture_sizes)
    cap = min(cap, max(_DEFAULT_MAX_TOKENS_CAP, max_cg))
    # Round up to 64 (W4A8 segment alignment) / 128 (FP8 HT tile alignment).
    return ((cap + 127) // 128) * 128


def _activation_clamp(moe: FusedMoEConfig, layer: torch.nn.Module | None = None) -> float:
    limit = getattr(layer, "swiglu_limit", None) if layer is not None else None
    if limit is None:
        limit = getattr(moe, "swiglu_limit", None)
    if limit is None:
        return float("inf")
    val = float(limit)
    if val <= 0 or math.isnan(val):
        return float("inf")
    return val


def _uses_w4a8_mls(mega: Any, moe: FusedMoEConfig, capacity: int) -> bool:
    check = getattr(mega, "w4a8_mls_enabled_for_config", None)
    if not callable(check):
        return False
    setter = getattr(mega, "set_megamoe_w4a8_mls_max_tokens", None)
    if callable(setter):
        setter(capacity)
    return bool(
        check(
            num_experts=int(moe.num_experts),
            num_max_tokens_per_rank=int(capacity),
            num_topk=int(moe.experts_per_token),
            hidden=int(moe.hidden_dim),
            intermediate_hidden=int(moe.intermediate_size_per_partition),
            num_ranks=int(moe.moe_parallel_config.ep_size),
        )
    )


def _uses_w4a8_hang_fix(mega: Any, moe: FusedMoEConfig) -> bool:
    check = getattr(mega, "w4a8_hang_fix_enabled_for_config", None)
    if not callable(check):
        return False
    return bool(
        check(
            num_experts=int(moe.num_experts),
            num_topk=int(moe.experts_per_token),
            hidden=int(moe.hidden_dim),
            intermediate_hidden=int(moe.intermediate_size_per_partition),
            num_ranks=int(moe.moe_parallel_config.ep_size),
        )
    )


def supports_deepgemm_megamoe(
    moe: FusedMoEConfig,
    *,
    quant_mode: str,
    layer: torch.nn.Module | None = None,
    config: Any = None,
) -> bool:
    """Model-agnostic eligibility check for unified DeepGEMM MegaMoE."""
    if quant_mode not in ("fp8", "w4a8"):
        return False
    if (
        not optional_custom_ops_allowed()
        or envs.VLLM_BATCH_INVARIANT
        or _op_disabled()
    ):
        return False
    if getattr(moe, "moe_backend", None) != "deep_gemm_mega_moe":
        return False
    parallel = getattr(moe, "moe_parallel_config", None)
    if parallel is None or not getattr(parallel, "use_ep", False):
        return False
    ep_size = int(getattr(parallel, "ep_size", 1) or 1)
    if ep_size <= 1 or getattr(parallel, "enable_eplb", False):
        return False
    if (
        moe.in_dtype != torch.bfloat16
        or moe.has_bias
        or not moe.is_act_and_mul
        or moe.is_lora_enabled
        or getattr(moe.activation, "value", moe.activation) != "silu"
        or getattr(moe, "swiglu_alpha", None) not in (None, 1.0)
        or getattr(moe, "swiglu_beta", None) not in (None, 0.0)
        or getattr(moe, "skip_final_all_reduce", False)
    ):
        return False
    if layer is not None and getattr(layer, "apply_router_weight_on_input", False):
        return False
    if layer is not None:
        placement = str(getattr(layer, "expert_placement_strategy", "linear")).split(".")[-1].lower()
        if placement != "linear":
            return False

    num_experts = int(moe.num_experts)
    num_local = int(moe.num_local_experts)
    topk = int(moe.experts_per_token)
    hidden = int(moe.hidden_dim)
    inter = int(moe.intermediate_size_per_partition)
    if (
        num_experts <= 0
        or num_experts != int(moe.num_logical_experts)
        or num_experts % ep_size != 0
        or num_local != num_experts // ep_size
        or not (1 <= topk <= 32)
    ):
        return False

    arch = _device_architecture()
    if arch not in _SUPPORTED_ARCHS:
        return False
    if quant_mode == "fp8" and arch != "gfx938":
        return False

    mega = _load_mega_provider()
    if mega is None:
        return False

    cfg = config if config is not None else get_current_vllm_config_or_none()
    offload = getattr(cfg, "offload_config", None)
    if offload is not None and (
        getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
        or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)
    ):
        return False
    if getattr(getattr(cfg, "model_config", None), "enable_sleep_mode", False):
        return False
    capacity = _resolve_capacity(moe, cfg)
    enforce_eager = bool(
        getattr(getattr(cfg, "model_config", None), "enforce_eager", False)
    )

    if quant_mode == "w4a8":
        if _uses_w4a8_mls(mega, moe, capacity):
            return True
        # Legacy W4A8 / HangFix requires H%512==0, IH%256==0 and eager mode.
        if not enforce_eager:
            return False
        if hidden % 512 != 0 or inter % 256 != 0:
            return False
        native = getattr(mega, "_C", None)
        return callable(getattr(native, "w4a8_mega_moe", None))

    # quant_mode == "fp8" on gfx938
    if hidden < 64 or hidden % 64 != 0 or inter < 64 or inter % 64 != 0:
        return False
    if not (1 <= ep_size <= 64 and 1 <= num_local <= 256):
        return False
    return _fp8_shape_supported(mega, moe, capacity)


def _sync_ep_status(ep_group: Any, local_error: str | None) -> list[str | None]:
    """Synchronize setup status across all EP ranks before collective mutations."""
    if not dist.is_initialized():
        return [local_error]
    sync_group = getattr(ep_group, "cpu_group", None) or getattr(ep_group, "device_group", None)
    world_size = int(getattr(ep_group, "world_size", 0) or dist.get_world_size(group=sync_group))
    if world_size <= 1:
        return [local_error]
    statuses: list[str | None] = [None] * world_size
    with torch.inference_mode(False):
        dist.all_gather_object(statuses, local_error, group=sync_group)
    return statuses


def _sync_ep_policy(ep_group: Any, policy: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    if not dist.is_initialized():
        return [policy]
    sync_group = getattr(ep_group, "cpu_group", None) or getattr(ep_group, "device_group", None)
    world_size = int(getattr(ep_group, "world_size", 0) or dist.get_world_size(group=sync_group))
    if world_size <= 1:
        return [policy]
    policies: list[Any] = [None] * world_size
    with torch.inference_mode(False):
        dist.all_gather_object(policies, policy, group=sync_group)
    return policies


def _get_or_create_ep_buffer(
    ep_group: Any,
    mega: Any,
    device: torch.device,
    moe: FusedMoEConfig,
    capacity: int,
    quant_mode: str,
) -> tuple[Any, bool]:
    """Reuse one SymmBuffer per (ep_group, device, mode, shape); destroy on ep.destroy."""
    cache = getattr(ep_group, "_hcu_unified_mega_buffers", None)
    if cache is None:
        cache = {}
        orig_destroy = ep_group.destroy

        def _destroy_with_megamoe() -> None:
            with ExitStack() as stack:
                stack.callback(orig_destroy)
                for buf in list(cache.values()):
                    stack.callback(buf.destroy)
                cache.clear()

        ep_group.destroy = _destroy_with_megamoe
        ep_group._hcu_unified_mega_buffers = cache

    shape = (
        int(moe.num_experts),
        int(capacity),
        int(moe.experts_per_token),
        int(moe.hidden_dim),
        int(moe.intermediate_size_per_partition),
    )
    key = (str(device), quant_mode, *shape)
    if key in cache:
        return cache[key], False

    if quant_mode == "w4a8":
        setter = getattr(mega, "set_megamoe_w4a8_mls_max_tokens", None)
        if callable(setter):
            setter(capacity)
        buf = mega.get_symm_buffer_for_mega_moe(
            ep_group.device_group,
            *shape,
            quant_mode="w4a8",
        )
    else:
        buf = mega.get_symm_buffer_for_mega_moe(
            ep_group.device_group,
            *shape,
            use_fp8_dispatch=True,
            activation="swiglu",
            quant_mode="w8a8",
        )
    cache[key] = buf
    return buf, True


def _is_capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _synchronized_extent(
    moe: FusedMoEConfig,
    ep_group: Any,
    local_rows: int,
    capacity: int,
) -> int:
    """Determine a rank-consistent row extent so all EP ranks launch identical rounds."""
    parallel = moe.moe_parallel_config
    dp_size = int(getattr(parallel, "dp_size", 1) or 1)
    uneven = (
        dp_size > 1
        or int(getattr(parallel, "pcp_size", 1) or 1) > 1
        or bool(getattr(parallel, "is_sequence_parallel", False))
    )
    if is_forward_context_available():
        ctx = get_forward_context()
        # Consult synchronized DP metadata BEFORE any rank-local batch_descriptor,
        # because batch_descriptor.num_tokens can differ across DP/PCP/SP ranks.
        dp_meta = getattr(ctx, "dp_metadata", None)
        if dp_meta is not None:
            max_across = getattr(dp_meta, "max_tokens_across_dp_cpu", None)
            if max_across is not None:
                val = (
                    int(max_across.item())
                    if isinstance(max_across, torch.Tensor)
                    else int(max_across)
                )
                return max(int(local_rows), val)
            across = getattr(dp_meta, "num_tokens_across_dp_cpu", None)
            if across is not None and across.numel() > 0:
                return max(int(local_rows), int(across.max().item()))
            local_sizes = getattr(dp_meta, "local_sizes", None)
            if local_sizes:
                return max(int(local_rows), max(int(s) for s in local_sizes))
        desc = getattr(ctx, "batch_descriptor", None)
        if (
            not uneven
            and desc is not None
            and getattr(desc, "num_tokens", None) is not None
        ):
            return max(int(local_rows), int(desc.num_tokens))

    if not uneven or local_rows <= capacity:
        # Inside HIP Graph capture or balanced TP+EP, single-round launch needs
        # no host collective.
        if not uneven or _is_capturing():
            return int(local_rows)

    if _is_capturing():
        raise RuntimeError(
            f"DeepGEMM MegaMoE captured batch ({local_rows}) exceeds buffer "
            f"capacity ({capacity}) without a synchronized batch descriptor"
        )
    if not dist.is_initialized():
        return int(local_rows)
    cpu_group = getattr(ep_group, "cpu_group", None)
    device_group = getattr(ep_group, "device_group", None)
    if cpu_group is not None:
        sync_group = cpu_group
        tensor_device: str | torch.device = "cpu"
    else:
        sync_group = device_group
        tensor_device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else "cpu"
        )
    t = torch.tensor([int(local_rows)], dtype=torch.int64, device=tensor_device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=sync_group)
    return int(t.item())


def _sanitize_routing(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    chunk_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensure padding/negative expert IDs (-1) have zero weight and valid slot IDs.

    DeepGEMM MegaMoE dispatches every slot in ``topk_idx``; masking negative
    IDs to ``0`` with weight ``0.0`` preserves ``VLLM_MOE_SKIP_PADDING`` and
    HIP Graph capture without any device-to-host synchronization.
    """
    ids = topk_ids.to(torch.int64)
    weights = topk_weights.to(torch.float32)
    valid = (ids >= 0) & (ids < num_experts)
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        pad = getattr(get_forward_context(), "is_padding", None)
        end = chunk_offset + ids.shape[0]
        if pad is not None and pad.shape[0] >= end:
            valid = valid & (~pad[chunk_offset:end].unsqueeze(-1))
    safe_ids = torch.where(valid, ids, torch.zeros_like(ids)).contiguous()
    safe_weights = torch.where(valid, weights, torch.zeros_like(weights)).contiguous()
    return safe_ids, safe_weights


class _UnifiedMegaPrepare(PassThroughPrepareAndFinalize):
    def topk_indices_dtype(self) -> torch.dtype:
        return torch.int64


class _UnifiedMegaExperts(mk.FusedMoEExpertsModular):
    def __init__(
        self,
        moe: FusedMoEConfig,
        quant: FusedMoEQuantConfig,
        *,
        mega: Any,
        buffer: Any,
        ep_group: Any,
        l1: tuple[torch.Tensor, torch.Tensor],
        l2: tuple[torch.Tensor, torch.Tensor],
        quant_mode: str,
        use_mls: bool,
        use_hang_fix: bool,
        clamp: float,
    ) -> None:
        super().__init__(moe, quant)
        self.mega = mega
        self.buffer = buffer
        self.ep_group = ep_group
        self.l1 = l1
        self.l2 = l2
        self.quant_mode = quant_mode
        self.use_mls = use_mls
        self.use_hang_fix = use_hang_fix
        self.clamp = clamp
        self._dg_mode = "w4a8" if quant_mode == "w4a8" else "w8a8"

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_rocm() and current_platform.device_name == "hcu"

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return (weight_key, activation_key) in (
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kInt4Static, kInt8DynamicTokenSym),
        )

    @staticmethod
    def _supports_activation(activation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(parallel) -> bool:
        return bool(getattr(parallel, "use_ep", False))

    def supports_expert_map(self) -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def moe_problem_size(self, a1, w1, w2, topk_ids):
        return (
            self.moe_config.num_local_experts,
            a1.shape[0],
            2 * self.moe_config.intermediate_size_per_partition,
            self.moe_config.hidden_dim,
            topk_ids.shape[1],
        )

    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts,
        expert_tokens_meta, activation,
    ):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceNoOP()

    def _run_chunk(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        chunk_offset: int = 0,
    ) -> None:
        rows = int(x.shape[0])
        if rows > self.buffer.num_max_tokens_per_rank:
            raise ValueError(
                f"DeepGEMM MegaMoE chunk ({rows}) exceeds buffer capacity "
                f"({self.buffer.num_max_tokens_per_rank})"
            )
        if (
            self.quant_mode == "w4a8"
            and not self.use_mls
            and _is_capturing()
        ):
            raise RuntimeError(
                "Non-MLS W4A8 DeepGEMM MegaMoE cannot run under HIP Graph capture"
            )
        x_c = x if x.is_contiguous() else x.contiguous()
        if rows > 0:
            safe_ids, safe_weights = _sanitize_routing(
                topk_ids,
                topk_weights,
                self.moe_config.num_experts,
                chunk_offset=chunk_offset,
            )
        else:
            safe_ids = topk_ids.to(torch.int64).contiguous()
            safe_weights = topk_weights.to(torch.float32).contiguous()

        # Always run preprocess even when rows == 0 so MLS and HangFix rotate
        # their peer-write slots identically across every rank in the EP group.
        self.mega.mega_moe_preprocess(
            x_c,
            safe_ids,
            safe_weights,
            self.buffer,
            rows,
            mode=self._dg_mode,
        )
        self.mega.fp8_mega_moe(
            output,
            self.l1,
            self.l2,
            self.buffer,
            activation_clamp=self.clamp,
            fast_math=True,
            mode=self._dg_mode,
        )

    def run(
        self,
        output: torch.Tensor,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        if (
            x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != self.moe_config.hidden_dim
            or topk_ids.shape != topk_weights.shape
            or topk_ids.shape != (x.shape[0], self.moe_config.experts_per_token)
        ):
            raise ValueError("DeepGEMM MegaMoE activation/routing shape or dtype mismatch")

        cap = int(self.buffer.num_max_tokens_per_rank)
        extent = _synchronized_extent(self.moe_config, self.ep_group, x.shape[0], cap)
        if extent <= cap:
            self._run_chunk(output, x, topk_ids, topk_weights, chunk_offset=0)
            return
        for start in range(0, max(1, extent), cap):
            end = start + cap
            self._run_chunk(
                output[start:end],
                x[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                chunk_offset=start,
            )

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids,
        activation, global_num_experts, expert_map, a1q_scale, a2_scale,
        workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input,
    ):
        self.run(output, hidden_states, topk_ids, topk_weights)


def _patch_dsv41_decoder_replay_input_ids_dtype() -> None:
    """Align AMD DSV4.1 int32 input_ids with shared DecoderReplayCudaGraphManager.

    Core 0.36's shared ``DecoderReplayCudaGraphManager`` allocates ``input_ids``
    static replay buffers as ``int64`` whenever ``moe_backend`` is in
    ``NATIVE_MEGA_MOE_BACKENDS`` (including ``deep_gemm_mega_moe``), matching
    NVIDIA's ``DeepseekV4Model.forward`` which casts ``input_ids`` to ``int64``.
    AMD's ``DeepseekV41Model.forward`` keeps ``input_ids`` as ``int32``, causing
    ``torch.index_select(t, 0, rows, out=buf[:num_rows])`` to raise a dtype
    mismatch during replay. Casting ``int32`` inputs into ``int64`` buffers
    before ``index_select`` preserves captured graphs without touching Core.
    """
    try:
        from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
            DecoderReplayCudaGraphManager,
        )
    except Exception:
        return
    orig_run = getattr(DecoderReplayCudaGraphManager, "run", None)
    if not callable(orig_run) or getattr(orig_run, "_hcu_megamoe_dtype_fix", False):
        return

    @wraps(orig_run)
    def _run_with_dtype_align(self, rows: torch.Tensor, inputs: tuple):
        aligned = []
        changed = False
        for buf, t in zip(self.input_buffers, inputs):
            if (
                isinstance(t, torch.Tensor)
                and isinstance(buf, torch.Tensor)
                and t.dtype != buf.dtype
                and t.dtype == torch.int32
                and buf.dtype == torch.int64
            ):
                aligned.append(t.to(buf.dtype))
                changed = True
            else:
                aligned.append(t)
        return orig_run(self, rows, tuple(aligned) if changed else inputs)

    _run_with_dtype_align._hcu_megamoe_dtype_fix = True
    DecoderReplayCudaGraphManager.run = _run_with_dtype_align


class _UnifiedMegaKernel(mk.FusedMoEKernel):
    """Bypass stock M==0 early-return so empty EP ranks still enter IPC collectives."""

    def apply(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        shared_experts: torch.nn.Module | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del (
            w1,
            w2,
            activation,
            global_num_experts,
            expert_map,
            shared_experts,
            shared_experts_input,
        )
        if apply_router_weight_on_input:
            raise ValueError("DeepGEMM MegaMoE applies router weights after GEMM2")
        # _UnifiedMegaPrepare inherits PassThroughPrepareAndFinalize (supports_async=False),
        # so vLLM 0.36's MoERunner schedules shared_experts externally and expects only
        # the routed output tensor here.
        output = torch.empty(
            hidden_states.shape,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        self.fused_experts.run(output, hidden_states, topk_ids, topk_weights)
        return output


class HcuDeepGemmMegaMoEMethod(FusedMoEMethodBase):
    """Unified model-agnostic DeepGEMM MegaMoE method for CT FP8, CT W4A8 & SlimQuant W4A8."""

    def __init__(
        self,
        weight_quant: Any,
        input_quant: Any,
        moe: FusedMoEConfig,
        prefix: str = "",
        *,
        quant_mode: str,
        slimquant_format: bool = False,
        quant_config: Any = None,
    ) -> None:
        if quant_mode not in ("fp8", "w4a8"):
            raise ValueError(f"Unsupported DeepGEMM MegaMoE quant_mode={quant_mode!r}")
        super().__init__(moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.quant_config = quant_config
        self.quant_mode = quant_mode
        self.slimquant_format = bool(slimquant_format)
        self._prefix = prefix
        self._config = get_current_vllm_config_or_none()
        self._capacity = _resolve_capacity(moe, self._config)
        self._packed_ct: RawCTParameters | None = None
        self._processed = False
        self._failure: str | None = None
        self.experts_cls = _UnifiedMegaExperts
        if quant_mode == "fp8":
            self.weight_block_size = None
            self.block_quant = False
            self.static_input_scales = False

    @property
    def supports_eplb(self) -> bool:
        return False

    def maybe_roundup_sizes(
        self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config,
    ):
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if self.quant_mode == "fp8":
            CompressedTensorsW8A8Fp8MoEMethod.create_weights(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
            return

        if self.slimquant_format:
            w13_weight = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // 2,
                    dtype=torch.int8,
                ),
                requires_grad=False,
            )
            w2_weight = torch.nn.Parameter(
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
                    num_experts,
                    2 * intermediate_size_per_partition,
                    1,
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            w2_scale = torch.nn.Parameter(
                torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            layer.register_parameter("w2_weight", w2_weight)
            layer.register_parameter("w13_weight_scale", w13_scale)
            layer.register_parameter("w2_weight_scale", w2_scale)
            layer.register_parameter("w13_input_scale", None)
            layer.register_parameter("w2_input_scale", None)
            set_weight_attrs(w13_weight, extra_weight_attrs)
            set_weight_attrs(w2_weight, extra_weight_attrs)
            scale_attrs = dict(extra_weight_attrs)
            from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported

            scale_attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value
            set_weight_attrs(w13_scale, scale_attrs)
            set_weight_attrs(w2_scale, scale_attrs)
            return

        # CT Channel-W4A8: delegate parameter creation to RawCTParameters.
        self._packed_ct = RawCTParameters(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            extra_weight_attrs.get("weight_loader"),
        )
        extras = {
            k: v
            for k, v in extra_weight_attrs.items()
            if k not in ("weight_loader", "is_transposed", "quant_method")
        }
        for param in layer.parameters(recurse=False):
            set_weight_attrs(param, extras)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig:
        clamp = _activation_clamp(self.moe, layer)
        limit = None if math.isinf(clamp) else clamp
        if self.quant_mode == "fp8":
            return FusedMoEQuantConfig.make(
                torch.float8_e4m3fn,
                per_act_token_quant=True,
                per_out_ch_quant=True,
                w1_scale=getattr(layer, "w13_weight_scale", None),
                w2_scale=getattr(layer, "w2_weight_scale", None),
                gemm1_clamp_limit=limit,
            )
        return FusedMoEQuantConfig.make(
            torch.int8,
            weight_dtype="int4",
            per_act_token_quant=True,
            per_out_ch_quant=True,
            w1_scale=getattr(layer, "w13_weight_scale", None),
            w2_scale=getattr(layer, "w2_weight_scale", None),
            gemm1_clamp_limit=limit,
        )

    def _pack_local_weights(
        self,
        layer: torch.nn.Module,
        mega: Any,
        *,
        use_mls: bool,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
        tuple[str, ...],
    ]:
        """Phase 2: perform all local weight packing after SymmBuffer setup."""
        if self.quant_mode == "fp8":
            w13 = layer.w13_weight.data.contiguous()
            w2 = layer.w2_weight.data.contiguous()
            s13 = layer.w13_weight_scale.data.reshape(w13.shape[0], w13.shape[1]).float().contiguous()
            s2 = layer.w2_weight_scale.data.reshape(w2.shape[0], w2.shape[1]).float().contiguous()
            l1, l2 = mega.transform_weights_for_mega_moe(
                (w13, s13), (w2, s2), mode="w8a8",
            )
            return l1, l2, ("w13_weight", "w2_weight")

        import deepgemm

        pack_hipc = getattr(deepgemm, "pack_w4a8_moe_hipc_weight", None)
        if not callable(pack_hipc):
            raise RuntimeError("DeepGEMM W4A8 MegaMoE requires deepgemm.pack_w4a8_moe_hipc_weight")

        if self.slimquant_format:
            raw_w1 = layer.w13_weight.data.contiguous()
            raw_w2 = layer.w2_weight.data.contiguous()
            # SlimQuant stores scales in the high-nibble INT8 domain (1/16 of
            # CT INT4 scale); DeepGEMM MegaMoE W4A8 expects CT-domain scales
            # and applies its own /16 compensation internally.
            s1 = (layer.w13_weight_scale.data.reshape(raw_w1.shape[0], raw_w1.shape[1]).float() * 16.0).contiguous()
            s2 = (layer.w2_weight_scale.data.reshape(raw_w2.shape[0], raw_w2.shape[1]).float() * 16.0).contiguous()
            p1 = torch.empty_like(raw_w1)
            p2 = torch.empty_like(raw_w2)
            for idx in range(raw_w1.shape[0]):
                sl = slice(idx, idx + 1)
                tiled = mega.tile256_gate_up(raw_w1[sl])
                p1[sl].copy_(pack_hipc(tiled.clone()))
                p2[sl].copy_(pack_hipc(raw_w2[sl].clone()))
            raw_names = ("w13_weight", "w2_weight")
        else:
            raw_w1 = layer.w13_weight_packed.data.contiguous()
            raw_w2 = layer.w2_weight_packed.data.contiguous()
            s1 = layer.w13_weight_scale.data.reshape(raw_w1.shape[0], raw_w1.shape[1]).float().contiguous()
            s2 = layer.w2_weight_scale.data.reshape(raw_w2.shape[0], raw_w2.shape[1]).float().contiguous()
            p1 = torch.empty(
                (raw_w1.shape[0], raw_w1.shape[1], raw_w1.shape[2] * 4),
                dtype=torch.int8,
                device=raw_w1.device,
            )
            p2 = torch.empty(
                (raw_w2.shape[0], raw_w2.shape[1], raw_w2.shape[2] * 4),
                dtype=torch.int8,
                device=raw_w2.device,
            )
            for idx in range(raw_w1.shape[0]):
                sl = slice(idx, idx + 1)
                gate_up = mega.tile256_gate_up(raw_w1[sl])
                p1[sl].copy_(pack_hipc(convert_ct_int4_to_hipc_bytes_(gate_up.clone())))
                p2[sl].copy_(pack_hipc(convert_ct_int4_to_hipc_bytes_(raw_w2[sl].clone())))
            raw_names = ("w13_weight_packed", "w2_weight_packed")

        with torch.inference_mode(False):
            s1 = mega.tile256_gate_up(s1)
            if s2.is_inference():
                s2 = s2.clone()

        if use_mls:
            repack_mls = getattr(getattr(mega, "_C", None), "w4a8_mls_repack_weights", None)
            if not callable(repack_mls):
                raise RuntimeError("DeepGEMM W4A8 MLS requires deepgemm.mega._C.w4a8_mls_repack_weights")
            w13_ob, w13s_ob, w2_ob, w2s_ob = repack_mls(p1, s1, p2, s2)
            return (w13_ob, w13s_ob), (w2_ob, w2s_ob), raw_names

        return (p1, s1), (p2, s2), raw_names

    def validate_weight_update(self, layer: torch.nn.Module, *, operation: str) -> None:
        del layer
        raise RuntimeError(
            f"DeepGEMM MegaMoE cannot update packed weights via {operation}; "
            "restart the worker"
        )

    def _source_weight_device(self, layer: torch.nn.Module) -> torch.device:
        name = (
            "w13_weight"
            if (self.quant_mode == "fp8" or self.slimquant_format)
            else "w13_weight_packed"
        )
        weight = getattr(layer, name, None)
        if not isinstance(weight, torch.Tensor):
            raise ValueError(
                f"DeepGEMM MegaMoE layer {self._prefix} missing parameter {name}"
            )
        return weight.device

    @staticmethod
    def _rollback_ep_buffer(ep_group: Any, buf: Any, created_new: bool) -> None:
        if not created_new or buf is None:
            return
        cache = getattr(ep_group, "_hcu_unified_mega_buffers", None)
        if isinstance(cache, dict):
            for k, v in list(cache.items()):
                if v is buf:
                    del cache[k]
        try:
            buf.destroy()
        except Exception:
            pass

    @torch.inference_mode()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self._failure is not None:
            raise RuntimeError(self._failure)
        if self._processed:
            self._failure = (
                "DeepGEMM MegaMoE packed weights cannot be postprocessed twice; "
                "restart the worker before reloading"
            )
            raise RuntimeError(self._failure)
        if not supports_deepgemm_megamoe(
            self.moe,
            quant_mode=self.quant_mode,
            layer=layer,
            config=self._config,
        ):
            self._failure = (
                f"DeepGEMM MegaMoE ({self.quant_mode}) rejected layer {self._prefix}"
            )
            raise ValueError(self._failure)

        mega = _load_mega_provider()
        if mega is None:
            self._failure = "deepgemm.mega provider unavailable"
            raise RuntimeError(self._failure)

        ep_group = get_ep_group()
        if ep_group.world_size != self.moe.moe_parallel_config.ep_size:
            self._failure = "DeepGEMM MegaMoE EP group world_size differs from MoE config"
            raise ValueError(self._failure)

        use_mls = self.quant_mode == "w4a8" and _uses_w4a8_mls(mega, self.moe, self._capacity)
        use_hang_fix = (
            self.quant_mode == "w4a8"
            and not use_mls
            and _uses_w4a8_hang_fix(mega, self.moe)
        )
        policy = (self.quant_mode, self._capacity, use_mls, use_hang_fix)
        policies = _sync_ep_policy(ep_group, policy)
        if any(peer != policy for peer in policies):
            self._failure = f"DeepGEMM MegaMoE policy mismatch across EP ranks: {policies}"
            raise RuntimeError(self._failure)

        # Pre-check weight-update preflight & parameter presence across all EP
        # ranks before touching any collective IPC buffer.
        pre_error: str | None = None
        pre_exc: BaseException | None = None
        device: torch.device | None = None
        try:
            require_update_preflight()
            device = self._source_weight_device(layer)
        except Exception as exc:
            pre_exc = exc
            pre_error = f"{type(exc).__name__}: {exc}"

        pre_statuses = _sync_ep_status(ep_group, pre_error)
        if any(s is not None for s in pre_statuses):
            self._failure = "DeepGEMM MegaMoE preflight failed"
            if pre_exc is not None:
                raise pre_exc
            first_err = next(s for s in pre_statuses if s is not None)
            raise RuntimeError(
                f"DeepGEMM MegaMoE aborted because peer EP rank failed preflight: {first_err}"
            )
        assert device is not None

        # Phase 1: acquire the symmetric buffer BEFORE weight transformation so
        # DeepGEMM builds whose FP8 weight layout depends on buffer capacity
        # select the exact same layout during packing and launch.
        buf = None
        created_new = False
        p1_error: str | None = None
        p1_exc: BaseException | None = None
        try:
            buf, created_new = _get_or_create_ep_buffer(
                ep_group, mega, device, self.moe, self._capacity, self.quant_mode
            )
        except Exception as exc:
            p1_exc = exc
            p1_error = f"{type(exc).__name__}: {exc}"

        p1_statuses = _sync_ep_status(ep_group, p1_error)
        if any(s is not None for s in p1_statuses):
            self._rollback_ep_buffer(ep_group, buf, created_new)
            self._failure = "DeepGEMM MegaMoE Phase-1 SymmBuffer creation failed"
            if p1_exc is not None:
                raise p1_exc
            first_err = next(s for s in p1_statuses if s is not None)
            raise RuntimeError(
                f"DeepGEMM MegaMoE aborted because peer EP rank failed buffer init: {first_err}"
            )
        assert buf is not None

        # Phase 2: local weight packing with symmetric rollback of any newly
        # created IPC buffer if any rank fails packing.
        local_error: str | None = None
        local_exc: BaseException | None = None
        packed_result = None
        try:
            packed_result = self._pack_local_weights(layer, mega, use_mls=use_mls)
        except Exception as exc:
            local_exc = exc
            local_error = f"{type(exc).__name__}: {exc}"

        statuses = _sync_ep_status(ep_group, local_error)
        if any(s is not None for s in statuses):
            self._rollback_ep_buffer(ep_group, buf, created_new)
            self._failure = "DeepGEMM MegaMoE Phase-2 local weight packing failed"
            if local_exc is not None:
                raise local_exc
            first_err = next(s for s in statuses if s is not None)
            raise RuntimeError(
                f"DeepGEMM MegaMoE aborted because peer EP rank failed packing: {first_err}"
            )

        assert packed_result is not None
        l1, l2, raw_names = packed_result

        clamp = _activation_clamp(self.moe, layer)
        quant = self.get_fused_moe_quant_config(layer)
        self.moe_quant_config = quant

        # Install packed tensors into layer parameters FIRST and rebind l1/l2
        # to the installed parameter views so replace_parameter's in-storage
        # copy does not retain a duplicate copy of every layer's expert weights.
        w1_installed, w2_installed = l1[0], l2[0]
        for idx, name in enumerate(raw_names):
            if hasattr(layer, name):
                packed_t = l1[0] if idx == 0 else l2[0]
                replace_parameter(layer, name, packed_t)
                installed = getattr(layer, name).data
                if idx == 0:
                    w1_installed = installed
                else:
                    w2_installed = installed
        l1 = (w1_installed, l1[1])
        l2 = (w2_installed, l2[1])
        packed_t = None
        del packed_result, packed_t

        experts = _UnifiedMegaExperts(
            self.moe,
            quant,
            mega=mega,
            buffer=buf,
            ep_group=ep_group,
            l1=l1,
            l2=l2,
            quant_mode=self.quant_mode,
            use_mls=use_mls,
            use_hang_fix=use_hang_fix,
            clamp=clamp,
        )
        self.moe_kernel = _UnifiedMegaKernel(_UnifiedMegaPrepare(), experts)
        _patch_dsv41_decoder_replay_input_ids_dtype()

        if self._packed_ct is not None:
            self._packed_ct.state = "ready"
        self._processed = True

        if getattr(ep_group, "rank_in_group", 0) == 0:
            logger.info_once(
                "HCU unified DeepGEMM MegaMoE ready: mode=%s ep=%d E=%d H=%d IH=%d "
                "topk=%d cap=%d mls=%s hang_fix=%s clamp=%g",
                self.quant_mode,
                ep_group.world_size,
                self.moe.num_experts,
                self.moe.hidden_dim,
                self.moe.intermediate_size_per_partition,
                self.moe.experts_per_token,
                buf.num_max_tokens_per_rank,
                use_mls,
                use_hang_fix,
                clamp,
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: torch.nn.Module | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ):
        if self._failure is not None or self.moe_kernel is None:
            raise RuntimeError(self._failure or "DeepGEMM MegaMoE is not initialized")
        w1 = getattr(layer, "w13_weight", getattr(layer, "w13_weight_packed", None))
        w2 = getattr(layer, "w2_weight", getattr(layer, "w2_weight_packed", None))
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )


__all__ = [
    "HcuDeepGemmMegaMoEMethod",
    "supports_deepgemm_megamoe",
]
