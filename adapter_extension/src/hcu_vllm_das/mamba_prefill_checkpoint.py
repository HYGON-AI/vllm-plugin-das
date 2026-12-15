# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Internal GDN and PLE prefill checkpoint export for vLLM 0.33 on HCU.

Reuses vLLM 0.33 Core's ``MambaPrefillCheckpointBuilder`` and
``MambaPrefillCheckpointMetadata`` across GDN and PLE attention metadata
builders, and supplies the HCU GDN recurrence (native AITER HIP checkpoint
kernel from aiter-das PR #41 when available, with Triton fallback) and AMD
Qwen4Exp PLE conv-history checkpoint export.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
import functools
import importlib
import inspect
import logging

import torch

from vllm.triton_utils import tl, triton

from .environment import (
    mamba_prefill_checkpoint_backend,
    mamba_prefill_checkpoint_enabled,
)

logger = logging.getLogger(__name__)

GDN_TARGET_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
PLE_TARGET_MODULE = "vllm.models.qwen4_exp.amd.ple_layer"
GDN_CHECKPOINT_ALIGNMENT = 64
_MARKER = "_hcu_prefill_checkpoint_applied"
_ACTIVE_GDN: ContextVar[GDNCheckpointContext | None] = ContextVar(
    "hcu_gdn_prefill_checkpoint", default=None
)

_AITER_CHECKPOINT_MODULES = ("aiter.ops.fla", "aiter_kernel.ops.fla")
_AITER_CHECKPOINT_POSITIONAL = (
    "k",
    "w",
    "u",
    "g",
    "gk",
    "initial_state",
    "initial_state_indices",
    "output_final_state",
    "chunk_size",
    "save_new_value",
    "cu_seqlens",
    "chunk_indices",
    "chunk_offsets",
    "use_exp2",
    "transpose_state_layout",
    "kernel_cfg",
    "checkpoint_state",
    "checkpoint_offsets",
    "checkpoint_state_indices",
    "null_state_index",
)
_AITER_CHECKPOINT_DEFAULTS = {
    "g": None,
    "gk": None,
    "initial_state": None,
    "initial_state_indices": None,
    "output_final_state": True,
    "chunk_size": 64,
    "save_new_value": True,
    "cu_seqlens": None,
    "chunk_indices": None,
    "chunk_offsets": None,
    "use_exp2": False,
    "transpose_state_layout": True,
    "kernel_cfg": None,
    "checkpoint_state": None,
    "checkpoint_offsets": None,
    "checkpoint_state_indices": None,
    "null_state_index": -1,
}


def enabled() -> bool:
    return mamba_prefill_checkpoint_enabled()


def _matches_aiter_checkpoint_signature(kernel: object) -> bool:
    if not callable(kernel):
        return False
    try:
        signature = inspect.signature(kernel)
    except (TypeError, ValueError):
        return False
    params = tuple(signature.parameters.values())
    if tuple(param.name for param in params) != _AITER_CHECKPOINT_POSITIONAL:
        return False
    for param in params:
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return False
        if param.name in _AITER_CHECKPOINT_DEFAULTS:
            if param.default != _AITER_CHECKPOINT_DEFAULTS[param.name]:
                return False
        elif param.default is not inspect.Parameter.empty:
            return False
    return True


@functools.lru_cache(maxsize=1)
def aiter_checkpoint_kernel():
    """Resolve AITER's native HIP FP32-checkpoint GDN recurrence when available.

    Supports ``aiter.ops.fla`` (aiter-das PR #41) as the primary package and
    preserves transitive import failures. Returns ``None`` if AITER is absent
    or is an older build lacking the ``checkpoint_state`` ABI.
    """
    for module_name in _AITER_CHECKPOINT_MODULES:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name is None or not module_name.startswith(exc.name):
                raise
            continue
        kernel = getattr(
            module, "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64", None
        )
        if _matches_aiter_checkpoint_signature(kernel):
            return kernel
        # Installed package exists but lacks the checkpoint ABI.
        return None
    return None


@dataclass
class GDNCheckpointContext:
    metadata: object
    recurrent_state: torch.Tensor
    conv_history_len: int
    exported: bool = False


def _aiter_inputs_supported(
    k: torch.Tensor, v: torch.Tensor, g: torch.Tensor | None
) -> bool:
    return (
        k.is_cuda
        and k.shape[-1] == 128
        and v.shape[-1] == 128
        and k.dtype in (torch.bfloat16, torch.float16)
        and (g is None or g.dtype == torch.float32)
    )


def _resolve_checkpoint_backend(
    requested: str,
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None,
) -> str:
    if requested == "triton":
        return "triton"
    if requested in ("aiter", "hcu-aiter"):
        if aiter_checkpoint_kernel() is None:
            raise RuntimeError(
                "Requested AITER GDN checkpoint backend, but "
                "aiter.ops.fla.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 "
                "with checkpoint_state ABI is unavailable"
            )
        if not _aiter_inputs_supported(k, v, g):
            raise RuntimeError(
                "Requested AITER GDN checkpoint backend requires CUDA BF16/FP16 "
                "K=V=128 inputs and FP32 gate g"
            )
        return "aiter"
    if requested == "auto":
        if aiter_checkpoint_kernel() is not None and _aiter_inputs_supported(k, v, g):
            return "aiter"
        return "triton"
    raise ValueError(f"Unsupported GDN checkpoint backend: {requested!r}")


@triton.jit
def _store_recurrent_checkpoint(
    snapshots,
    state,
    offsets,
    destinations,
    row_size: tl.constexpr,
    state_stride: tl.constexpr,
    null_state_idx: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    destination = tl.load(destinations + row).to(tl.int64)
    valid_row = (
        (destination != null_state_idx)
        & (destination >= 0)
        & (tl.load(offsets + row) > 0)
    )
    elements = tl.program_id(1) * block + tl.arange(0, block)
    mask = valid_row & (elements < row_size)
    values = tl.load(
        snapshots + row.to(tl.int64) * row_size + elements, mask=mask, other=0
    )
    tl.store(
        state + destination * state_stride + elements,
        values.to(state.dtype.element_ty),
        mask=mask,
    )


def export_conv(
    checkpoint,
    inputs: torch.Tensor,
    state: torch.Tensor,
    starts: torch.Tensor,
    window: int,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Export pre-convolution history windows into checkpoint slots."""
    if window == 0:
        return
    if (
        inputs.ndim != 2
        or state.ndim != 3
        or inputs.shape[1] != state.shape[1]
        or not 0 < window <= state.shape[2]
    ):
        raise RuntimeError("Checkpoint conv history does not match the cache layout")
    offsets_cpu = getattr(checkpoint, "offsets", None)
    if offsets_cpu is not None and any(0 < offset < window for offset in offsets_cpu):
        raise RuntimeError("Checkpoint offset does not contain the full conv history")
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointExporter,
    )

    MambaPrefillCheckpointExporter(state_len=window).export(
        checkpoint,
        raw_qkv=inputs,
        conv_state=state,
        cu_seqlens=starts,
        token_indices=token_indices,
    )


def checkpoint_chunk(
    *,
    checkpoint,
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
    scale: float | None = None,
    checkpoint_backend: str = "auto",
):
    """Run GDN chunked prefill while exporting one interior recurrent checkpoint."""
    from vllm.third_party.flash_linear_attention.ops import chunk as chunk_ops
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    from .fla_prefill_checkpoint import chunk_gated_delta_rule_fwd_h

    q, k, v, g, beta = (tensor.contiguous() for tensor in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = chunk_ops.l2norm_fwd(q), chunk_ops.l2norm_fwd(k)
    g = chunk_ops.chunk_local_cumsum(
        g, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    attention = chunk_ops.chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    attention = chunk_ops.solve_tril(
        A=attention,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=k.dtype,
    )
    weights, values = chunk_ops.recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=attention,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    if tuple(state.stride()[1:]) != (
        state.shape[2] * state.shape[3],
        state.shape[3],
        1,
    ):
        raise RuntimeError("Recurrent checkpoint cache rows must be contiguous")

    resolved = _resolve_checkpoint_backend(checkpoint_backend, k=k, v=v, g=g)
    checkpoint_offsets = checkpoint.checkpoint_offsets
    state_indices = checkpoint.state_indices
    direct = resolved == "aiter" and state.dtype == torch.float32

    if resolved == "aiter":
        recurrence = aiter_checkpoint_kernel()
        if recurrence is None:
            raise RuntimeError("AITER checkpoint kernel became unavailable")
        snapshots = (
            state
            if direct
            else torch.empty(
                (checkpoint_offsets.numel(), v.shape[-2], v.shape[-1], k.shape[-1]),
                dtype=torch.float32,
                device=k.device,
            )
        )
        aiter_initial_state = None
        if initial_state is not None:
            aiter_initial_state = (
                initial_state.to(torch.float32).contiguous()
                if initial_state.dtype != torch.float32
                else initial_state.contiguous()
            )
        aiter_chunk_offsets = chunk_offsets
        if aiter_chunk_offsets is not None and aiter_chunk_offsets.dtype != torch.int64:
            aiter_chunk_offsets = aiter_chunk_offsets.to(torch.int64)
        hidden, new_values, final_state = recurrence(
            k=k,
            w=weights,
            u=values,
            g=g,
            initial_state=aiter_initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=aiter_chunk_offsets,
            transpose_state_layout=True,
            checkpoint_state=snapshots,
            checkpoint_offsets=checkpoint_offsets,
            checkpoint_state_indices=state_indices if direct else None,
            # NULL_BLOCK_ID (0) must never be written when indexing into the
            # cache pool; dense row 0 remains valid when unindexed.
            null_state_index=NULL_BLOCK_ID if direct else -1,
        )
    else:
        snapshots = torch.empty(
            (checkpoint_offsets.numel(), v.shape[-2], v.shape[-1], k.shape[-1]),
            dtype=state.dtype,
            device=k.device,
        )
        hidden, new_values, final_state = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=weights,
            u=values,
            g=g,
            initial_state=(
                initial_state.contiguous() if initial_state is not None else None
            ),
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            checkpoint_state=snapshots,
            checkpoint_offsets=checkpoint_offsets,
        )

    if not direct:
        row_size = snapshots[0].numel()
        _store_recurrent_checkpoint[
            (snapshots.shape[0], triton.cdiv(row_size, 512))
        ](
            snapshots,
            state,
            checkpoint_offsets,
            state_indices,
            row_size,
            state.stride(0),
            NULL_BLOCK_ID,
            512,
        )

    output = chunk_ops.chunk_fwd_o(
        q=q,
        k=k,
        v=new_values,
        h=hidden,
        g=g,
        scale=k.shape[-1] ** -0.5 if scale is None else scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        core_attn_out=core_attn_out,
    )
    return output.to(q.dtype), final_state


def _gdn_layer_capable(layer, config) -> bool:
    if not enabled() or config.cache_config.mamba_cache_mode != "align":
        return False
    if getattr(layer, "gdn_prefill_backend", None) != "triton":
        return False
    if getattr(layer, "conv_kernel_size", 0) - 1 > GDN_CHECKPOINT_ALIGNMENT:
        return False
    backend = mamba_prefill_checkpoint_backend()
    if backend == "aiter":
        return (
            getattr(layer, "head_k_dim", None) == 128
            and getattr(layer, "head_v_dim", None) == 128
            and aiter_checkpoint_kernel() is not None
        )
    return True


def _ple_layer_capable(layer, config) -> bool:
    if not enabled() or config.cache_config.mamba_cache_mode != "align":
        return False
    return getattr(layer, "conv_state_len", 0) <= GDN_CHECKPOINT_ALIGNMENT


def _slice_prefill_checkpoint(checkpoint, count: int):
    total = checkpoint.checkpoint_offsets.numel()
    first = total - count
    if first < 0:
        raise RuntimeError(
            f"Checkpoint metadata has {total} rows, fewer than {count} prefill rows"
        )
    if first == 0:
        return checkpoint
    offsets_cpu = (
        checkpoint.offsets[first:] if checkpoint.offsets is not None else None
    )
    query_lens = (
        checkpoint.query_lens[first:] if checkpoint.query_lens is not None else None
    )
    return replace(
        checkpoint,
        checkpoint_offsets=checkpoint.checkpoint_offsets[first:],
        state_indices=checkpoint.state_indices[first:],
        offsets=offsets_cpu,
        query_lens=query_lens,
    )


def patch_gdn(module=None) -> bool:
    """Enable HCU GDN internal prefill checkpoints without mutating Core files."""
    from .gdn_conv1d import install_checkpoint_wrapper

    if module is None:
        module = importlib.import_module(GDN_TARGET_MODULE)
    layer_cls = module.QwenGatedDeltaNetAttention
    if vars(layer_cls).get(_MARKER, False):
        return False

    original_alignment = layer_cls.get_prefill_checkpoint_alignment
    original_spec = layer_cls.get_kv_cache_spec
    original_core = layer_cls._forward_core
    original_conv = module.causal_conv1d_fn
    original_chunk = module.fla_chunk_gated_delta_rule

    @functools.wraps(original_alignment)
    def get_alignment(self) -> int | None:
        alignment = original_alignment(self)
        if alignment is not None:
            return alignment
        config = getattr(self, "vllm_config", None)
        if config is not None and _gdn_layer_capable(self, config):
            return GDN_CHECKPOINT_ALIGNMENT
        return None

    @functools.wraps(original_spec)
    def get_spec(self, vllm_config):
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_prefill_checkpoint_alignment,
            get_mamba_prefill_checkpoint_grid,
        )
        from vllm.v1.kv_cache_interface import MambaSpec

        spec = original_spec(self, vllm_config)
        if (
            not isinstance(spec, MambaSpec)
            or spec.num_prefill_checkpoint_blocks > 0
            or not _gdn_layer_capable(self, vllm_config)
            or get_mamba_prefill_checkpoint_alignment(vllm_config) is None
        ):
            return spec
        grid = get_mamba_prefill_checkpoint_grid(vllm_config)
        if grid < self.conv_kernel_size - 1:
            return spec
        return replace(
            spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=grid,
        )

    @functools.wraps(original_core)
    def core(self, *args, **kwargs):
        if not enabled():
            return original_core(self, *args, **kwargs)
        metadata = module.get_forward_context().attn_metadata
        metadata = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        checkpoint = getattr(metadata, "checkpoint", None)
        if (
            checkpoint is None
            or getattr(metadata, "flashinfer_checkpoint_plan", None) is not None
            or not getattr(metadata, "num_prefills", 0)
        ):
            return original_core(self, *args, **kwargs)
        context = GDNCheckpointContext(
            metadata=metadata,
            recurrent_state=self.kv_cache[1],
            conv_history_len=self.conv_kernel_size - 1,
        )
        token = _ACTIVE_GDN.set(context)
        try:
            result = original_core(self, *args, **kwargs)
            if not context.exported:
                raise RuntimeError("GDN cache reserved a checkpoint without exporting it")
            return result
        finally:
            _ACTIVE_GDN.reset(token)

    @functools.wraps(original_conv)
    def conv(inputs, *args, **kwargs):
        result = original_conv(inputs, *args, **kwargs)
        context = _ACTIVE_GDN.get()
        if context is not None:
            metadata = context.metadata
            # Export AFTER causal_conv1d_fn so any reused private resumed slot
            # has already supplied its initial conv state.
            export_conv(
                metadata.checkpoint,
                inputs.transpose(0, 1),
                kwargs["conv_states"],
                metadata.non_spec_query_start_loc,
                context.conv_history_len,
            )
        return result

    @functools.wraps(original_chunk)
    def chunk(*args, **kwargs):
        context = _ACTIVE_GDN.get()
        if context is None:
            return original_chunk(*args, **kwargs)
        if args:
            raise RuntimeError("Audited GDN checkpoint call requires named inputs")
        prefill = _slice_prefill_checkpoint(
            context.metadata.checkpoint, len(kwargs["initial_state"])
        )
        result = checkpoint_chunk(
            checkpoint=prefill,
            state=context.recurrent_state,
            checkpoint_backend=mamba_prefill_checkpoint_backend(),
            **kwargs,
        )
        context.exported = True
        return result

    install_checkpoint_wrapper(module, original_conv, conv)
    layer_cls.get_prefill_checkpoint_alignment = get_alignment
    layer_cls.get_kv_cache_spec = get_spec
    layer_cls._forward_core = core
    module.fla_chunk_gated_delta_rule = chunk
    setattr(layer_cls, _MARKER, True)
    return True


def patch_ple(module=None) -> bool:
    """Enable AMD Qwen4Exp PLE internal prefill checkpoints matching Core NVIDIA."""
    if module is None:
        module = importlib.import_module(PLE_TARGET_MODULE)
    layer_cls = module.Qwen4ExpPLELayer
    if vars(layer_cls).get(_MARKER, False):
        return False

    original_alignment = layer_cls.get_prefill_checkpoint_alignment
    original_spec = layer_cls.get_kv_cache_spec
    original_dispatch = layer_cls._short_conv_dilated_dispatch
    dispatch_sig = inspect.signature(original_dispatch)

    @functools.wraps(original_alignment)
    def get_alignment(self) -> int | None:
        alignment = original_alignment(self)
        if alignment is not None:
            return alignment
        cache_config = getattr(self, "cache_config", None)
        if (
            enabled()
            and getattr(cache_config, "mamba_cache_mode", None) == "align"
            and getattr(self, "conv_state_len", 0) <= GDN_CHECKPOINT_ALIGNMENT
        ):
            return 1
        return None

    @functools.wraps(original_spec)
    def get_spec(self, vllm_config):
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_prefill_checkpoint_alignment,
            get_mamba_prefill_checkpoint_grid,
        )
        from vllm.v1.kv_cache_interface import MambaSpec

        spec = original_spec(self, vllm_config)
        if (
            not isinstance(spec, MambaSpec)
            or spec.num_prefill_checkpoint_blocks > 0
            or not _ple_layer_capable(self, vllm_config)
            or get_mamba_prefill_checkpoint_alignment(vllm_config) is None
        ):
            return spec
        grid = get_mamba_prefill_checkpoint_grid(vllm_config)
        if grid < self.conv_state_len:
            return spec
        return replace(
            spec,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=grid,
        )

    @functools.wraps(original_dispatch)
    def dispatch(self, *args, **kwargs):
        result = original_dispatch(self, *args, **kwargs)
        if not enabled():
            return result
        arguments = dispatch_sig.bind(self, *args, **kwargs).arguments
        metadata = arguments["metadata"]
        checkpoint = getattr(metadata, "checkpoint", None)
        if checkpoint is not None and getattr(metadata, "num_prefills", 0) > 0:
            has_spec = getattr(metadata, "spec_sequence_masks", None) is not None
            inputs = arguments["inputs"][: metadata.num_actual_tokens]
            # Export AFTER ple_conv so any reused private resumed slot has
            # already supplied its initial conv state (mirrors nvidia/ple_layer.py).
            export_conv(
                checkpoint,
                inputs,
                arguments["conv_state"],
                metadata.non_spec_query_start_loc,
                self.conv_state_len,
                token_indices=metadata.non_spec_token_indx if has_spec else None,
            )
        return result

    layer_cls.get_prefill_checkpoint_alignment = get_alignment
    layer_cls.get_kv_cache_spec = get_spec
    layer_cls._short_conv_dilated_dispatch = dispatch
    setattr(layer_cls, _MARKER, True)
    return True
