# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sink-capable FlashMLA sparse backend for HY V4 on HCU.

HY V4 adds a per-head learnable attention sink on top of sparse MLA. The
vendored FlashMLA kernels already accept an ``attn_sink`` argument, but vLLM's
shared ``FLASHMLA_SPARSE`` backend neither advertises sink support nor forwards
the tensor, so the bias would be silently dropped.

This module supplies the missing wiring inside the model package, mirroring how
`vllm.models.deepseek_v4.nvidia.flashinfer_sparse` hands ``sinks`` to the
FlashInfer sparse MLA kernels: subclass the platform backend, declare
`supports_sink`, and thread the sink into every kernel call.

The subclass intentionally keeps the inherited ``get_name()``
(``"FLASHMLA_SPARSE"``). Several shared code paths key off that exact string —
`_canonicalize_sparse_mla_kv_cache_dtype` promotes a quantized KV cache to
``fp8_ds_mla`` for it, and `FlashMLASparseImpl` asserts that layout — so a new
name would silently change KV cache behaviour. Only``supports_sink`` and the
two kernel wrappers differ from the parent.
"""

import math
import os
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.distributed.parallel_state import get_dcp_group
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
import vllm_hcu.platforms.envs as henvs
from vllm_hcu.models.hy_v4.d576_mls import resident_d576_with_sink
from vllm_hcu.models.hy_v4.fp8_kv_dequant import (
    LightOpKVReuseState,
    gather_dequantize_fp8_ds_mla_cache,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    FlashMLASparseMetadata,
)
from vllm_hcu.v1.attention.backends.mla.flashmla_sparse import (
    HcuFlashMLASparseBackend,
    HcuFlashMLASparseImpl,
    HcuFlashMLASparseMetadataBuilder,
)
from vllm_hcu.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer

logger = init_logger("vllm.hcu.hy_v4.hcu_sparse")


def _has_uniform_query_width(
    num_tokens: int,
    num_reqs: int,
    max_query_len: int,
) -> bool:
    """Return whether every request contributes ``max_query_len`` rows."""
    if num_tokens > 0 and max_query_len <= 0:
        raise ValueError(
            "DCP sparse attention requires a positive max_query_len when "
            f"tokens are present; got num_tokens={num_tokens}, "
            f"max_query_len={max_query_len}."
        )
    return (
        num_reqs > 0
        and max_query_len > 0
        and num_tokens == num_reqs * max_query_len
    )


def _lightop_tokens_per_request(
    num_tokens: int,
    num_reqs: int,
    max_query_len: int,
) -> int:
    """Return the LightOp grouping width, or one for a ragged batch."""
    if num_reqs <= 0:
        raise ValueError("DCP sparse attention requires at least one request")
    if _has_uniform_query_width(num_tokens, num_reqs, max_query_len):
        return max_query_len
    # LightOp only accepts one scalar request width. Chunked prefill can be
    # ragged, so treat every query row as an independent group. This disables
    # request-local deduplication while preserving the gather/dequant result.
    return 1


def _lightop_mapping_reuse_group_size(
    metadata: FlashMLASparseMetadata,
    is_prefilling: torch.Tensor | None,
) -> int:
    """Return a reuse width only for uniform, pure target-verify batches."""
    uniform_width = (
        _has_uniform_query_width(
            metadata.num_actual_tokens,
            metadata.num_reqs,
            metadata.max_query_len,
        )
        and metadata.max_query_len > 1
    )
    pure_decode = bool(
        is_prefilling is not None
        and is_prefilling.device.type == "cpu"
        and not is_prefilling[: metadata.num_reqs].any().item()
    )
    return metadata.max_query_len if uniform_width and pure_decode else 1


# Upstream passes tensor slices, but not the batch metadata, to the BF16 kernel.
# Scope the host routing decision to this invocation, including nested calls.
_d576_prefill_impl = ContextVar("hyv4_d576_prefill_impl", default=None)


def _long_context_prefill(metadata, common, pcp_actual_tokens_cpu=None) -> bool:
    """Conservative CPU estimate of TopK occupancy, never a GPU count readback."""
    extra = metadata.fp8_extra_metadata
    if (
        extra is None
        or metadata.fp8_use_mixed_batch
        or extra.num_decodes != 0
        or extra.num_prefills != metadata.num_reqs
        or metadata.num_reqs == 0
        or metadata.topk_tokens != 2048
    ):
        return False
    # Use the authoritative host prefix, not an optimistic upper bound or
    # total sequence length (which includes every query in this step).
    prefix = getattr(common, "_num_computed_tokens_cpu", None)
    if (
        prefix is None
        or prefix.device.type != "cpu"
        or prefix.ndim != 1
        or prefix.numel() < metadata.num_reqs
    ):
        return False
    prefix = prefix[:metadata.num_reqs]
    if pcp_actual_tokens_cpu is not None:
        actual = pcp_actual_tokens_cpu
        if (
            actual.device.type != "cpu"
            or actual.ndim != 1
            or actual.dtype not in (torch.int32, torch.int64)
            or actual.numel() != metadata.num_reqs
            or bool((actual < 0).any())
        ):
            return False
        real_rows = actual > 0
        if not bool(real_rows.any()):
            return False
        # Only the PCP partitioner's authoritative occupancy can exclude a
        # row. A real cold request with prefix zero must still fail this gate.
        prefix = prefix[real_rows]
    return bool((prefix >= metadata.topk_tokens).all())


class HYV4FlashMLASparseMetadataBuilder(HcuFlashMLASparseMetadataBuilder):
    """Mark only pure multi-token decode batches as LightOp reuse groups."""

    supports_pcp_actual_tokens = True

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build: bool = False,
        pcp_actual_tokens_cpu: torch.Tensor | None = None,
    ) -> FlashMLASparseMetadata:
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build,
        )
        if os.getenv("VLLM_HCU_HYV4_D576_MLS", "1") == "1":
            metadata.hyv4_long_d576_prefill = (
                self.vllm_config.model_config.enforce_eager
                and self.vllm_config.parallel_config.decode_context_parallel_size == 1
                and _long_context_prefill(
                    metadata, common_attn_metadata, pcp_actual_tokens_cpu
                )
            )
        metadata.lightop_kv_group_size = _lightop_mapping_reuse_group_size(
            metadata,
            common_attn_metadata.is_prefilling,
        )
        return metadata


class HYV4FlashMLASparseImpl(HcuFlashMLASparseImpl):
    """FlashMLA sparse impl that applies HY V4's per-head learnable sink.

    The sink enters as the ``sinks`` impl kwarg of
    `vllm.model_executor.layers.attention.MLAAttention` and is consumed by the
    FlashMLA kernels, which fold it into the softmax denominator:
    ``out *= exp(lse) / (exp(lse) + exp(sink))``.
    """

    supports_pcp: bool = True
    can_return_lse_for_decode: bool = True
    _resident_d576 = False

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        lightop_kv_reuse_state: LightOpKVReuseState | None = None,
        **mla_args,
    ) -> None:
        # ``SparseMLACommonImpl`` takes explicit keyword arguments only, so the
        # sink has to be removed before the base classes see``mla_args``.
        sinks: torch.Tensor | None = mla_args.pop("sinks", None)
        self._lightop_kv_reuse_state = lightop_kv_reuse_state
        self._is_indexer_producer = indexer is not None
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            topk_indices_buffer=topk_indices_buffer,
            indexer=indexer,
            **mla_args,
        )
        self._validate_sinks(sinks, num_heads)
        self.sinks = sinks
        self._resident_d576 = os.getenv("VLLM_HCU_HYV4_D576_MLS", "1") == "1"
        if self._resident_d576:
            from vllm_hcu.platforms.hcu import on_gfx938

            self._resident_d576 = on_gfx938()
        self._dcp_sinks: torch.Tensor | None = None

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        """Prepare MLA weights and gather static sink shards for DCP."""
        super().process_weights_after_loading(act_dtype)
        self._dcp_sinks = None
        if self.sinks is None or self.dcp_world_size <= 1:
            return

        gathered_sinks = get_dcp_group().all_gather(self.sinks, dim=0)
        expected_heads = self.num_heads * self.dcp_world_size
        if gathered_sinks.ndim != 1 or gathered_sinks.shape[0] != expected_heads:
            raise ValueError(
                "HYV4 FlashMLA DCP attention sinks must gather to shape "
                f"({expected_heads},), but got {tuple(gathered_sinks.shape)}."
            )
        self._dcp_sinks = gathered_sinks

    @staticmethod
    def _validate_sinks(sinks: torch.Tensor | None, num_heads: int) -> None:
        """Reject sink tensors the FlashMLA kernels cannot consume.

        Args:
            sinks: Candidate sink tensor, or None when the layer has no sink.
            num_heads: Local (TP-sharded) query head count of this layer.

        Raises:
            ValueError: If the dtype is not float32 or the shape is not
                ``(num_heads,)``.
        """
        if sinks is None:
            return
        if sinks.dtype != torch.float32:
            raise ValueError(
                "HYV4 FlashMLA sparse attention sinks must have dtype "
                f"torch.float32, but got {sinks.dtype}."
            )
        if sinks.ndim != 1 or sinks.shape[0] != num_heads:
            raise ValueError(
                "HYV4 FlashMLA sparse attention sinks must have shape "
                f"({num_heads},), but got {tuple(sinks.shape)}."
            )

    def _sinks_for_query(
        self,
        q: torch.Tensor,
        head_dim: int,
        kernel_heads: int,
    ) -> torch.Tensor | None:
        """Return the sink laid out for the kernel's query head count.

        Args:
            q: Query tensor, before any head padding.
            head_dim: Axis of ``q`` holding the query heads.
            kernel_heads: Head count the kernel is invoked with, which may
                exceed the query head count because of padding.

        Returns:
            The sink tensor padded to ``kernel_heads`` with ``-inf`` (a no-op
            sink) for the padded lanes, or None when the layer has no sink.

        Raises:
            ValueError: If the sink and query head layouts disagree, or if they
                live on different devices.
        """
        sinks = self.sinks
        if sinks is None:
            return None

        query_heads = q.shape[head_dim]
        dcp_sinks = getattr(self, "_dcp_sinks", None)
        if dcp_sinks is not None and dcp_sinks.shape[0] == query_heads:
            # Each DCP rank includes the virtual sink in its local softmax.
            # Divide its exponential contribution across ranks so the later
            # LSE reduction counts that shared sink exactly once.
            sinks = dcp_sinks - math.log(self.dcp_world_size)
        if sinks.shape[0] != query_heads:
            raise ValueError(
                "HYV4 FlashMLA sparse attention sink head count must match the "
                f"runtime query layout: sinks={sinks.shape[0]}, "
                f"query_heads={query_heads}. The sink must use the same "
                "unpadded head layout as the query."
            )
        if sinks.device != q.device:
            raise ValueError(
                "HYV4 FlashMLA sparse attention sinks and query must be on the "
                f"same device, but got sinks={sinks.device}, query={q.device}."
            )
        if kernel_heads < query_heads:
            raise ValueError(
                "HYV4 FlashMLA sparse kernel head count cannot be smaller than "
                f"the runtime query layout: query_heads={query_heads}, "
                f"kernel_heads={kernel_heads}."
            )
        if kernel_heads == query_heads:
            return sinks

        # Mirror the query padding the kernels require. Reading ``sinks`` here
        # (rather than caching a padded copy at construction time) keeps the
        # values correct for weights loaded after the module is built, and the
        # allocation plus copy are captured in the CUDA graph.
        padded_sinks = sinks.new_full((kernel_heads,), float("-inf"))
        padded_sinks[:query_heads] = sinks
        return padded_sinks

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # The fp8 FlashMLA kernel hardcodes DeepSeek's fp8_ds_mla geometry
        # (pe_dim == 64). When VLLM_HCU_HYV4_FP8_KV_DEQUANT is set, dequantize
        # the fp8 KV cache to BF16 and run the BF16 sparse kernel instead. In
        # HY V4's mixed-batch mode this interception point handles both prefill
        # and decode tokens, so the env var covers both paths.
        if henvs.VLLM_HCU_HYV4_FP8_KV_DEQUANT:
            return self._dequant_bf16_attn(q, kv_c_and_k_pe_cache, topk_indices)

        # q shape: (batch, seq_len, num_heads, head_dim)
        actual_num_heads = q.size(2)
        padded_num_heads = self.fp8_decode_padded_heads
        attn_sink = self._sinks_for_query(q, head_dim=2, kernel_heads=padded_num_heads)

        # Pad query if needed (kernel only supports h_q = 64 or 128)
        if actual_num_heads < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for FP8 sparse decode kernel"
            )
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_num_heads, q.size(3)))
            q_padded[:, :, :actual_num_heads, :] = q
            q = q_padded

        out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            tile_scheduler_metadata=kernel_metadata.scheduler_metadata,
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
            attn_sink=attn_sink,
        )

        # Slice output back to actual head count if we padded
        if actual_num_heads < padded_num_heads:
            out = out[:, :, :actual_num_heads, :]

        return out, lse

    def _forward_fp8_kv_mixed_batch(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
    ) -> torch.Tensor:
        """Run mixed-batch FP8 dequant with the actual request query width."""
        if not henvs.VLLM_HCU_HYV4_FP8_KV_DEQUANT:
            return super()._forward_fp8_kv_mixed_batch(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                attn_metadata,
            )

        topk_indices = triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token,
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
        )

        # The upstream mixed-batch path collapses all requests into one query
        # batch before invoking the FP8 kernel. Recover the per-request width
        # for uniform decode (including MTP verification). Non-uniform prefill
        # cannot be represented by LightOp's scalar request width, so grouping
        # each token independently preserves correctness without deduplication.
        tokens_per_request = _lightop_tokens_per_request(
            attn_metadata.num_actual_tokens,
            attn_metadata.num_reqs,
            attn_metadata.max_query_len,
        )

        attn_out, _ = self._dequant_bf16_attn(
            q.unsqueeze(0),
            kv_c_and_k_pe_cache,
            topk_indices.unsqueeze(0),
            tokens_per_request,
            getattr(attn_metadata, "lightop_kv_group_size", 1),
        )
        return attn_out.squeeze(0)

    def _dequant_bf16_attn(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        tokens_per_request: int | None = None,
        mapping_reuse_group_size: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dequantize the fp8 KV cache to BF16 and run the BF16 sparse kernel.

        Replaces the fp8 FlashMLA kernel (which hardcodes the fp8_ds_mla
        geometry) with the geometry-agnostic BF16 sparse kernel. In HY V4's
        mixed-batch mode this runs for prefill and decode tokens alike, so both
        paths go through ``flash_mla_sparse_fwd`` on the upconverted cache.

        Only the ``num_tokens * topk`` slots the sparse kernel actually reads are
        dequantized, into a compact ``(num_tokens * topk, head_size)`` BF16
        buffer, and ``topk_indices`` (already converted to global cache slots,
        with -1 marking invalid entries) is remapped to that buffer's rows.
        Both ``topk`` and ``num_tokens`` are fixed per step, so the buffer shape
        is fixed and the decode path stays CUDA-graph-capturable.
        ``flash_mla_sparse_fwd`` handles the -1 indices natively.
        """
        num_tokens_b, seq_len, num_heads, head_dim = q.shape
        rope_dim = self.head_size - self.kv_lora_rank
        if tokens_per_request is None:
            tokens_per_request = seq_len

        # Flatten tokens; indices are already global cache slots.
        q_flat = q.reshape(num_tokens_b * seq_len, num_heads, head_dim)
        idx_flat = topk_indices.reshape(num_tokens_b * seq_len, -1)

        # Gather + dequantize only the selected slots; remap indices to the
        # compact buffer's rows.
        reuse_state = getattr(self, "_lightop_kv_reuse_state", None)
        reuse_kwargs = (
            {
                "reuse_state": reuse_state,
                "allow_mapping_reuse": not self._is_indexer_producer,
                "mapping_reuse_group_size": mapping_reuse_group_size,
            }
            if reuse_state is not None
            else {}
        )
        kv_bf16, new_idx = gather_dequantize_fp8_ds_mla_cache(
            kv_c_and_k_pe_cache,
            idx_flat,
            self.kv_lora_rank,
            rope_dim,
            tokens_per_request,
            **reuse_kwargs,
        )

        out = self._bf16_flash_mla_kernel(q_flat, kv_bf16, new_idx)
        out = out.reshape(num_tokens_b, seq_len, num_heads, out.shape[-1])
        return out, None

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output, _ = self._bf16_flash_mla_kernel_with_lse(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            topk_length=topk_length,
        )
        return output

    def _bf16_flash_mla_kernel_with_lse(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q.shape[0]
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        query_heads = q.shape[1]
        needs_padding = query_heads % self.prefill_padding != 0
        kernel_heads = (
            math.ceil(query_heads / self.prefill_padding) * self.prefill_padding
            if needs_padding
            else query_heads
        )
        attn_sink = self._sinks_for_query(q, head_dim=1, kernel_heads=kernel_heads)

        # NOTE(Chen): kernel requires num_local_head to be a multiple of
        # 64 on hopper and 128 on blackwell
        if needs_padding:
            logger.warning_once(
                f"Padding num_heads from {query_heads} to "
                f"{kernel_heads} for BF16 sparse prefill kernel"
            )
            # Zero (not new_empty) the padded lanes: topk_indices is shared by
            # all heads, so the kernel reduces across the head group and NaNs
            # from uninitialized memory would leak into the real heads.
            q_padded = q.new_zeros((q.shape[0], kernel_heads, q.shape[2]))
            q_padded[:, :query_heads, :] = q
            q = q_padded

        topk_indices = topk_indices.view(num_tokens, 1, -1)
        if (
            self._resident_d576
            and _d576_prefill_impl.get() is self
            and num_tokens > 0
            and q.shape[1:] == (64, 576)
            and kv_c_and_k_pe_cache.shape[1:] == (1, 576)
            and kv_c_and_k_pe_cache.shape[0] >= 2048
            and topk_indices.shape[-1] == 2048
            and q.dtype == kv_c_and_k_pe_cache.dtype == torch.bfloat16
            and topk_indices.dtype == torch.int32
            and q.stride(-1) == kv_c_and_k_pe_cache.stride(-1) == topk_indices.stride(-1) == 1
            and min(q.stride(0), q.stride(1), topk_indices.stride(0)) > 0
            and 0 < kv_c_and_k_pe_cache.stride(0) < 8192
        ):
            output, lse = resident_d576_with_sink(
                q, kv_c_and_k_pe_cache, topk_indices, self.softmax_scale,
                attn_sink, topk_length,
            )
            logger.info_once("HY4 D576 MLS consumed flat BF16 KV with native sink")
            return output[:, :query_heads, :], lse[:, :query_heads]

        output, _, lse = flash_mla_sparse_fwd(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            self.softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
        if lse is None:
            raise RuntimeError("HYV4 sparse MLA DCP kernel did not return LSE")

        output = output[:, :query_heads, :]
        lse = lse[:, :query_heads]
        if attn_sink is not None:
            # FlashMLA applies the sink denominator to `output` but documents
            # that its returned LSE excludes the sink. DCP correction needs
            # the denominator that produced `output`, so fold the same sink
            # logit into LSE before the cross-rank log-sum-exp reduction.
            lse = torch.logaddexp(
                lse,
                attn_sink[:query_heads].view(1, query_heads),
            )
        return output, lse

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.dcp_world_size <= 1:
            if self._resident_d576:
                selected = self if getattr(attn_metadata, "hyv4_long_d576_prefill", False) else None
                token = _d576_prefill_impl.set(selected)
                try:
                    return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
                finally:
                    _d576_prefill_impl.reset(token)
            return super().forward_mqa(
                q,
                kv_c_and_k_pe_cache,
                attn_metadata,
                layer,
            )

        if isinstance(q, tuple):
            from vllm import _custom_ops as ops

            ql_nope, q_pe = q
            q = self.q_concat_buffer[: ql_nope.shape[0]]
            ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]
        topk_indices, topk_length = triton_filter_and_convert_dcp_index(
            attn_metadata.req_id_per_token[:num_actual_toks],
            attn_metadata.block_table,
            topk_indices,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=(
                attn_metadata.cp_kv_cache_interleave_size
            ),
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            return_valid_counts=True,
        )

        if self.kv_cache_dtype == "fp8_ds_mla":
            rope_dim = self.head_size - self.kv_lora_rank
            tokens_per_request = _lightop_tokens_per_request(
                num_actual_toks,
                attn_metadata.num_reqs,
                attn_metadata.max_query_len,
            )
            reuse_state = getattr(self, "_lightop_kv_reuse_state", None)
            reuse_kwargs = (
                {
                    "reuse_state": reuse_state,
                    "allow_mapping_reuse": False,
                    "mapping_reuse_group_size": 1,
                }
                if reuse_state is not None
                else {}
            )
            cache, kernel_indices = gather_dequantize_fp8_ds_mla_cache(
                kv_c_and_k_pe_cache,
                topk_indices,
                self.kv_lora_rank,
                rope_dim,
                tokens_per_request,
                **reuse_kwargs,
            )
        else:
            cache = kv_c_and_k_pe_cache
            kernel_indices = topk_indices

        attn_out, lse = self._bf16_flash_mla_kernel_with_lse(
            q,
            cache,
            kernel_indices,
            topk_length=topk_length,
        )
        empty_rows = topk_length == 0
        attn_out.masked_fill_(empty_rows.view(-1, 1, 1), 0.0)
        if self.sinks is None:
            lse.masked_fill_(empty_rows.view(-1, 1), float("-inf"))
        return attn_out, lse


class HYV4FlashMLASparseBackend(HcuFlashMLASparseBackend):
    """``FLASHMLA_SPARSE`` with attention-sink support for HY V4.

    Keeps the parent's name, metadata and builder; only the impl class and the
    sink capability differ. See the module docstring for why the name is reused.
    """

    @staticmethod
    def get_impl_cls() -> type[HYV4FlashMLASparseImpl]:
        return HYV4FlashMLASparseImpl

    @staticmethod
    def get_builder_cls() -> type[HYV4FlashMLASparseMetadataBuilder]:
        return HYV4FlashMLASparseMetadataBuilder

    @classmethod
    def supports_sink(cls) -> bool:
        return True
