# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 HCU sparse MLA. Local methods leave other backends unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from typing import cast
import torch
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    AiterMLAHelper, ROCMAiterMLASparseMetadata, _compact_dcp_indices, flat_kv_row_view,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    triton_convert_req_index_to_global_index as convert_logical_to_global_index,
)
from vllm.v1.attention.backend import AttentionLayer


def build_glm_mrope_axis_map(mrope_section: list[int]) -> list[int]:
    """Select one T/H/W axis per frequency pair using GLM's lane order.

    Each lane starts at `lane % 3` and advances past exhausted sections.
    The returned map covers one half of the cos/sin cache.
    """
    if (
        len(mrope_section) != 3
        or any(section < 0 for section in mrope_section)
        or sum(mrope_section) == 0
    ):
        raise ValueError(
            "GLM MRoPE requires three nonnegative T/H/W sections with a positive sum."
        )

    remaining = list(mrope_section)
    axes = []
    for lane in range(sum(mrope_section)):
        axis = lane % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


@dataclass(frozen=True)
class HCUSparseMLABank:
    """Handle for one explicit sparse attention bank on HCU."""

    topk_width: int


class SparseBanks:
    def __init__(self, impl):
        self._impl = impl

    def __getattr__(self, attr):
        return getattr(self._impl, attr)

    def prepare_sparse_bank(self, topk_width: int) -> HCUSparseMLABank:
        """Return a reusable handle for one explicit sparse KV bank."""
        return HCUSparseMLABank(topk_width=topk_width)

    def build_sparse_bank_csr(
        self,
        bank: HCUSparseMLABank,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        *,
        unstrided: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert logical top-k token indices into compacted physical CSR."""
        num_tokens = logical_topk.shape[0]
        assert logical_topk.shape[-1] == bank.topk_width, (
            f"bank built for top-k width {bank.topk_width}, got "
            f"{logical_topk.shape[-1]}"
        )
        assert attn_metadata.req_id_per_token is not None
        if unstrided:
            block_stride_rows = attn_metadata.block_size
        else:
            _, block_stride_rows = flat_kv_row_view(
                kv_cache, attn_metadata.block_size
            )
        physical, valid_counts = cast(
            "tuple[torch.Tensor, torch.Tensor]",
            convert_logical_to_global_index(
                attn_metadata.req_id_per_token[:num_tokens],
                attn_metadata.block_table,
                logical_topk,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=bank.topk_width,
                return_valid_counts=True,
            ),
        )
        return _compact_dcp_indices(
            physical, counts=valid_counts if num_tokens <= 256 else None
        )

    def prepare_mqa_query(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        layer: AttentionLayer,
    ) -> torch.Tensor:
        """Pack `(ql_nope, q_pe)` into the query tensor expected by sparse MQA."""
        if not isinstance(q, tuple):
            return q
        ql_nope, q_pe = q
        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        fp8_ds_mla_cache = self.kv_cache_dtype == "fp8_ds_mla"
        if fp8_attention and not fp8_ds_mla_cache:
            return layer._decode_concat_quant_fp8_op(  # type: ignore[attr-defined]
                ql_nope, q_pe, layer._q_scale
            )
        packed = self.q_concat_buffer[: ql_nope.shape[0]]
        if q_pe.shape[-1] == 0:
            packed.copy_(ql_nope)
        elif packed.dtype == torch.float16:
            torch.cat((ql_nope, q_pe), dim=-1, out=packed)
        else:
            ops.concat_mla_q(ql_nope, q_pe, packed)
        return packed

    def forward_dual_sparse_banks(
        self,
        q: torch.Tensor,
        window_kv_cache: torch.Tensor,
        window_csr: tuple[torch.Tensor, torch.Tensor],
        prefix_kv_cache: torch.Tensor,
        prefix_csr: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: AttentionLayer,
        *,
        prefix_layer: AttentionLayer | None = None,
    ) -> torch.Tensor:
        """Attend both window and prefix FP8 scalar KV banks in one gfx950 kernel."""
        num_tokens = q.shape[0]
        out_dtype = attn_metadata.attn_out_dtype or torch.bfloat16
        if num_tokens == 0:
            return torch.empty(
                (0, self.num_heads, self.kv_lora_rank),
                dtype=out_dtype,
                device=q.device,
            )

        fp8_dtype = current_platform.fp8_dtype()
        win_indptr, win_packed = window_csr
        pre_indptr, pre_packed = prefix_csr
        win_kv = window_kv_cache.view(fp8_dtype)
        pre_kv = prefix_kv_cache.view(fp8_dtype)
        if win_kv.ndim == 4 and win_kv.shape[2] == 1:
            win_kv = win_kv.squeeze(2)
        if pre_kv.ndim == 4 and pre_kv.shape[2] == 1:
            pre_kv = pre_kv.squeeze(2)

        q_scale = layer._q_scale if q.dtype == fp8_dtype else None
        win_scale = layer._k_scale
        pre_scale = (prefix_layer if prefix_layer is not None else layer)._k_scale

        from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

        output = torch.empty(
            (num_tokens, self.num_heads, self.kv_lora_rank),
            dtype=out_dtype,
            device=q.device,
        )
        sparse_mla_fwd(
            q,
            win_kv,
            win_indptr,
            win_packed,
            self.scale,
            kv_scale=win_scale,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            has_invalid=False,
            dot_precision="fp8",
            q_scale=q_scale,
            out=output,
            extra_kv=pre_kv,
            extra_indptr=pre_indptr,
            extra_indices=pre_packed,
            extra_kv_scale=pre_scale,
            return_lse=False,
        )
        return output

    def forward_sparse_bank(
        self,
        bank: HCUSparseMLABank,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        attn_metadata: ROCMAiterMLASparseMetadata,
        layer: AttentionLayer,
        *,
        kv_layer: AttentionLayer | None = None,
        precomputed_csr: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend one explicit `(kv_cache, logical_topk)` bank and return its LSE.

        Returns `(out [T, H, kv_lora_rank], lse [T, H])` with natural-log LSE so
        multiple banks over different caches can be merged with
        `merge_attn_states`. Rows whose indices are all `-1` return zero output
        and `-inf` LSE.
        """
        assert logical_topk.shape[-1] == bank.topk_width, (
            f"bank built for top-k width {bank.topk_width}, got "
            f"{logical_topk.shape[-1]}"
        )
        num_tokens = q.shape[0]
        out_dtype = attn_metadata.attn_out_dtype or q.dtype
        if num_tokens == 0:
            return (
                torch.empty(
                    (0, self.num_heads, self.kv_lora_rank),
                    dtype=out_dtype,
                    device=q.device,
                ),
                torch.empty((0, self.num_heads), dtype=torch.float32, device=q.device),
            )

        assert attn_metadata.req_id_per_token is not None
        kv_rows, _ = flat_kv_row_view(kv_cache, attn_metadata.block_size)
        if precomputed_csr is not None:
            indptr, packed = precomputed_csr
        else:
            indptr, packed = self.build_sparse_bank_csr(
                bank, kv_cache, logical_topk, attn_metadata, unstrided=False
            )
        has_keys = (indptr[1:] > indptr[:-1]).unsqueeze(-1)
        kv_scale = (kv_layer if kv_layer is not None else layer)._k_scale

        if self.kv_cache_dtype == "fp8_ds_mla":
            if q.dtype != torch.bfloat16:
                raise NotImplementedError(
                    f"fp8_ds_mla sparse bank requires a bf16 query, got {q.dtype}"
                )
            output = torch.empty(
                (num_tokens, q.shape[1], self.kv_lora_rank),
                dtype=out_dtype,
                device=q.device,
            )
            lse = rocm_aiter_ops.triton_sparse_mla_fwd(
                q,
                kv_rows.view(torch.uint8).unsqueeze(1),
                output,
                self.scale,
                indptr,
                packed,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                has_invalid=False,
                return_lse=True,
            )
            assert lse is not None
            output = torch.where(has_keys.unsqueeze(-1), output, 0.0)
            lse = torch.where(has_keys, lse.float(), float("-inf"))
            return output, lse

        fp8_attention = self.kv_cache_dtype.startswith("fp8")
        if fp8_attention:
            kv_rows = kv_rows.view(current_platform.fp8_dtype())
            if q.dtype != current_platform.fp8_dtype():
                orig_shape = q.shape
                q, _ = ops.scaled_fp8_quant(q.view(num_tokens, -1), layer._q_scale)
                q = q.view(orig_shape)

        if q.dtype == torch.bfloat16 and kv_rows.dtype == torch.bfloat16:
            supported_head_buckets: tuple[int, ...] = (16, 32, 64, 128)
            head_dtype_name = "BF16"
        elif (
            q.dtype == current_platform.fp8_dtype()
            and kv_rows.dtype == current_platform.fp8_dtype()
        ):
            supported_head_buckets = (16, 128)
            head_dtype_name = "FP8"
        else:
            raise ValueError(
                "HCU sparse bank attention requires query and KV to both use "
                f"BF16 or both use FP8, got query={q.dtype}, KV={kv_rows.dtype}"
            )

        base_mla_num_heads = AiterMLAHelper.get_actual_mla_num_heads(self.num_heads)
        supported_heads = next(
            (h for h in supported_head_buckets if h >= base_mla_num_heads), None
        )
        if supported_heads is None:
            raise ValueError(
                f"HCU sparse bank attention supports at most 128 padded local "
                f"{head_dtype_name} heads (got {self.num_heads}); increase "
                "tensor_parallel_size"
            )
        q_padded = AiterMLAHelper.get_mla_padded_q(self.num_heads, q, supported_heads)
        out_padded = torch.empty(
            (num_tokens, supported_heads, self.kv_lora_rank),
            dtype=out_dtype,
            device=q.device,
        )
        qo_indptr = (
            attn_metadata.qo_indptr[: num_tokens + 1]
            if attn_metadata.qo_indptr is not None
            else torch.arange(num_tokens + 1, dtype=torch.int32, device=q.device)
        )
        last_page_len = (
            attn_metadata.paged_kv_last_page_len[:num_tokens]
            if attn_metadata.paged_kv_last_page_len is not None
            else torch.ones(num_tokens, dtype=torch.int32, device=q.device)
        )
        lse_padded = rocm_aiter_ops.mla_decode_fwd_lse(
            q_padded,
            kv_rows.unsqueeze(1),
            out_padded,
            self.scale,
            qo_indptr,
            1,
            indptr,
            packed,
            last_page_len,
            q_scale=layer._q_scale,
            kv_scale=kv_scale,
        )
        output = AiterMLAHelper.get_mla_unpadded_o(
            self.num_heads, out_padded, supported_heads
        ).contiguous()
        lse = AiterMLAHelper.get_mla_unpadded_o(
            self.num_heads, lse_padded.unsqueeze(-1), supported_heads
        ).squeeze(-1)
        output = torch.where(has_keys.unsqueeze(-1), output, 0.0)
        lse = torch.where(has_keys, lse.float(), float("-inf"))
        return output, lse
