# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.

from __future__ import annotations

import os

import torch


# Opt-in decode gather; prefill staging is unchanged (TODO: HiSparse prefill).
def _install_hisparse_decode_gather() -> bool:
    if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
        return False
    if (os.environ.get("VLLM_HCU_HISPARSE_RESIDENCY") != "1"
            and os.environ.get("VLLM_HCU_HISPARSE_GATHER") != "1"):
        return False
    from vllm_hcu.hisparse import sparse_gather

    return sparse_gather.install_from_env()


try:
    _install_hisparse_decode_gather()
except Exception:  # pragma: no cover - optional experiment path
    pass

def _sparse_prefill_dispatch_enabled() -> bool:
    """Switch for the upstream separate-prefill/decode FP8 route (default ON).

    K3.1 DSA gfx938: 96 heads / TP4 leaves 24 local heads, so the upstream
    builder picks the fp8 mixed-batch route and prefill tokens run on the
    fp8 *decode* splitkv kernel (h padded to 64, decode tile schedule) --
    the dominant prefill-step cost. The separate route instead runs prefill
    chunks on flash_mla_cuda.sparse_prefill_fwd (DSA h64 prefill kernels,
    incl. the topk2048 fast variant matching dsa_config.index_topk).

    Enabled by default for the stock mixed forms the builder gate admits
    (fp8 KV cache, per-rank heads below the bf16 prefill threshold, DCP==1).

    Kill switches, in priority order:
      * env VLLM_HCU_SPARSE_PREFILL_DISPATCH / KIMI3_SPARSE_PREFILL_DISPATCH
        set to 0/false/off/no -> disabled; 1/true/on/yes -> enabled;
      * an empty file ``.sparse_prefill_dispatch.off`` next to this module ->
        disabled.  Preferred for turning it off: worker procs on this stack
        drop non-allowlisted env vars through the spawn chain, so a disk
        marker is the rank-agnostic off-ramp.
    """
    for _name in (
        "VLLM_HCU_SPARSE_PREFILL_DISPATCH",
        "KIMI3_SPARSE_PREFILL_DISPATCH",
    ):
        _value = os.environ.get(_name, "").strip().lower()
        if _value in ("0", "false", "off", "no"):
            return False
        if _value in ("1", "true", "on", "yes"):
            return True
    _marker = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        ".sparse_prefill_dispatch.off",
    )
    if os.path.exists(_marker):
        return False
    return True
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    MIN_HEADS_FOR_BF16_PREFILL,
    FlashMLASparseBackend,
    FlashMLASparseImpl,
    FlashMLASparseMetadataBuilder,
)

logger = init_logger(__name__)
from vllm.v1.kv_cache_interface import KVCacheLayout
from vllm.v1.worker.workspace import current_workspace_manager


class HcuFlashMLASparseMetadataBuilder(FlashMLASparseMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._vllm_hcu_fp8_mixed_batch_required = (
            self.use_fp8_kv_cache
            and kv_cache_spec.head_size == 512
            and getattr(
                vllm_config.model_config.hf_text_config,
                "qk_rope_head_dim",
                None,
            )
            == 0
        )
        if self._vllm_hcu_fp8_mixed_batch_required:
            # GLM5Next has no RoPE. Use the packed FP8 path for both prefill
            # and decode so both phases use the kernel's 576-wide contract.
            self.fp8_use_mixed_batch = True
        elif any(
            os.environ.get(f"VLLM_HCU_HISPARSE_{mode}") == "1"
            for mode in ("ALIGNMENT", "RESIDENCY", "GATHER", "DEVICE", "EAGER")
        ):
            # One-shot evidence line: this branch is only reached when the
            # packed GLM5Next form does not apply, i.e. exactly at the
            # decision point for the opt-in route below.  info_once() requires
            # hashable args, so render the env snapshot to a single string.
            logger.info_once(
                "[DISPATCH-DBG] kv=%s heads=%s dcp=%s marker_fn=%s env=%s",
                self.use_fp8_kv_cache,
                self.num_heads,
                getattr(
                    vllm_config.parallel_config,
                    "decode_context_parallel_size",
                    1,
                ),
                _sparse_prefill_dispatch_enabled(),
                ",".join(
                    f"{k}={os.environ.get(k)}"
                    for k in (
                        "VLLM_HCU_SPARSE_PREFILL_DISPATCH",
                        "KIMI3_SPARSE_PREFILL_DISPATCH",
                    )
                ),
            )
            if (
                self.use_fp8_kv_cache
                and self.num_heads < MIN_HEADS_FOR_BF16_PREFILL
                and getattr(
                    vllm_config.parallel_config,
                    "decode_context_parallel_size",
                    1,
                )
                == 1
                and _sparse_prefill_dispatch_enabled()
            ):
                # Default ON for the stock mixed forms only (fp8 KV cache,
                # heads < MIN_HEADS_FOR_BF16_PREFILL, DCP==1; see the kill
                # switches in _sparse_prefill_dispatch_enabled). Prefill
                # chunks run the upstream separate route over the native
                # sparse-prefill kernels; the decode leg switches from the
                # mixed call to the equivalent _fp8_decode kernel_metadata
                # call (same fp8 h64 kernel family). GLM5Next is exempt
                # (branch order above); heads>=32 deployments already run
                # separate on stock and are untouched; DCP>1 keeps the
                # upstream init-time guard because this branch never fires
                # there.
                self.fp8_use_mixed_batch = False
                logger.info_once(
                    "HCU sparse MLA: separate prefill route enabled (default); "
                    "prefill chunks run the native sparse-prefill kernels. "
                    "Kill switch: VLLM_HCU_SPARSE_PREFILL_DISPATCH=0 or an "
                    "empty .sparse_prefill_dispatch.off next to this module"
                )

class HcuFlashMLASparseImpl(FlashMLASparseImpl):
    supports_pcp: bool = True
    can_return_lse_for_decode: bool = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fp8_nope = (
            self.kv_cache_dtype == "fp8_ds_mla"
            and self.qk_rope_head_dim == 0
            and self.q_concat_buffer.shape[-1] == 512
        )
        if self._fp8_nope:
            # FlashMLA packs 512 NoPE values with 64 reserved RoPE values.
            # Allocate through the shared workspace so every layer reuses the
            # stable target/draft and DBO lane addresses captured by graphs.
            shape = (*self.q_concat_buffer.shape[:-1], 576)
            self._fp8_nope_query_spec = (shape, self.q_concat_buffer.dtype)
            (self.q_concat_buffer,) = current_workspace_manager().get_simultaneous(
                self._fp8_nope_query_spec
            )
            self._fp8_nope_pe_buffer = self.q_concat_buffer.new_zeros((shape[0], 64))

    def _fp8_flash_mla_kernel(self, q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata):
        if os.environ.get('VLLM_HCU_HISPARSE_RESIDENCY') == '1':
            from vllm_hcu.hisparse.integration.attention_patch import prepare_paged_decode
            prepared=prepare_paged_decode(kv_c_and_k_pe_cache,topk_indices)
            kv_c_and_k_pe_cache,topk_indices=prepared.cache,prepared.indices
        return super()._fp8_flash_mla_kernel(q,kv_c_and_k_pe_cache,topk_indices,kernel_metadata)

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata,
        layer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Match the official ROCm sparse-MLA handling for native NoPE models.
        # The stable concat_mla_q kernel only accepts a 64-wide RoPE component,
        # so materialize the zero-RoPE query in the preallocated graph buffer.
        if isinstance(q, tuple) and q[1].shape[-1] == 0:
            ql_nope, _ = q
            if self._fp8_nope:
                (buffer,) = current_workspace_manager().get_simultaneous(
                    self._fp8_nope_query_spec
                )
            else:
                buffer = self.q_concat_buffer
            q_buffer = buffer[: ql_nope.shape[0]]
            q_buffer[:, : ql_nope.shape[1], : ql_nope.shape[-1]].copy_(ql_nope)
            q = q_buffer[:, : ql_nope.shape[1], :]
            if self._fp8_nope:
                q[..., ql_nope.shape[-1] :].zero_()
        if self.dcp_world_size <= 1:
            return super().forward_mqa(
                q,
                kv_c_and_k_pe_cache,
                attn_metadata,
                layer,
            )
        if self.kv_cache_dtype == "fp8_ds_mla":
            raise RuntimeError("HCU sparse MLA DCP does not support FP8 KV cache")

        from vllm import _custom_ops as ops
        from vllm.v1.attention.backends.mla.sparse_utils import (
            triton_filter_and_convert_dcp_index,
        )

        from vllm_hcu.v1.attention.ops.flashmla import flash_mla_sparse_fwd

        # DCP gathers the query-head dimension before this call. Keep every
        # gathered head and return the kernel LSE so the common MLA runtime can
        # perform its numerically stable cross-rank reduction.
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q = self.q_concat_buffer[: ql_nope.shape[0]]
            ops.concat_mla_q(ql_nope, q_pe, q)

        num_actual_toks = q.shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_actual_toks]
        topk_indices, topk_length = (
            triton_filter_and_convert_dcp_index(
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
        )
        cache = kv_c_and_k_pe_cache.view(
            -1,
            1,
            kv_c_and_k_pe_cache.shape[-1],
        )
        indices = topk_indices.view(num_actual_toks, 1, -1)
        attn_out, _, lse = flash_mla_sparse_fwd(
            q,
            cache,
            indices,
            self.softmax_scale,
            topk_length=topk_length,
        )
        if lse is None:
            raise RuntimeError("HCU sparse MLA DCP kernel did not return LSE")
        empty_rows = topk_length == 0
        attn_out.masked_fill_(empty_rows.view(-1, 1, 1), 0.0)
        lse.masked_fill_(empty_rows.view(-1, 1), float("-inf"))
        return attn_out, lse


class HcuFlashMLASparseBackend(FlashMLASparseBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
            # The aligned implementation converts packed physical rows itself;
            # its manager block may contain several 64-token kernel pages.
            from vllm.v1.attention.backend import MultipleOf
            return [MultipleOf(64)]
        return FlashMLASparseBackend.get_supported_kernel_block_sizes()

    @classmethod
    def customize_spec(cls, spec):
        if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
            from vllm_hcu.hisparse.upstream.flashmla_sparse import FlashMLASparseBackend as Aligned
            return Aligned.customize_spec(spec)
        return super().customize_spec(spec)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # K3.1 packs the per-DSA-layer indexer pages (132 B/token) beside
        # the sparse-MLA latent pages (656 B/token): mixed page sizes are
        # only representable when the layer dim sits inside the block dim
        # (upstream Dots3NotePaddedSparseBackend declares BLHNC for the
        # same reason).  Both records carry a single kv head, so the HND
        # view under BLHNC is byte-identical to the NHD one.
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_builder_cls() -> type[HcuFlashMLASparseMetadataBuilder]:
        if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
            from vllm_hcu.hisparse.upstream.flashmla_sparse import FlashMLASparseMetadataBuilder
            return FlashMLASparseMetadataBuilder
        return HcuFlashMLASparseMetadataBuilder

    @classmethod
    def supports_combination(
        cls,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_mla,
        has_sink,
        use_sparse,
        use_mm_prefix,
        device_capability,
    ) -> str | None:
        from vllm_hcu.platforms import envs as henvs

        if (
            not henvs.optional_custom_op_enabled()
            and kv_cache_dtype not in {None, "auto", "float16", "bfloat16"}
        ):
            return (
                "VLLM_HCU_USE_CUSTOM_OPS=0 routes sparse MLA through "
                "BoltOPs, which supports only BF16/FP16 KV cache; got "
                f"{kv_cache_dtype}."
            )
        return super().supports_combination(
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # The HCU FlashMLA library supports GLM5Next's absorbed D512 path.
        # Retain every size supported by the current official backend.
        return [
            512,
            *(size for size in super().get_supported_head_sizes() if size != 512),
        ]

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE"

    @staticmethod
    def get_impl_cls() -> type[HcuFlashMLASparseImpl]:
        if os.environ.get('VLLM_HCU_HISPARSE_ALIGNMENT') == '1':
            from vllm_hcu.hisparse.upstream.flashmla_sparse import FlashMLASparseImpl
            return FlashMLASparseImpl
        return HcuFlashMLASparseImpl


__all__ = ["HcuFlashMLASparseBackend", "HcuFlashMLASparseImpl"]
