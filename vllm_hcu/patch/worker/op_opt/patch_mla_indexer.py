# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""HCU DeepSeek sparse-MLA indexer runtime adapter."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    PatchCompatibilityError,
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_exact_signature,
)

TARGET_MODULE = "vllm.v1.attention.backends.mla.indexer"
PATCH_ID = "worker.op_opt.mla.indexer_hcu"
TARGETS = (
    f"{TARGET_MODULE}.split_indexer_prefill_chunks",
    f"{TARGET_MODULE}.split_decodes_and_prefills",
    f"{TARGET_MODULE}.DeepseekV32IndexerMetadataBuilder.build",
    f"{TARGET_MODULE}.DeepseekV32IndexerMetadataBuilder._prepare_decode_tensors",
)
_MARKER = "_vllm_hcu_mla_indexer_applied"
_WRAPPER = "_vllm_hcu_mla_indexer_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    indexer = load_exact_module(TARGET_MODULE, module)
    builder_cls = require_class(indexer, "DeepseekV32IndexerMetadataBuilder", f"{TARGET_MODULE}.DeepseekV32IndexerMetadataBuilder")
    wrapped = (
        (indexer, "split_indexer_prefill_chunks", TARGETS[0], _WRAPPER),
        (indexer, "split_decodes_and_prefills", TARGETS[1], _WRAPPER),
        (builder_cls, "build", TARGETS[2], _WRAPPER),
        (builder_cls, "_prepare_decode_tensors", TARGETS[3], _WRAPPER),
    )
    if already_applied(indexer, _MARKER, wrapped):
        return False
    split_chunks = require_callable(indexer, "split_indexer_prefill_chunks", TARGETS[0])
    require_exact_signature(
        split_chunks, TARGETS[0],
        positional=("seq_lens_cpu", "query_lens_cpu", "workspace_size", "max_logits_bytes", "request_offset"),
        defaults={"request_offset": 0},
    )
    split_batch = require_callable(indexer, "split_decodes_and_prefills", TARGETS[1])
    require_exact_signature(
        split_batch, TARGETS[1],
        positional=("common_attn_metadata", "decode_threshold", "require_uniform", "treat_short_extends_as_decodes"),
        defaults={"decode_threshold": 1, "require_uniform": False,
                  "treat_short_extends_as_decodes": True},
    )
    build = require_callable(builder_cls, "build", TARGETS[2])
    require_exact_signature(
        build, TARGETS[2],
        positional=("self", "common_prefix_len", "common_attn_metadata", "fast_build"),
        defaults={"fast_build": False},
    )

    prepare_decode = require_callable(builder_cls, "_prepare_decode_tensors", TARGETS[3])
    require_exact_signature(
        prepare_decode,
        TARGETS[3],
        positional=(
            "self", "seq_lens", "block_table", "decode_lens",
            "decode_lens_cpu", "query_start_loc", "num_decodes",
            "num_decode_tokens", "use_native", "next_n", "max_decode_len",
        ),
    )

    @functools.wraps(prepare_decode)
    def hcu_prepare_decode(
        self, seq_lens, block_table, decode_lens, decode_lens_cpu,
        query_start_loc, num_decodes, num_decode_tokens, use_native,
        next_n, max_decode_len,
    ):
        result = prepare_decode(
            self, seq_lens, block_table, decode_lens, decode_lens_cpu,
            query_start_loc, num_decodes, num_decode_tokens, use_native,
            next_n, max_decode_len,
        )
        if self.compress_ratio > 1 and not use_native and max_decode_len == 1:
            # Single-token decode is compressed per request in upstream build().
            # DP dummy batches can include extra token-padding rows; build()
            # adds those zeros after copying the actual request lengths.
            result = (result[0][:num_decodes], *result[1:])
        return result

    @functools.wraps(split_chunks)
    def hcu_split_chunks(seq_lens_cpu, query_lens_cpu, workspace_size,
                         max_logits_bytes, request_offset=0):
        chunks = split_chunks(seq_lens_cpu, query_lens_cpu, workspace_size,
                              max_logits_bytes, request_offset)
        return [
            (req_slice, query_slice)
            for req_slice, query_slice in chunks
            if query_slice.stop > query_slice.start
        ]

    @functools.wraps(split_batch)
    def hcu_split_batch(common_attn_metadata, decode_threshold=1,
                        require_uniform=False,
                        treat_short_extends_as_decodes=None):
        if getattr(common_attn_metadata, "is_prefilling", None) is None:
            # Rebuilt multi-step draft metadata is a uniform decode batch and
            # intentionally has no prefill mask. Current upstream callers may
            # still pass False here for target-model short-extend splitting.
            treat_short_extends_as_decodes = True
        elif treat_short_extends_as_decodes is None:
            treat_short_extends_as_decodes = False
        return split_batch(
            common_attn_metadata, decode_threshold, require_uniform,
            treat_short_extends_as_decodes,
        )

    @functools.wraps(build)
    def hcu_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        from vllm_hcu.model_executor.layers.attention.pcp import (
            effective_pcp_metadata_world_size,
        )

        configured_builder_pcp_size = int(getattr(self, "pcp_world_size", 1))
        logical_builder_pcp_size = effective_pcp_metadata_world_size(
            configured_builder_pcp_size
        )
        override_builder_pcp_size = (
            hasattr(self, "pcp_world_size")
            and logical_builder_pcp_size != configured_builder_pcp_size
        )
        if override_builder_pcp_size:
            # Upstream compressed-slot metadata gathers with this builder
            # field. Replicated MTP target rows already own complete slots, so
            # the builder must observe the logical PCP width before it builds.
            self.pcp_world_size = logical_builder_pcp_size
        try:
            result = build(
                self, common_prefix_len, common_attn_metadata, fast_build
            )
        finally:
            if override_builder_pcp_size:
                self.pcp_world_size = configured_builder_pcp_size

        result.num_kv_actual_tokens = getattr(
            common_attn_metadata, "num_kv_actual_tokens",
            common_attn_metadata.num_actual_tokens,
        )
        result.indexer_page_size = getattr(
            getattr(self, "kv_cache_spec", None), "storage_block_size", None
        )
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is None:
            result.pcp_world_size = effective_pcp_metadata_world_size(
                int(getattr(common_attn_metadata, "pcp_world_size", 1))
            )
        else:
            parallel_config = getattr(vllm_config, "parallel_config", None)
            pcp_world_size = getattr(
                parallel_config,
                "prefill_context_parallel_size",
                None,
            )
            if pcp_world_size is None:
                raise PatchCompatibilityError(
                    "required vLLM 0.25.1 prefill_context_parallel_size "
                    "is missing from sparse indexer metadata builder"
                )
            result.pcp_world_size = effective_pcp_metadata_world_size(
                int(pcp_world_size)
            )
        # HCU's AITER, lightop, and torch paged-MQA paths do not consume the
        # upstream DeepGEMM schedule metadata. In particular, lightop builds
        # its schedule internally when called with ``schedule_meta=None``.
        # Precomputing it here rejects valid flattened MTP2 batch widths (for
        # example 1024 requests x 3 target tokens) before model execution.
        return result

    for function in (hcu_split_chunks, hcu_split_batch, hcu_build, hcu_prepare_decode):
        setattr(function, _WRAPPER, True)
    setattr(indexer, "_vllm_hcu_original_split_indexer_prefill_chunks", split_chunks)
    setattr(indexer, "_vllm_hcu_original_split_decodes_and_prefills", split_batch)
    setattr(builder_cls, "_vllm_hcu_original_build", build)
    setattr(indexer, "split_indexer_prefill_chunks", hcu_split_chunks)
    setattr(indexer, "split_decodes_and_prefills", hcu_split_batch)
    setattr(builder_cls, "build", hcu_build)
    setattr(builder_cls, "_prepare_decode_tensors", hcu_prepare_decode)
    setattr(indexer, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGET_MODULE", "TARGETS", "apply", "apply_to_module"]
