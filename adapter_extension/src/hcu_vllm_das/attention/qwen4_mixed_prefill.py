# SPDX-License-Identifier: Apache-2.0
"""Metadata for splitting an HCU Qwen4 long-prefill suffix from decode."""

from itertools import pairwise

import torch
from vllm.models.qwen4_exp.common.qsa_cache import QSAMetadataBuilder, QSAStateBackend

from .qwen4_graph_dispatch import hisparse_options

MIN_QUERY_LENGTH = 512
MIN_CONTEXT_LENGTH = 2048


def _prefill_layout(common):
    num_reqs = common.num_reqs
    tokens = common.num_actual_tokens
    fields = (
        (common.query_start_loc_cpu, (num_reqs + 1,), torch.int32),
        (common.is_prefilling, (num_reqs,), torch.bool),
        (common.seq_lens_cpu_upper_bound, (num_reqs,), torch.int32),
    )
    if not all(
        value is not None
        and value.device.type == "cpu"
        and value.shape == shape
        and value.dtype == dtype
        for value, shape, dtype in fields
    ):
        return None
    offsets = common.query_start_loc_cpu.tolist()
    if offsets[0] != 0 or offsets[-1] != tokens:
        return None
    lengths = [end - start for start, end in pairwise(offsets)]
    if any(length <= 0 for length in lengths):
        return None
    phases = common.is_prefilling.tolist()
    contexts = common.seq_lens_cpu_upper_bound.tolist()
    return offsets, lengths, phases, contexts


def _suffix_start(layout, num_decode_tokens, *, min_query=1, min_context=1):
    offsets, lengths, phases, contexts = layout
    first = len(lengths)
    for req in reversed(range(first)):
        if (offsets[req] < num_decode_tokens or not phases[req] or lengths[req] < min_query
                or contexts[req] < max(min_context, lengths[req])):
            break
        first = req
    if first < len(lengths):
        return first
    return None


class HcuMixedPrefillMetadataBuilder(QSAMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        config = self.vllm_config
        parallel = config.parallel_config
        # Adaptive verification can rewrite request offsets on device.
        if (
            not fast_build
            and self.is_circular_buffer
            and config.use_v2_model_runner
            and not getattr(
                config.speculative_config, "enable_adaptive_verification", False
            )
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and common_attn_metadata.num_reqs > 1
            and metadata.num_prefill_tokens > 0
        ):
            g12 = metadata.num_decode_tokens > 0 and metadata.num_prefill_tokens >= MIN_QUERY_LENGTH
            stage = hisparse_options(config) is not None
            if not (g12 or stage):
                return metadata
            layout = _prefill_layout(common_attn_metadata)
            if layout is None:
                return metadata
            offsets, lengths, _, contexts = layout
            if g12:
                start = _suffix_start(layout, metadata.num_decode_tokens,
                                      min_query=MIN_QUERY_LENGTH, min_context=MIN_CONTEXT_LENGTH)
                metadata._hcu_mixed_prefill_start = offsets[start] if start is not None else None
            # Staging depends on page capacity, not the G12 tile thresholds.
            # Only the bounded decode prefix may use the physical reader.
            if stage:
                first = _suffix_start(layout, metadata.num_decode_tokens)
                if first is not None and all(
                    n <= 1 + config.num_speculative_tokens for n in lengths[:first]
                ):
                    metadata._hcu_hisparse_split = (first, tuple(offsets[first:]))
                    # Snapshot the validated CPU bounds. MRV2 recycles the
                    # backing tensor, and the device lengths may be shorter.
                    metadata._hcu_prefill_bounds = tuple(contexts[first:])
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # The base capture method delegates to self.build(0, metadata).
        # Bypass our override so this graph never carries a request-phase split.
        return super().build(0, common_attn_metadata)


class HcuMixedPrefillStateBackend(QSAStateBackend):
    @staticmethod
    def get_builder_cls() -> type[QSAMetadataBuilder]:
        return HcuMixedPrefillMetadataBuilder


def raw_state_backend() -> type[QSAStateBackend]:
    return HcuMixedPrefillStateBackend
