# SPDX-License-Identifier: Apache-2.0
"""Metadata for splitting an HCU Qwen4 long-prefill suffix from decode."""

from itertools import pairwise

import torch
from vllm.models.qwen4_exp.common.qsa_cache import QSAMetadataBuilder, QSAStateBackend

from .qwen4_graph_dispatch import hisparse_options

MIN_QUERY_LENGTH = 512
MIN_CONTEXT_LENGTH = 2048


def _long_prefill_start(common, num_decode_tokens):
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
    start = tokens
    for req in range(num_reqs - 1, -1, -1):
        length = lengths[req]
        if (
            not phases[req]
            or length < MIN_QUERY_LENGTH
            or contexts[req] < max(MIN_CONTEXT_LENGTH, length)
        ):
            break
        start = offsets[req]
    return start if num_decode_tokens <= start < tokens else None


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
            and (metadata.num_decode_tokens > 0 or (
                common_attn_metadata.num_reqs > 1 and hisparse_options(config) is not None
            ))
            and metadata.num_prefill_tokens >= MIN_QUERY_LENGTH
        ):
            start = _long_prefill_start(common_attn_metadata, metadata.num_decode_tokens)
            if metadata.num_decode_tokens:
                metadata._hcu_mixed_prefill_start = start
            # Keep verified CPU boundaries for each long prompt. Core's uniform
            # decode partition can misclassify shorter generation rows.
            if start is not None and hisparse_options(config) is not None:
                offsets = common_attn_metadata.query_start_loc_cpu.tolist()
                first = offsets.index(start)
                if all(b - a <= 1 + config.num_speculative_tokens
                       for a, b in pairwise(offsets[:first + 1])):
                    metadata._hcu_hisparse_split = (first, tuple(offsets[first:]))
                    # Snapshot the validated CPU bounds. MRV2 recycles the
                    # backing tensor, and the device lengths may be shorter.
                    metadata._hcu_prefill_bounds = tuple(
                        common_attn_metadata.seq_lens_cpu_upper_bound[first:].tolist()
                    )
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
