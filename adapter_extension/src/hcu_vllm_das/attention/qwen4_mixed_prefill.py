# SPDX-License-Identifier: Apache-2.0
"""Metadata for splitting an HCU Qwen4 long-prefill suffix from decode."""

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

from itertools import pairwise

import torch
from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadataBuilder, QSAIndexerBackend

MIN_QUERY_LENGTH = 512
MIN_CONTEXT_LENGTH = 2048


def _long_prefill_layout(common, num_decode_tokens):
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
    first = num_reqs
    for req in range(num_reqs - 1, -1, -1):
        length = lengths[req]
        if (
            not phases[req]
            or length < MIN_QUERY_LENGTH
            or contexts[req] < max(MIN_CONTEXT_LENGTH, length)
        ):
            break
        first = req
    if num_decode_tokens <= offsets[first] < tokens:
        # Snapshot the verified bounds before Core recycles its CPU buffers.
        return first, tuple(offsets[first:]), tuple(contexts[first:])
    return None


class HcuMixedPrefillMetadataBuilder(QSAIndexerMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        config = self.vllm_config
        parallel = config.parallel_config
        # Adaptive verification can rewrite request offsets on device.
        if (
            not fast_build
            and self.is_circular_buffer
            and uses_gpu_model_runner(config)
            and not getattr(
                config.speculative_config, "enable_adaptive_verification", False
            )
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and metadata.num_prefill_tokens >= MIN_QUERY_LENGTH
        ):
            options = (getattr(config, "additional_config", None) or {}).get("hcu_qwen4_hisparse")
            resident = options and "resident_size" in options and common_attn_metadata.num_reqs > 1
            if metadata.num_decode_tokens or resident:
                layout = _long_prefill_layout(common_attn_metadata, metadata.num_decode_tokens)
                if layout is not None:
                    if metadata.num_decode_tokens:
                        metadata._hcu_mixed_prefill_start = layout[1][0]
                    if resident:
                        metadata._hcu_prefill_split = layout
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # The base capture method delegates to self.build(0, metadata).
        # Bypass our override so this graph never carries a request-phase split.
        return super().build(0, common_attn_metadata)


class HcuMixedPrefillStateBackend(QSAIndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[QSAIndexerMetadataBuilder]:
        return HcuMixedPrefillMetadataBuilder


def raw_state_backend() -> type[QSAIndexerBackend]:
    return HcuMixedPrefillStateBackend
