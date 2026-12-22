# SPDX-License-Identifier: Apache-2.0
"""Plan the optional D256 paged split and Gather offsets once per batch."""

from itertools import pairwise
from typing import NamedTuple

import torch
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder

from hcu_vllm_das.environment import prefill_gather_enabled, split_pd_enabled

from .prefill_gather import kv_offsets, within_capacity


class _Split(NamedTuple):
    decodes: int
    requests: int
    prefill_max: int
    prefill_offsets: torch.Tensor
    prefill_max_k: int | None
    prefill_total_k_bound: int | None
    prefill_k_offsets: torch.Tensor | None


def _prefill_k_bounds(
    common, metadata, decodes: int, prefill_lengths: list[int]
) -> tuple[int | None, int | None]:
    # A short extend can still attend to a long cached prefix. Read only
    # Core's host bounds, never the device lengths or padded graph rows.
    bounds = getattr(common, "seq_lens_cpu_upper_bound", None)
    if (
        isinstance(bounds, torch.Tensor)
        and bounds.device.type == "cpu"
        and bounds.dtype in (torch.int32, torch.int64)
        and bounds.ndim == 1
        and bounds.numel() >= common.num_reqs
    ):
        upper = bounds[decodes : common.num_reqs].tolist()
        if all(k >= q for k, q in zip(upper, prefill_lengths, strict=True)):
            return min(max(upper), metadata.max_seq_len), sum(upper)

    # Without row bounds, splitting must not newly admit an oversized gather.
    if within_capacity(metadata.query_start_loc.shape[0] - 1, metadata.max_seq_len):
        return metadata.max_seq_len, None
    return None, None


def _eligible(config, spec, *, d256_only: bool = True) -> bool:
    layers = getattr(spec, "kv_cache_specs", None)
    if layers is not None:
        return any(_eligible(config, layer, d256_only=d256_only) for layer in layers.values())
    return (
        (not d256_only or getattr(spec, "head_size", None) == 256)
        and getattr(spec, "dtype", None) in (torch.bfloat16, torch.float16)
        and getattr(spec, "sliding_window", None) is None
        and config.speculative_config is None
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
    )


def _plan(common, metadata, *, gather: bool) -> _Split | None:
    rows = common.num_reqs
    starts = common.query_start_loc_cpu
    if (
        rows < 2
        or metadata.max_query_len <= 1
        or metadata.causal is not True
        or metadata.scheduler_metadata is not None
        or starts is None
        or starts.device.type != "cpu"
        or starts.ndim != 1
        or starts.numel() < rows + 1
    ):
        return None
    offsets = starts[: rows + 1].tolist()
    if offsets[0] != 0 or offsets[-1] != metadata.num_actual_tokens:
        return None
    lengths = [end - start for start, end in pairwise(offsets)]
    decodes = lengths.count(1)
    # Positive lengths and this prefix sum imply all singletons lead the batch.
    if not 0 < decodes < rows or min(lengths) < 1 or offsets[decodes] != decodes:
        return None
    prefill_lengths = lengths[decodes:]
    cuq = metadata.query_start_loc[decodes : rows + 1] - decodes
    max_k, total_k_bound = metadata.max_seq_len, None
    cuk = None
    if gather:
        max_k, total_k_bound = _prefill_k_bounds(common, metadata, decodes, prefill_lengths)
        if max_k is not None and within_capacity(rows - decodes, max_k):
            cuk = kv_offsets(cuq, metadata.seq_lens[decodes:rows])
    return _Split(
        decodes,
        rows,
        max(prefill_lengths),
        cuq,
        max_k,
        total_k_bound,
        cuk,
    )


class HcuMixedPDMetadataBuilder(FlashAttentionMetadataBuilder):
    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        support = super().get_cudagraph_support(vllm_config, kv_cache_spec)
        # A FULL graph would replay a host boundary from a different batch.
        if (
            support is AttentionCGSupport.ALWAYS
            and split_pd_enabled()
            and _eligible(vllm_config, kv_cache_spec)
        ):
            return AttentionCGSupport.UNIFORM_BATCH
        return support

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._mixed_pd = split_pd_enabled() and _eligible(vllm_config, kv_cache_spec)
        self._prefill_gather = prefill_gather_enabled() and _eligible(
            vllm_config, kv_cache_spec, d256_only=False
        )
        if self._mixed_pd:
            self._init_reorder_batch_threshold(reorder_batch_threshold=1)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if fast_build or common_prefix_len or metadata.max_query_len <= 1:
            return metadata
        if self._mixed_pd:
            split = _plan(common_attn_metadata, metadata, gather=self._prefill_gather)
            if split is not None:
                metadata._hcu_mixed_pd = split
                return metadata
        # Keep whole-batch offsets separate from a split's prefill suffix.
        cuq = metadata.query_start_loc
        if (
            self._prefill_gather
            and metadata.causal is True
            and metadata.seq_lens.shape == (cuq.shape[0] - 1,)
            and within_capacity(cuq.shape[0] - 1, metadata.max_seq_len)
        ):
            metadata._hcu_gather_k_offsets = kv_offsets(cuq, metadata.seq_lens)
        return metadata

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # Keep capture on the original single-call path.
        return super().build(0, common_attn_metadata)
