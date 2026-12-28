# SPDX-License-Identifier: Apache-2.0
"""Use Core 0.36 IndexPool metadata, cache bindings and circular tail manager."""

from vllm.models.hy_v4_flash.common.indexpool_cache import (
    POOL_PAGE_SIZE,
    IndexPoolBackend,
    IndexPoolCache,
    IndexPoolMetadata,
    IndexPoolMetadataBuilder,
    IndexPoolTailBackend,
    tail_ring_size,
)


def validate_indexpool_parallelism(vllm_config):
    """The HCU compressed indexer computes unsharded, request-local offsets."""
    parallel = vllm_config.parallel_config
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise NotImplementedError("Flash IndexPool does not support PCP or DCP")


__all__ = [
    "POOL_PAGE_SIZE", "IndexPoolBackend", "IndexPoolCache", "IndexPoolMetadata",
    "IndexPoolMetadataBuilder", "IndexPoolTailBackend", "tail_ring_size",
    "validate_indexpool_parallelism",
]
