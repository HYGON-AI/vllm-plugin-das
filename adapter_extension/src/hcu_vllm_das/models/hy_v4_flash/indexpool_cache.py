# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-owned pool pages and speculative tail rings for Flash IndexPool."""

from copy import copy
from dataclasses import dataclass, replace
from math import lcm
from typing import TYPE_CHECKING, ClassVar

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    KpoolTailBackend,
)
from vllm.v1.kv_cache_interface import AttentionSpec, CircularBufferSpec

if TYPE_CHECKING:
    from vllm.v1.attention.ops.pcp import PCPTokenMapping

POOL_PAGE_SIZE = 64


def validate_indexpool_parallelism(vllm_config):
    """PCP needs global writes and local queries from the companion builder."""
    from .pcp_runtime import enabled, require_core_contract

    if enabled(vllm_config):
        require_core_contract()
        return
    parallel = vllm_config.parallel_config
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise NotImplementedError("Flash IndexPool does not support PCP or DCP")


@dataclass
class IndexPoolMetadata:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    num_actual_tokens: int
    max_seq_len: int
    write_metadata: "IndexPoolMetadata | None" = None
    pcp: "PCPTokenMapping | None" = None


class IndexPoolMetadataBuilder(AttentionMetadataBuilder[IndexPoolMetadata]):
    _cudagraph_support = AttentionCGSupport.ALWAYS
    uses_pcp_global_write_builder: ClassVar[bool] = True

    def __init__(
        self, kv_cache_spec, layer_names, vllm_config, device, *,
        global_max_num_seqs=None, create_write_builder=True,
    ):
        admission_config = vllm_config
        if global_max_num_seqs is not None:
            # Core doubles only the local DualChunkSwap metadata row bound.
            # Admit the original producer request limit, while retaining the
            # doubled allocation bound below and in the parent constructor.
            if (vllm_config.parallel_config.prefill_context_parallel_size <= 1
                    or type(global_max_num_seqs) is not int
                    or global_max_num_seqs < 1
                    or vllm_config.scheduler_config.max_num_seqs != 2 * global_max_num_seqs):
                raise ValueError("Invalid PCP local/global metadata request bounds")
            admission_config = copy(vllm_config)
            admission_config.scheduler_config = copy(vllm_config.scheduler_config)
            admission_config.scheduler_config.max_num_seqs = global_max_num_seqs
        validate_indexpool_parallelism(admission_config)
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.max_model_len = vllm_config.model_config.max_model_len
        self.pcp_write_metadata_builder = None
        if (create_write_builder
                and vllm_config.parallel_config.prefill_context_parallel_size > 1):
            write_config = copy(vllm_config)
            write_config.scheduler_config = copy(vllm_config.scheduler_config)
            if global_max_num_seqs is not None:
                write_config.scheduler_config.max_num_seqs = global_max_num_seqs
            self.pcp_write_metadata_builder = IndexPoolMetadataBuilder(
                kv_cache_spec, layer_names, write_config, device,
                create_write_builder=False,
            )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        cm = common_attn_metadata
        if cm.dcp_local_seq_lens is not None:
            raise NotImplementedError("Flash IndexPool does not support DCP metadata")
        return IndexPoolMetadata(
            query_start_loc=cm.query_start_loc[: cm.num_reqs + 1],
            seq_lens=cm.seq_lens[: cm.num_reqs],
            block_table=cm.block_table_tensor[: cm.num_reqs],
            num_actual_tokens=cm.num_actual_tokens,
            max_seq_len=cm.max_seq_len,
        )

    def build_for_cudagraph_capture(self, common_attn_metadata):
        """Reserve scoring width for replay beyond the dummy's short context."""
        metadata = self.build(0, common_attn_metadata)
        return replace(metadata, max_seq_len=self.max_model_len)


class IndexPoolBackend(DeepseekV32IndexerBackend):
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Pool groups and scoring rows use the live device query offsets.
        return True

    @staticmethod
    def get_name():
        return "HYV4_FLASH_INDEXPOOL"

    @staticmethod
    def get_builder_cls():
        return IndexPoolMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        if kv_cache_spec is None:
            config = get_current_vllm_config().model_config.hf_text_config
            ratio = config.compressed_indexer_compress_ratio
        else:
            ratio = int(kv_cache_spec.tokens_per_state)
        return [ratio * POOL_PAGE_SIZE]

    @classmethod
    def get_supported_head_sizes(cls):
        return [132]

    @classmethod
    def supports_pcp(cls):
        return True

    @classmethod
    def supports_dcp(cls):
        return False


class IndexPoolTailBackend(KpoolTailBackend):
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Tail writes use the same device offsets to mask unused rows.
        return True

    @staticmethod
    def get_name():
        return "HYV4_FLASH_INDEXPOOL_TAIL"

    @staticmethod
    def get_builder_cls():
        return IndexPoolMetadataBuilder

    @classmethod
    def supports_pcp(cls):
        return True

    @classmethod
    def supports_dcp(cls):
        return False


def tail_ring_size(ratio: int, speculative_tokens: int) -> int:
    return ratio * next_power_of_2(cdiv(ratio + speculative_tokens, ratio))


class IndexPoolCache(DeepseekV32IndexerCache):
    def __init__(self, prefix, cache_config, ratio, *, tail=False):
        validate_indexpool_parallelism(get_current_vllm_config())
        super().__init__(
            head_dim=131 if tail else 132,
            dtype=torch.float32 if tail else torch.uint8,
            prefix=prefix,
            cache_config=cache_config,
        )
        self.ratio = ratio
        self.tail = tail

    def get_attn_backend(self):
        return IndexPoolTailBackend if self.tail else IndexPoolBackend

    def get_kv_cache_spec(self, vllm_config):
        validate_indexpool_parallelism(vllm_config)
        ring = tail_ring_size(self.ratio, vllm_config.num_speculative_tokens)
        if self.tail:
            return CircularBufferSpec(
                block_size=ring,
                num_kv_heads=1,
                head_size=131,
                head_size_v=0,
                dtype=torch.float32,
                dcp_sharded=False,
            )
        spec = super().get_kv_cache_spec(vllm_config)
        assert isinstance(spec, AttentionSpec)
        return replace(
            spec,
            block_size=lcm(
                self.cache_config.block_size, self.ratio * POOL_PAGE_SIZE, ring
            ),
            tokens_per_state=self.ratio,
            dcp_sharded=False,
        )

    def bind_kv_cache(self, kv_cache):
        super().bind_kv_cache(kv_cache)
        if not self.tail and self.kv_cache.shape[1] != POOL_PAGE_SIZE:
            raise ValueError("IndexPool must be bound as 64-state kernel pages")
