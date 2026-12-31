# SPDX-License-Identifier: Apache-2.0
# Derived from the HY4 Flash Core033 PCP experiment (a0eaeca).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash producer state for stock vLLM 0.33.

Core partitions queries into rank-local segments and provides the index that
restores gathered hidden rows to request order. IndexPool also needs a second
view of that batch to write the global, causal cache. The producer owns this
view, including every tensor address retained by a captured graph.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch

from vllm.config import CUDAGraphMode
from vllm.distributed.parallel_state import get_pcp_group
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from .pcp_rows import gather_rows


@dataclass(frozen=True)
class PCPTokenMapping:
    restore_indices: torch.Tensor
    restore_mask: torch.Tensor

    def restore(self, gathered: torch.Tensor) -> torch.Tensor:
        mask = self.restore_mask.view((-1,) + (1,) * (gathered.ndim - 1))
        return gathered.index_select(0, self.restore_indices).masked_fill(~mask, 0)


def pcp_causal_gather(tokens: torch.Tensor, mapping: PCPTokenMapping) -> torch.Tensor:
    rows = gather_rows(get_pcp_group(), tokens)
    return mapping.restore(rows)


class FlashPCPManager(PCPManager):
    """Keep sparse writes global and attention queries local to each PCP rank."""

    _write_buffers = None
    _write_mapping = None
    _write_batch = None
    local_descriptor = None
    dispatch_shape = None

    @staticmethod
    def validate_config(vllm_config, supports_mm_inputs):
        from .pcp_runtime import enabled

        # The stock sparse graph allowlist predates HY4. Admit only the
        # validated text-only producer. No model names or configs are spoofed.
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        if (
            not enabled(vllm_config)
            or not model.use_mla
            or model.is_encoder_decoder
            or supports_mm_inputs
            or vllm_config.lora_config is not None
            or vllm_config.speculative_config is not None
            or parallel.decode_context_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size <= 1
        ):
            raise NotImplementedError("Expected a text-only HY4 Flash PCP producer")
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode.has_full_cudagraphs() and not mode.separate_routine():
            raise NotImplementedError("PCP full graphs require a separate decode routine")

    def init_cache_write(self, attn_groups):
        self._write_buffers = self._write_mapping = self._write_batch = None
        self.local_descriptor = self.dispatch_shape = None
        if not any(g.pcp_write_group for groups in attn_groups for g in groups):
            return
        self._write_buffers = InputBuffers(
            self._max_num_local_reqs // 2, self._max_num_tokens, self.device
        )
        self._write_mapping = PCPTokenMapping(
            torch.zeros(self._max_num_tokens, dtype=torch.long, device=self.device),
            torch.zeros(self._max_num_tokens, dtype=torch.bool, device=self.device),
        )

    def get_batch_shape_for_dispatch(self, num_scheduled_tokens, is_prefilling):
        """Independent maxima. One rank can have more segments but fewer tokens."""
        max_reqs = max_tokens = 0
        for rank in range(self.pcp_world_size):
            lengths = [
                n for _, _, n in self._iter_rank_chunks(
                    rank, num_scheduled_tokens, is_prefilling
                )
            ]
            max_reqs = max(max_reqs, len(lengths))
            max_tokens = max(max_tokens, sum(lengths))
        return max_reqs, max_tokens

    def get_num_tokens_for_dispatch(self, num_scheduled_tokens, is_prefilling):
        # Core 0.33 asks for only the token count. The producer graph manager
        # consumes the local request count once at dispatch, before partition.
        self.dispatch_shape = self.get_batch_shape_for_dispatch(
            num_scheduled_tokens, is_prefilling
        )
        return self.dispatch_shape[1]

    def partition_batch(self, input_batch, batch_desc):
        desc = self.local_descriptor or batch_desc
        self.dispatch_shape = None
        local = super().partition_batch(input_batch, desc)
        if desc.cg_mode == CUDAGraphMode.FULL:
            local.max_query_len = desc.max_query_len or desc.uniform_token_count
        else:
            local.max_query_len = input_batch.max_query_len
        self._stage_write_batch(local, input_batch)
        return local

    def _padded_write_shape(self, local):
        buffers = self._write_buffers
        tokens = min(
            local.num_tokens_after_padding * self.pcp_world_size,
            buffers.max_num_tokens,
        )
        reqs = min(
            local.num_reqs_after_padding * self.pcp_world_size,
            buffers.max_num_reqs,
            tokens,
        )
        if local.max_query_len is not None:
            reqs = min(reqs, max(1, tokens // local.max_query_len))
            tokens = min(tokens, reqs * local.max_query_len)
        return reqs, tokens

    def _stage_write_batch(self, local, batch, *, dummy=False):
        buffers = self._write_buffers
        if buffers is None:
            return
        bucket_reqs, bucket_tokens = self._padded_write_shape(local)
        n, t = batch.num_reqs, batch.num_tokens
        padded_n, padded_t = max(n, bucket_reqs), max(t, bucket_tokens)
        if padded_n > buffers.max_num_reqs or padded_t > buffers.max_num_tokens:
            raise ValueError("Global PCP cache write exceeds the scheduler capacity")
        starts = buffers.query_start_loc[: padded_n + 1]
        starts[: n + 1].copy_(batch.query_start_loc[: n + 1])
        starts[n + 1 :].copy_(batch.query_start_loc[n])
        starts_np = np.full(padded_n + 1, t, dtype=np.int32)
        starts_np[: n + 1] = batch.query_start_loc_np[: n + 1]
        lengths = buffers.seq_lens[:padded_n]
        lengths[:n].copy_(batch.seq_lens[:n])
        lengths[n:].zero_()
        upper = torch.zeros(padded_n, dtype=torch.int32)
        upper[:n].copy_(batch.seq_lens_cpu_upper_bound[:n])
        positions = buffers.positions[:padded_t]
        positions[:t].copy_(batch.positions[:t])
        positions[t:].zero_()
        # Graph replay may follow a longer request. Clear indices, mask and
        # all padded slots, without fetching any lengths from the device.
        mapping = self._write_mapping
        indices = mapping.restore_indices[:padded_t].zero_()
        mapping.restore_mask[:t].fill_(True)
        mapping.restore_mask[t:padded_t].zero_()
        if dummy:
            indices[:t].copy_(torch.arange(t, device=self.device))
        else:
            if self._hidden_restore_idx is None:
                raise RuntimeError("Global PCP writes require the batch restore index")
            indices[:t].copy_(self._hidden_restore_idx)
        self._write_batch = replace(
            batch,
            num_reqs_after_padding=padded_n,
            num_tokens_after_padding=padded_t,
            query_start_loc=starts,
            query_start_loc_np=starts_np,
            seq_lens=lengths,
            seq_lens_cpu_upper_bound=upper,
            positions=positions,
        )

    def prepare_inputs_for_capture_or_profile(self, input_batch):
        self.dispatch_shape = None
        local = super().prepare_inputs_for_capture_or_profile(input_batch)
        if self._write_buffers is not None:
            n, t = self._padded_write_shape(local)
            dummy = InputBatch.make_dummy(
                n, t, self._write_buffers, max_query_len=local.max_query_len
            )
            self._stage_write_batch(local, dummy, dummy=True)
        return local

    def get_dummy_block_tables(self, num_reqs):
        if self._write_batch is not None:
            self._block_tables.get_dummy_block_tables(
                self._write_batch.num_reqs_after_padding
            )
        return super().get_dummy_block_tables(num_reqs)

    def prepare_attn(self, input_batch):
        tables, slots = super().prepare_attn(input_batch)
        batch = self._write_batch
        if batch is not None:
            self._block_tables.gather_block_tables(
                batch.idx_mapping, batch.num_reqs_after_padding
            )
        return tables, slots

    def prepare_slot_mappings(self):
        # Pad the global cache slots before converting to rank-major order.
        batch = self.global_batch
        slots = self._block_tables.compute_slot_mappings(
            batch.idx_mapping,
            batch.query_start_loc,
            batch.positions,
            batch.num_tokens,
            out=self._global_batch_slot_mappings,
        )
        self._global_batch_slot_mappings[:, batch.num_tokens :].fill_(PAD_SLOT_ID)
        return self._convert_to_gathered_slot_mappings(slots)

    def get_dummy_slot_mappings(self, num_tokens):
        if self._global_batch_slot_mappings is not None:
            self._global_batch_slot_mappings.fill_(PAD_SLOT_ID)
        return super().get_dummy_slot_mappings(num_tokens)

    def attach_writes(self, metadata, mode, attn_groups, kv_cache_config, for_capture):
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata

        batch = self._write_batch
        if batch is None:
            return metadata
        full = mode == CUDAGraphMode.FULL
        n = batch.num_reqs_after_padding if full else batch.num_reqs
        t = batch.num_tokens_after_padding if full else batch.num_tokens
        groups = [
            [g.pcp_write_group for g in group if g.pcp_write_group is not None]
            for group in attn_groups
        ]
        writes = build_attn_metadata(
            attn_groups=groups,
            num_reqs=n,
            num_tokens=t,
            query_start_loc_gpu=batch.query_start_loc[: n + 1],
            query_start_loc_cpu=torch.from_numpy(batch.query_start_loc_np[: n + 1]),
            max_query_len=batch.max_query_len or int(batch.num_scheduled_tokens.max()),
            seq_lens=batch.seq_lens,
            max_seq_len=int(batch.seq_lens_cpu_upper_bound.max()),
            block_tables=self._block_tables.input_block_tables,
            slot_mappings=self._global_batch_slot_mappings[:, :t],
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound,
            positions=batch.positions,
            for_cudagraph_capture=for_capture,
        )
        padded = batch.num_tokens_after_padding
        mapping = PCPTokenMapping(
            self._write_mapping.restore_indices[:padded],
            self._write_mapping.restore_mask[:padded],
        )
        for name, write in writes.items():
            metadata[name].write_metadata = write
            metadata[name].pcp = mapping
        return metadata
