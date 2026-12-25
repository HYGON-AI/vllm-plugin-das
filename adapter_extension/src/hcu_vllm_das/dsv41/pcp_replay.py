# SPDX-License-Identifier: Apache-2.0
"""Distribute a long prompt's replay window as well as its initial prefill."""

import os
from dataclasses import replace
from functools import cache

from hcu_adapter.bridges.vllm_dsv41.replay import REPLAY_LIVE_ROWS
from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from ..dsa_prefill_pages import active_prefill_pages


logger = init_logger('vllm.' + __name__)


def supports_balanced_replay(cfg):
    parallel = cfg.parallel_config
    return (os.environ.get('VLLM_HCU_DSV41_BALANCED_PCP_REPLAY', '1') == '1'
            and getattr(cfg.kernel_config, 'moe_backend', None) == 'deep_gemm_mega_moe'
            and cfg.model_config.enforce_eager and cfg.cache_config.swa_bounded_replay
            and parallel.prefill_context_parallel_size in (4, 8)
            and parallel.data_parallel_size == parallel.decode_context_parallel_size == 1
            and cfg.model_config.quantization == 'hcu_dsv41_ct_w4a8'
            and getattr(cfg.model_config.hf_text_config, 'sliding_window', None) == 128)


class V41PCPModelState(DeepseekV41ModelState):
    # Core overlays prompt embeddings from the request's global offset.
    # A PCP rank can own multiple disjoint spans of the same request.
    supports_prompt_embeds = False

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
        if self.supports_mm_inputs and input_batch.pcp is not None and input_batch.num_tokens == 0:
            # Core keeps one zero-length row on an empty rank. Its start can
            # fall inside an image. Hide that row only from embedding lookup,
            # keeping the encoder schedule, padded extent and original PCP batch.
            input_batch = replace(input_batch, req_ids=[])
        return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)


class FixedHTReplayModelState(V41PCPModelState):
    def _prepare_replay_batch(self, input_batch, *args, **kwargs):
        super()._prepare_replay_batch(input_batch, *args, **kwargs)
        replay = self.decoder_replay_layers.replay_batch
        if input_batch.pcp is None or replay is None or replay.num_padded is None:
            return
        # Core derives this extent from global PCP lengths on every peer.
        # Even if every padded row routes to the same destination, each
        # sender contributes at most num_padded distinct receive rows.
        replay.forward_context.additional_kwargs["hcu_fixed_ht_replay_capacity"] = (
            replay.num_padded * self.pcp_size
        )


@cache
def multimodal_pcp_manager_cls(base):
    """Keep the runner's PCP implementation, including W4A8 profile padding."""
    class MultimodalPCPManager(base):
        @staticmethod
        def validate_config(vllm_config, supports_mm_inputs):
            # V4.1 gathers vision embeddings on each rank after partitioning.
            # Keep the selected manager's checks except for the blanket MM guard.
            return base.validate_config(vllm_config, False)

    return MultimodalPCPManager


MultimodalPCPManager = multimodal_pcp_manager_cls(PCPManager)


class WindowBalancedPCPManager(MultimodalPCPManager):
    # Selected only for the V4.1 Flash 128-token sliding window.
    window = 128

    def _balanced(self, lengths, prefilling):
        peers = self.pcp_world_size
        pages = active_prefill_pages()
        if (peers != 8 or pages is None or not pages.complete_prompts
                or not len(lengths) or not prefilling.all()
                or not (lengths >= 2 * peers * self.window).all()
                or not (lengths % peers == 0).all()):
            return False
        if not pages.has_cached_prefix:
            return True
        # Split replay windows only when the token budget limits complete
        # cached steps to two prompts. A smaller batch at the start or end
        # of a shorter workload can continue using ordinary rotation.
        max_tokens = getattr(self, '_max_num_tokens', None)
        return (len(lengths) <= 2 and max_tokens is not None
                and 3 * int(lengths[0]) > max_tokens and (lengths == lengths[0]).all()
                and (lengths % (2 * peers) == 0).all())

    def _rotate_replay(self, lengths, prefilling):
        pages = active_prefill_pages()
        pieces = 2 * self.pcp_world_size
        if self.pcp_world_size == 4:
            # Core uses ceil(query_len / pieces) for each chunk. Rotate only
            # if the final chunk owns the complete replay window.
            chunk_rows = (lengths + pieces - 1) // pieces
            tail_rows = lengths - (pieces - 1) * chunk_rows
            if pages is None or not pages.complete_prompts or not prefilling.all():
                return False
            # Cold prefill can assign up to two tail windows per rank while
            # still fitting in the existing 257-row replay extent.
            limit = self.pcp_world_size if pages.has_cached_prefix else 2 * self.pcp_world_size
            return 1 < len(lengths) <= limit and (tail_rows >= self.window).all()
        if pages is None or not prefilling.all() or not 1 < len(lengths) <= self.pcp_world_size:
            return False
        if not (lengths % pieces == 0).all():
            return False
        # With at most one short query, every peer owns at most one full
        # window from the other, rotated queries and one from the short
        # query. The existing 257-row replay extent can hold both.
        short = lengths < pieces * self.window
        chunked = getattr(pages, 'transport_only', False) or (
            pages.has_cached_prefix and not pages.complete_prompts)
        if short.any() and (not chunked or int(short.sum()) > 1
                            or int(lengths.min()) < self.window):
            return False
        if pages.has_cached_prefix and not pages.complete_prompts or getattr(pages, 'transport_only', False):
            # Chunked prefill can mix complete suffixes with a shorter chunk.
            # Equal-size chunks within each request preserve all PCP extents.
            return True
        # Complete cached-prefill steps can fill the token budget before
        # reaching one request per rank. Spread their disjoint tail windows
        # across the available ranks while keeping Core's chunk boundaries.
        return pages.complete_prompts and pages.has_cached_prefix and (lengths == lengths[0]).all()

    def _iter_rank_chunks(self, rank, num_scheduled_tokens, is_prefilling):
        if self._balanced(num_scheduled_tokens, is_prefilling):
            # Keep Core's two contiguous segments per request. Rotate the longer
            # prefix across requests to balance the amount of causal history read.
            peers = self.pcp_world_size
            tail = self.window // peers
            for request, length in enumerate(num_scheduled_tokens):
                prefix = int(length) - self.window
                width = prefix // peers
                lane = (rank + request) % peers
                yield request, lane * width, width
                yield request, prefix + (peers - 1 - lane) * tail, tail
            return
        if self._rotate_replay(num_scheduled_tokens, is_prefilling):
            # Preserve both Core chunk boundaries and their order for each
            # prompt. Distribute ownership of the final chunks across peers.
            for request in range(len(num_scheduled_tokens)):
                lane = (rank + request) % self.pcp_world_size
                item = slice(request, request + 1)
                for _, offset, count in super()._iter_rank_chunks(
                    lane, num_scheduled_tokens[item], is_prefilling[item]
                ):
                    yield request, offset, count
            return
        yield from super()._iter_rank_chunks(rank, num_scheduled_tokens, is_prefilling)

    def partition_batch(self, input_batch, batch_desc):
        local = super().partition_batch(input_batch, batch_desc)
        if self._balanced(input_batch.num_scheduled_tokens, input_batch.is_prefilling_np):
            # Core creates a fresh local InputBatch for each real forward.
            # Both the complete and trimmed row counts now agree on all ranks.
            local._hcu_equal_replay_window = self.window
            if active_prefill_pages().has_cached_prefix:
                local._hcu_cached_replay_projection_rows = (
                    len(input_batch.num_scheduled_tokens) * self.window
                )
        elif self._rotate_replay(input_batch.num_scheduled_tokens, input_batch.is_prefilling_np):
            local._hcu_rotated_replay = len(input_batch.num_scheduled_tokens) * self.window
        return local


class WindowBalancedModelState(V41PCPModelState):
    def _kept_input_batch(self, input_batch, slot_mappings, replay_start, kept_lens, num_padded):
        if (getattr(input_batch, '_hcu_equal_replay_window', None)
                == self.decoder_replay_layers.window):
            # Prompt logprobs keep the whole request. Its untrimmed row count
            # is also equal on all peers. No extra collective is necessary.
            num_padded = int(kept_lens.sum())
        rotated = getattr(input_batch, '_hcu_rotated_replay', None)
        if rotated is not None and rotated == num_padded:
            # The global total is exactly one window per prompt. Prompt
            # logprobs can keep longer rows and use Core padding instead.
            # PCP4 can place two 128-row windows on a rank for cold prefills. The
            # first width above the 256-row short dispatch was checked against
            # the full replay; input projections keep their native extent.
            num_padded = min(num_padded, 257)
            input_batch._hcu_replay_padding = num_padded
        return super()._kept_input_batch(input_batch, slot_mappings, replay_start,
                                         kept_lens, num_padded)

    def _prepare_replay_batch(self, input_batch, *args, **kwargs):
        super()._prepare_replay_batch(input_batch, *args, **kwargs)
        layers = self.decoder_replay_layers
        replay = layers.replay_batch
        if replay is None:
            return
        # Core already gathered the retained rows into a contiguous prefix.
        # Publish its host count before the replay layers run on padded inputs.
        replay.forward_context.additional_kwargs[REPLAY_LIVE_ROWS] = replay.rows.numel()
        rows = getattr(input_batch, '_hcu_replay_padding', None)
        if getattr(input_batch, '_hcu_equal_replay_window', None) == layers.window:
            rows = replay.rows.numel()
        if rows is None:
            return
        # _kept_input_batch built the compact slots and attention metadata.
        # Publish the same extent to Core's layer input padding and MoE.
        logger.info_once("DSV4.1 balanced PCP replay: %d global rows, %d rows per rank",
                         replay.num_padded, rows)
        cached_rows = getattr(input_batch, '_hcu_cached_replay_projection_rows', None)
        if (getattr(input_batch, '_hcu_rotated_replay', None) is not None
                or (cached_rows is not None and replay.num_padded == cached_rows)):
            # Keep the input GEMM geometry for compact replay. Prompt logprob
            # requests can retain extra rows and keep their normal projection.
            replay.hcu_projection_rows = replay.num_padded
        replay.num_padded = rows
        ctx = replay.forward_context
        ctx.batch_descriptor = replace(ctx.batch_descriptor, num_tokens=rows)
