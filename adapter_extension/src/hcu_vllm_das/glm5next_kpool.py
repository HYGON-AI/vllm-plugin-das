# SPDX-License-Identifier: Apache-2.0
"""Use Core's pooled GLM indexer on gfx936 without advertising CDNA support."""
from copy import copy
from dataclasses import replace
from functools import partial
from inspect import unwrap

import torch
from vllm.models.glm5next.amd import sparse_indexer as native
from vllm.platforms import current_platform

from .environment import optional_custom_ops_allowed
from .moe.int8_experts import _device_architecture


def _eligible(cfg):
    if (cfg is None or current_platform.device_name != "hcu"
            or not optional_custom_ops_allowed() or cfg.speculative_config is not None):
        return False
    model = cfg.model_config
    text = model.hf_text_config
    p = cfg.parallel_config
    return (
        getattr(text, "model_type", None) == "glm5_next_text"
        and text.index_kpool == 4 and text.index_kpool_compress
        and text.index_head_dim == 128 and text.index_n_heads == 32
        and text.index_topk == 2048 and model.dtype == torch.bfloat16
        # Core sizes the pooled index from max_pool_len, including long
        # contexts. The unpooled HIP entry requires global AITER even here.
        and p.tensor_parallel_size == 8
        and p.data_parallel_size == p.pipeline_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and _device_architecture() == "gfx936"
        and not native.rocm_aiter_ops.is_enabled()
    )


def _tiles(chunk, heads, budget):
    # Core budgets the reduced [Q, K] logits. The Torch fallback also holds
    # [H, Q, K] score, relu and weighted scores. Leave a fourth plane for
    # masks, reductions and casts. Keep K global and reuse the first gather.
    per_row = 4 * heads * chunk.total_seq_lens * 4
    if not per_row:
        yield chunk
        return
    rows = budget // per_row
    if rows < 1:
        raise ValueError("GLM5Next Kpool logits budget cannot fit one query row")
    if chunk.token_end - chunk.token_start <= rows:
        yield chunk
        return
    for start in range(chunk.token_start, chunk.token_end, rows):
        end = min(start + rows, chunk.token_end)
        part = slice(start - chunk.token_start, end - chunk.token_start)
        yield replace(chunk, token_start=start, token_end=end,
                      cu_seqlen_ks=chunk.cu_seqlen_ks[part],
                      cu_seqlen_ke=chunk.cu_seqlen_ke[part],
                      skip_kv_gather=chunk.skip_kv_gather or start != chunk.token_start)


def _insert(k, gate_score, ape, kv_cache, slot_mapping, kpool, head_dim, round_scale,
            *, tail, tail_slots):
    # A completion can be the first token of ANY request in a mixed batch.
    # Match both owner and ring offset; missing lanes come from that request's
    # previous prefill, before Core seeds the tail for the next step.
    if tail.shape[2] != kpool or tail_slots.shape != slot_mapping.shape:
        raise ValueError("GLM5Next Kpool requires a one-pool tail per request")
    lane = torch.arange(kpool, device=k.device)
    row = torch.arange(k.shape[0], device=k.device)[:, None] + lane - (kpool - 1)
    index = row.clamp_min(0)
    block = tail_slots.clamp_min(0).long() // kpool
    local = (row >= 0) & (tail_slots[index] == block[:, None] * kpool + lane)
    keys = torch.where(local[..., None], k[index], tail[block, 0])
    gates = torch.where(local[..., None], gate_score[index], tail[block, 1])
    native.kpool_ops.kpool_compress_and_write_cache(
        kv_cache, keys, gates, ape, slot_mapping.long(), pool_size=kpool,
        head_dim=head_dim, write_mask=(slot_mapping >= 0) & (tail_slots >= 0),
        round_scale=round_scale, write_cache=True, return_compressed=False,
    )


@native.eager_break_during_capture
def _pooled(hidden_states, k_cache_prefix, kv_cache, q_quant, *args,
            tail_kv_cache, tail_prefix, topk_backend):
    # Keep Core's graph break around the entire operation, including metadata
    # reads on replay. Do not mutate shared forward metadata or Core globals.
    from hcu_adapter.infra.native_namespace import bind_native

    run = unwrap(native.sparse_attn_indexer_kpool)
    context = native.get_forward_context()
    metadata = context.attn_metadata
    prefix = native._resolve_layer_name(k_cache_prefix)
    if isinstance(metadata, dict) and metadata[prefix].num_prefills:
        meta = metadata[prefix]
        tail_meta = metadata[native._resolve_layer_name(tail_prefix)]
        prefill = meta.prefill
        budget = native.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024**2
        chunks = [tile for chunk in prefill.chunks
                  for tile in _tiles(chunk, q_quant.shape[1], budget)]
        private = copy(context)
        private.attn_metadata = metadata.copy()
        private.attn_metadata[prefix] = replace(meta, prefill=replace(prefill, chunks=chunks))
        slots = tail_meta.slot_mapping[meta.num_decode_tokens:meta.slot_mapping.shape[0]]
        run = bind_native(run, {
            "get_forward_context": lambda: private,
            "_kpool_compress_insert": partial(_insert, tail=tail_kv_cache, tail_slots=slots),
        })
    return run(hidden_states, k_cache_prefix, kv_cache, q_quant, *args,
               tail_kv_cache, tail_prefix, topk_backend)


class HcuGlm5NextKpool(native.SparseAttnIndexerKpool):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._hcu_kpool = (
            self.tail_cache is not None and not self.use_fp4_cache
            and not self.skip_k_cache_insert and self.topk_backend == "auto"
            and self.quant_block_size == self.head_dim == 128
            and self.topk_tokens == 2048 and self.scale_fmt == "ue8m0"
            and _eligible(native.get_current_vllm_config_or_none())
        )
        if self._hcu_kpool:
            native.logger.info_once("HCU gfx936 GLM5Next using Core FP8 Kpool indexer")

    def forward_hip(self, hidden_states, q_quant, k, weights, *, gate_score=None,
                    compress_ape=None, index_kpool=1, positions=None):
        if not self._hcu_kpool or index_kpool != 4 or not isinstance(q_quant, torch.Tensor):
            return super().forward_hip(
                hidden_states, q_quant, k, weights, gate_score=gate_score,
                compress_ape=compress_ape, index_kpool=index_kpool, positions=positions,
            )
        # Only the unpooled branch calls the AITER-specific indexer op.
        # Core owns compression, tail updates, logits, top-k and graph breaks.
        return _pooled(
            hidden_states, self.k_cache.prefix, self.k_cache.kv_cache,
            q_quant, None, k, weights, self.quant_block_size, self.scale_fmt,
            self.topk_tokens, self.head_dim, self.max_pool_len, self.max_total_seq_len,
            self.topk_indices_buffer, self.skip_k_cache_insert, self.use_fp4_cache,
            gate_score, compress_ape, index_kpool, positions,
            tail_kv_cache=self.tail_cache.kv_cache, tail_prefix=self.tail_cache.prefix,
            topk_backend=self.topk_backend,
        )
