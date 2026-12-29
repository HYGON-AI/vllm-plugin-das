# SPDX-License-Identifier: Apache-2.0
"""Layer-owned KV placement layered on the official Adapter PCP classes.

The base owns native PCP preparation, scoring and query extents. This extension
only owns cache write filtering, cache broadcasts and placement metadata.
"""
import copy
from contextvars import ContextVar
from functools import cache

from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    override_forward_context,
)


_short_extend_blocked = ContextVar("hcu_layer_split_short_extend_blocked", default=False)
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from hcu_adapter.kernels import pcp_fork
from .dsa_prefill_pages import active_prefill_pages
from .dsa_cache_layer_split import (
    _prefix_owner_rank, broadcast_kv_source_cache,
    layer_split_state, record_layer_split_state, swa_cache_owner_rank,
    owner_swa_write_metadata,
    _is_owner,
)

_base = pcp_fork.build_classes()

class LayerSplitIndexerMixin:
    """Share placement semantics across the distinct FP8 and FP4 producers."""

    def _produce_k(self, latent, positions, rotary_emb):
        if _is_owner(self.k_cache.prefix) is False:
            return
        return super()._produce_k(latent, positions, rotary_emb)

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        state = layer_split_state()
        if state is not None:
            # Every index-source layer reaches this boundary, including the
            # short-context top-k shortcut and ranks with zero local queries.
            broadcast_kv_source_cache(
                self.k_cache.prefix,
                _prefix_owner_rank(self.k_cache.prefix, state[1], state[0]),
                self.k_cache.kv_cache,
            )
        return result


class LayerSplitAttentionMixin:
    """Storage ownership only; math and constructors come from the selected base."""

    _compressed_kv_cache = DeepseekV4Attention._compressed_kv_cache

    def _pcp_kv_allgather_stream(self):
        pages = active_prefill_pages()
        return pages.kv_allgather_stream if pages is not None else None

    def _pcp_short_extends_are_prefill(self, attn_metadata):
        # Only PCP8 mixed short extends were qualified on the producer.
        state = layer_split_state()
        if state is None or state[0] != 8 or _short_extend_blocked.get():
            return False
        pages = active_prefill_pages()
        if pages is None or not pages.can_fill_swa(self.swa_cache_layer.prefix, attn_metadata):
            return False
        replay = pages.replay_layers.replay_batch if pages.replay_layers is not None else None
        if is_forward_context_available():
            current = get_forward_context().attn_metadata
            if current is not None:
                if replay is not None and current is replay.forward_context.attn_metadata:
                    return False
                if attn_metadata is not current:
                    return False
        return replay is None or attn_metadata is not replay.forward_context.attn_metadata

    def _forward_prefill(self, q, positions, compressed_k_cache, swa_k_cache, output,
                         attn_metadata, swa_metadata, mxfp8_out=None):
        from .dsv41.prefill_workspace import layer_split_prefill

        return layer_split_prefill(self, super()._forward_prefill, q, positions,
                                   compressed_k_cache, swa_k_cache, output, attn_metadata,
                                   swa_metadata, mxfp8_out)

    def _run_parallel_input_projections(self, hidden_states):
        pages = active_prefill_pages()
        replay = (pages.replay_layers.replay_batch
                  if pages is not None and pages.replay_layers is not None else None)
        projection_rows = getattr(replay, 'hcu_projection_rows', None)
        rows = hidden_states.shape[0]
        if (projection_rows is None or rows >= projection_rows
                or get_forward_context().attn_metadata is not replay.forward_context.attn_metadata):
            inp = hidden_states
            slice_rows = False
        else:
            # Preserve the native projection's reduction order while exchanging
            # only the replay batch's shorter KV and hidden-state buffers.
            inp = hidden_states.new_zeros((projection_rows, hidden_states.shape[1]))
            inp[:rows].copy_(hidden_states)
            slice_rows = True

        projected = None
        if (getattr(self, 'compressor', None) is not None
                and getattr(self, 'aux_stream_list', None) is None):
            linear = getattr(self.compressor, 'fused_wkv_wgate', None)
            weight = getattr(linear, 'weight', None)
            from .adapter_api import adapter_module, optional_adapter_module
            from .environment import fp8_fusions_enabled

            # Dispatch on the actual (possibly replay-padded) input. SPLIT_K
            # describes only the small-batch API, never the prefill backend.
            mod = None
            if (weight is not None and fp8_fusions_enabled()
                    and not adapter_module('kill_switch').op_disabled('vllm_compressor_gemm')):
                mod = optional_adapter_module('hcu_adapter.kernels.compressor_gemm_triton')
            supported = project = None
            if inp.shape[0] <= 256:
                if getattr(mod, 'SPLIT_K', None) == 8:
                    supported = getattr(mod, 'supported', None)
                    project = getattr(mod, 'bf16_to_fp32_mm', None)
            elif mod is not None and pages is not None:
                from .environment import compressor_prefill_enabled

                if compressor_prefill_enabled():
                    supported = getattr(mod, 'prefill_supported', None)
                    project = getattr(mod, 'prefill_bf16_to_fp32_mm', None)
            kv_score = None
            humming = getattr(self, '_hcu_humming_compressor', None)
            if (humming is not None and weight is not None and pages is not None
                    and fp8_fusions_enabled() and not slice_rows
                    and not adapter_module('kill_switch').op_disabled('vllm_compressor_gemm')
                    and (replay is None or get_forward_context().attn_metadata
                         is not replay.forward_context.attn_metadata)):
                from .environment import compressor_prefill_enabled

                if not compressor_prefill_enabled():
                    kv_score = humming.project(inp, weight, pages)
            if (kv_score is None and callable(supported) and callable(project)
                    and supported(inp, weight) is True):
                kv_score = project(inp, weight)
            if kv_score is not None and kv_score is not NotImplemented:
                qr_kv = self._fused_wqa_wkv_gemm(inp)
                indexer = getattr(self, 'indexer', None)
                indexer_weights = indexer.weights_proj(inp)[0] if indexer is not None else None
                projected = (qr_kv, kv_score, indexer_weights)

        if projected is None:
            projected = super()._run_parallel_input_projections(inp)

        if not slice_rows:
            return projected
        qr_kv, kv_score, indexer_weights = projected
        return (
            qr_kv[:rows] if qr_kv is not None else None,
            kv_score[:rows] if kv_score is not None else None,
            indexer_weights[:rows] if indexer_weights is not None else None,
        )

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        prefix = self.swa_cache_layer.prefix
        pages = active_prefill_pages()
        if pages is not None and pages.can_fill_swa(prefix, attn_metadata):
            # Native PCP gathers every input KV on each rank. Insert those
            # same rows into the owner's cache and the peers' SWA scratch
            # before attention consumes them, avoiding a second collective.
            query = super()._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)
            pages.local_swa_write = (prefix, attn_metadata)
            return query
        metadata = owner_swa_write_metadata(attn_metadata, prefix)
        token = _short_extend_blocked.set(True)
        try:
            return super()._fused_qnorm_rope_kv_insert(q, kv, positions, metadata)
        finally:
            _short_extend_blocked.reset(token)

    def forward_kv(self, positions, hidden_states):
        # Decoder replay first writes all rows at the cut layer, then reruns
        # the bounded sub-batch. Guard BOTH insertion routes with the same
        # ownership, retaining native gather/compressor/indexer ordering.
        context = get_forward_context()
        prefix = self.swa_cache_layer.prefix
        pages = active_prefill_pages()
        if (pages is not None and pages.complete_prompts
                and pages.replay_layers is not None and prefix == pages.replay_layers.first_swa_prefix
                and pages.replay_layers.replay_batch is not None and self.use_pcp
                and pages.can_fill_swa(prefix, context.attn_metadata)):
            # Core gathers every scheduled KV row before inserting it. At the
            # cut the full pass also covers the replay rows' in-suffix halo,
            # including prompts with no cached prefix.
            result = super().forward_kv(positions, hidden_states)
            pages.mirrored_cut = (prefix, pages.replay_layers.replay_batch)
            return result
        metadata = owner_swa_write_metadata(context.attn_metadata, prefix)
        if metadata is context.attn_metadata:
            return super().forward_kv(positions, hidden_states)
        local = copy.copy(context)
        local.attn_metadata = metadata
        with override_forward_context(local):
            return super().forward_kv(positions, hidden_states)

    def _broadcast_swa_cache(self):
        state = layer_split_state()
        if state is not None:
            prefix = self.swa_cache_layer.prefix
            pages = active_prefill_pages()
            owner = swa_cache_owner_rank(prefix, state[0])
            if pages is not None:
                metadata = get_forward_context().attn_metadata
                if pages.mirrored_first_replay(prefix, metadata):
                    pages.take_local_swa(prefix, metadata)
                    pages.mirrored_cut = None
                    history = pages.swa_history_by_prefix.get(prefix)
                    if history is not None:
                        broadcast_kv_source_cache(prefix, owner, self.swa_cache_layer.kv_cache,
                                                  page_ids=history)
                    return
                if pages.take_local_swa(prefix, metadata):
                    history = pages.local_write_history(prefix, metadata)
                    if history is not None:
                        broadcast_kv_source_cache(prefix, owner, self.swa_cache_layer.kv_cache,
                                                  page_ids=history)
                    return
            broadcast_kv_source_cache(prefix, owner, self.swa_cache_layer.kv_cache)

    def _broadcast_compressed_cache(self):
        state = layer_split_state()
        if state is not None and self.compressed_cache_prefix is not None:
            broadcast_kv_source_cache(
                self.compressed_cache_prefix,
                _prefix_owner_rank(self.compressed_cache_prefix, state[1], state[0]),
                self._compressed_kv_cache(),
            )

    # The adapter may hand off the FlashMLA result to this layer's owned
    # output when the native prefill reader fills it in one call. The
    # prepared-KV, sparse-dequant and selector-reuse routes share that ABI.
    _hcu_flashmla_prefill_storage_swap = True

    def forward_mqa(self, q, kv, positions, output):
        if get_forward_context().attn_metadata is not None:
            # Empty query ranks must enter the same cache collectives.
            self._broadcast_compressed_cache()
            self._broadcast_swa_cache()
        return super().forward_mqa(q, kv, positions, output)

    def get_kv_cache_spec(self, vllm_config):
        # Every Rank reports the complete native group structure. Only the
        # builder/worker placement differs by owner, including idle owners.
        record_layer_split_state(vllm_config)
        return super().get_kv_cache_spec(vllm_config)


class HcuV41PcpIndexer(LayerSplitIndexerMixin, _base["indexer"]):
    pass


class HcuV41PcpAttention(LayerSplitAttentionMixin, _base["attention"]):
    def _indexer_cls(self, k_cache):
        if k_cache is not None and k_cache.rocm_mxfp4:
            raise ValueError('PCP adapter requires the FP8 SHUFFLE index K layout')
        return HcuV41PcpIndexer


@cache
def dspark_attention_class():
    from .pcp_dspark import HcuV41PcpDSparkAttention

    class HcuV41LayerSplitDSparkAttention(HcuV41PcpAttention, HcuV41PcpDSparkAttention):
        """Use the Adapter's speculative compressor inside layer-owned attention."""

    return HcuV41LayerSplitDSparkAttention
