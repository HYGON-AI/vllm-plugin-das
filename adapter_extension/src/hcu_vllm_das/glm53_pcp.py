# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 recurrent and K-pool state on the native MRV2 PCP token plan."""

from bisect import bisect_left
from contextvars import ContextVar
from dataclasses import replace
from functools import lru_cache
import os
from types import FunctionType, MethodType

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.models.glm5next.common.attention import (
    Glm5NextIndexerCache, Glm5NextTailCache, Indexer,
)
from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

logger = init_logger("vllm." + __name__)
_active_batch = ContextVar("glm53_pcp_batch", default=None)


def matches(config):
    text = getattr(config.model_config, "hf_text_config", None)
    return (getattr(text, "model_type", None) == "glm5_next_text"
            and config.parallel_config.prefill_context_parallel_size > 1)


def _validate(config):
    parallel = config.parallel_config
    placement = (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                 parallel.data_parallel_size, parallel.prefill_context_parallel_size,
                 parallel.decode_context_parallel_size)
    spec = config.speculative_config
    if (placement != (1, 1, 1, 8, 1)
            or not parallel.enable_expert_parallel or parallel.enable_eplb
            or parallel.expert_placement_strategy != "linear"
            or not config.use_v2_model_runner or not config.model_config.enforce_eager
            or config.lora_config is not None
            or spec is None or spec.method != "mtp"):
        raise ValueError("GLM-5.3 PCP expects eager MRV2, TP1/PCP8/EP8 and embedded MTP")


@lru_cache(None)
def _replicated_backend(base):
    class Glm53ReplicatedPCPBackend(base):
        @classmethod
        def supports_pcp(cls):
            return True

    return Glm53ReplicatedPCPBackend


@lru_cache(None)
def _replicated_index_backend(base):
    parent_builder = base.get_builder_cls()

    class Glm53GlobalKPoolBuilder(parent_builder):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # These slot mappings already contain globally ordered rows.
            self.pcp_world_size = 1
            self.pcp_rank = 0
            self.use_pcp = False

    class Glm53GlobalKPoolBackend(base):
        @staticmethod
        def get_builder_cls():
            return Glm53GlobalKPoolBuilder

    return Glm53GlobalKPoolBackend


def _global_tables(manager):
    batch = manager.global_batch
    return manager._block_tables.gather_block_tables(
        batch.idx_mapping, batch.num_reqs_after_padding,
    )


def _replicated_group(group):
    return (isinstance(group.kv_cache_spec, MambaSpec)
            or group.backend.get_name() in ("DEEPSEEK_V32_INDEXER", "KPOOL_TAIL"))


def _install_state(state, manager):
    if not isinstance(state, MambaHybridModelState):
        raise TypeError("GLM-5.3 PCP requires MambaHybridModelState")
    prepare = state.prepare_attn
    preprocess = state.preprocess_state

    def preprocess_global(batch, tables, cache_config, num_computed_tokens):
        if _active_batch.get() is manager and batch is manager._local_batch:
            batch, tables = manager.global_batch, _global_tables(manager)
        return preprocess(batch, tables, cache_config, num_computed_tokens)

    def prepare_global(batch, mode, tables, slots, groups, cache_config, **kwargs):
        local = [[group for group in row if not _replicated_group(group)] for row in groups]
        replicated = [[group for group in row if _replicated_group(group)] for row in groups]
        metadata = prepare(batch, mode, tables, slots, local, cache_config, **kwargs)
        if not any(replicated):
            return metadata
        if _active_batch.get() is manager and batch is manager._local_batch:
            full = manager.global_batch
            full_slots = manager._global_batch_slot_mappings[:, :full.num_tokens]
            full_tables = _global_tables(manager)
        else:
            full, full_tables = batch, tables
            full_slots = slots[:, :batch.num_tokens_after_padding]
        global_metadata = prepare(
            full, mode, full_tables, full_slots, replicated, cache_config, **kwargs,
        )
        if metadata.keys() & global_metadata.keys():
            raise RuntimeError("GLM-5.3 PCP attention groups have overlapping layer names")
        metadata.update(global_metadata)
        return metadata

    state.preprocess_state = preprocess_global
    state.prepare_attn = prepare_global


def _gather_kda(layer, hidden_states, positions):
    forward = layer._glm53_pcp_forward
    manager = _active_batch.get()
    head_state = getattr(layer, "_glm53_pcp_head_state", None)
    if head_state is not None:
        return head_state.forward(hidden_states, manager)
    if manager is None:
        return forward(hidden_states, positions)
    if (layer._glm53_pcp_local_projection and manager.global_batch.num_tokens >= 512
            and manager.global_batch.is_prefilling_np.any()):
        return _project_local_kda(layer, hidden_states, manager)
    full_hidden = manager.restore_hidden_states(hidden_states)
    full = forward(full_hidden, manager.global_batch.positions[:full_hidden.shape[0]])
    return full.index_select(0, manager._local_gather_idx)


def _project_local_kda(layer, hidden_states, manager):
    # The linear projections are token-wise. Only the recurrent inputs need
    # global causal order, so keep input and output GEMMs on this rank's rows.
    projected, _ = layer.in_proj_qkvbfg_a(hidden_states)
    head_dim = layer.head_dim
    heads = layer.local_num_heads
    local_gate = projected[:, -head_dim:]
    recurrent_inputs = manager.restore_hidden_states(projected[:, :-head_dim].contiguous())
    qkv, beta_raw, f_a = recurrent_inputs.split(
        (3 * layer.local_projection_size, heads, head_dim), dim=-1,
    )
    g1 = layer.f_b_proj(f_a)[0].reshape(1, -1, heads, head_dim)
    g2 = layer.g_b_proj(local_gate)[0].reshape(-1, heads, head_dim)
    full_core = torch.empty(
        (1, recurrent_inputs.shape[0], heads, head_dim),
        dtype=hidden_states.dtype, device=hidden_states.device,
    )
    layer._forward(
        qkv_proj_states=qkv, g1=g1, beta=beta_raw.unsqueeze(0), core_attn_out=full_core,
    )
    local_core = full_core.index_select(1, manager._local_gather_idx)
    normalized = layer.o_norm(local_core, g2).reshape(hidden_states.shape[0], -1)
    return layer.o_proj(normalized)[0]


def _owned_query_runs(manager):
    cached = manager._glm53_kpool_query_runs
    if cached is not None:
        return cached
    local = manager._local_batch
    indices = manager._local_gather_idx
    padding = local.is_padding[:indices.shape[0]]
    rows = sorted({
        row for row, is_padding in zip(indices.tolist(), padding.tolist(), strict=True)
        if not is_padding
    })
    runs = []
    for row in rows:
        if runs and row == runs[-1][1]:
            runs[-1] = (runs[-1][0], row + 1)
        else:
            runs.append((row, row + 1))
    manager._glm53_kpool_query_runs = runs
    return runs


def _slice_kpool_prefill(prefill, runs):
    selected = []
    have_keys = False
    ends = [hi for _, hi in runs]
    for chunk in prefill.chunks:
        if not chunk.skip_kv_gather:
            have_keys = False
        first = bisect_left(ends, chunk.token_start + 1)
        for start, end in runs[first:]:
            if start >= chunk.token_end:
                break
            lo = max(start, chunk.token_start)
            hi = min(end, chunk.token_end)
            if hi <= lo:
                continue
            begin = lo - chunk.token_start
            stop = hi - chunk.token_start
            selected.append(replace(
                chunk, token_start=lo, token_end=hi,
                cu_seqlen_ks=chunk.cu_seqlen_ks[begin:stop],
                cu_seqlen_ke=chunk.cu_seqlen_ke[begin:stop],
                skip_kv_gather=have_keys,
            ))
            have_keys = True
    return replace(prefill, chunks=selected)


def _forward_owned_indexer(layer, manager, forward, hidden, qr, positions, rotary_emb):
    if not layer._glm53_pcp_local_queries:
        return forward(hidden, qr, positions, rotary_emb)
    context = get_forward_context()
    by_layer = context.attn_metadata
    name = layer.k_cache.prefix
    metadata = by_layer[name]
    prefill = metadata.prefill
    if prefill is None or prefill.max_prefill_seq_len <= layer.indexer_op.topk_tokens:
        return forward(hidden, qr, positions, rotary_emb)
    if prefill.row_shard_sizes is not None:
        raise RuntimeError("GLM-5.3 local PCP indexer requires unsharded global K metadata")
    # All ranks still write every pooled K and tail token. Only the query
    # chunks passed to logits/TopK are narrowed to the rows this rank consumes.
    by_layer[name] = replace(
        metadata, prefill=_slice_kpool_prefill(prefill, _owned_query_runs(manager)),
    )
    try:
        return forward(hidden, qr, positions, rotary_emb)
    finally:
        by_layer[name] = metadata


def _gather_indexer(layer, hidden_states, qr, positions, rotary_emb):
    forward = layer._glm53_pcp_forward
    manager = _active_batch.get()
    if manager is None:
        return forward(hidden_states, qr, positions, rotary_emb)
    full_hidden = manager.restore_hidden_states(hidden_states)
    full_qr = manager.restore_hidden_states(qr)
    result = _forward_owned_indexer(
        layer, manager, forward, full_hidden, full_qr,
        manager.global_batch.positions[:full_hidden.shape[0]], rotary_emb,
    )
    local = result.index_select(0, manager._local_gather_idx)
    layer.topk_indices_buffer[:local.shape[0]].copy_(local)
    return layer.topk_indices_buffer


def _gather_rope_free(kv_c_normed, k_pe, slot_mapping, num_decode_tokens,
                      use_pcp, pcp_shard_decode_requests=False):
    if not use_pcp or num_decode_tokens is None:
        return kv_c_normed, k_pe, slot_mapping
    if slot_mapping is None or k_pe.shape[-1] != 0:
        raise ValueError("GLM-5.3 PCP latent gather requires slots and zero-width RoPE")
    cache_k, cache_slots = maybe_gather_indexer_k(
        kv_c_normed, slot_mapping, num_decode_tokens, True, pcp_shard_decode_requests,
    )
    return cache_k, k_pe.new_empty((cache_k.shape[0], *k_pe.shape[1:])), cache_slots


@lru_cache(None)
def _rope_free_update(update):
    symbol = "maybe_gather_mla_latent_cache_inputs"
    if symbol not in update.__code__.co_names or symbol not in update.__globals__:
        raise RuntimeError("vLLM MLA cache update changed its PCP gather binding")
    # Keep the upstream cache write and replace the gather only for this layer.
    namespace = dict(update.__globals__, **{symbol: _gather_rope_free})
    bound = FunctionType(update.__code__, namespace, update.__name__,
                         update.__defaults__, update.__closure__)
    bound.__kwdefaults__ = update.__kwdefaults__
    return bound


def _bind_model(model):
    kda = indexers = 0
    local_kda_projection = os.environ.get("GLM53_PCP_KDA_LOCAL_PROJECTION") == "1"
    for layer in model.modules():
        if isinstance(layer, MLAAttention) and layer.qk_rope_head_dim == 0:
            update = _rope_free_update(layer.update_kv_cache.__func__)
            layer.update_kv_cache = MethodType(update, layer)
        if isinstance(layer, Glm5NextIndexerCache):
            backend = _replicated_index_backend(layer.get_attn_backend())
            layer.get_attn_backend = MethodType(lambda self, value=backend: value, layer)
        elif isinstance(layer, (Glm5NextLinearAttention, Glm5NextTailCache)):
            backend = _replicated_backend(layer.get_attn_backend())
            layer.get_attn_backend = MethodType(lambda self, value=backend: value, layer)
        if isinstance(layer, Glm5NextLinearAttention):
            layer._glm53_pcp_local_projection = local_kda_projection
            layer._glm53_pcp_forward = layer.forward
            layer.forward = MethodType(_gather_kda, layer)
            kda += 1
        elif isinstance(layer, Indexer):
            layer._glm53_pcp_local_queries = os.environ.get("GLM53_PCP_KPOOL_LOCAL_QUERIES") == "1"
            layer._glm53_pcp_forward = layer.forward
            layer.forward = MethodType(_gather_indexer, layer)
            indexers += 1
    return kda, indexers


class Glm53PCPRunner(GPUModelRunner):
    def __init__(self, config, device):
        _validate(config)
        super().__init__(config, device)

    def get_kv_cache_spec(self):
        if os.environ.get("GLM53_PCP_KDA_HEAD_SHARDS") == "1":
            from .glm53_pcp_kda_heads import install_head_cache

            layers = [layer for layer in self.model.modules()
                      if isinstance(layer, Glm5NextLinearAttention)]
            for layer in layers:
                install_head_cache(layer)
            if not layers:
                raise RuntimeError("GLM53 head-sharded PCP did not find KDA layers")
            state = layers[0]._glm53_pcp_head_state
            logger.info("GLM-5.3 PCP head-sharded cache on rank %d: %d KDA layers, %d heads each",
                        state.group.rank_in_group, len(layers), state.local_num_heads)
        return super().get_kv_cache_spec()

    def initialize_kv_cache(self, *args, **kwargs):
        manager = self.pcp_manager
        if manager is None:
            raise RuntimeError("GLM-5.3 PCP did not initialize the native PCP manager")
        _install_state(self.model_state, manager)
        target = _bind_model(self.model)
        draft = _bind_model(self.speculator.model)
        if not all(target):
            raise RuntimeError(f"GLM-5.3 PCP expects recurrent and indexer layers: {target}")
        run_model = self.speculator._run_model

        def run_draft(*args, **kwargs):
            token = _active_batch.set(manager if manager.draft_prefill_batch is not None else None)
            try:
                return run_model(*args, **kwargs)
            finally:
                _active_batch.reset(token)

        self.speculator._run_model = run_draft
        logger.info("GLM-5.3 PCP installed replicated (KDA, indexer) groups %s, draft %s",
                    target, draft)
        return super().initialize_kv_cache(*args, **kwargs)

    def prepare_inputs(self, *args, **kwargs):
        batch = super().prepare_inputs(*args, **kwargs)
        self.pcp_manager._glm53_kpool_query_runs = None
        _active_batch.set(self.pcp_manager)
        return batch

    def execute_model(self, *args, **kwargs):
        token = _active_batch.set(None)
        try:
            return super().execute_model(*args, **kwargs)
        finally:
            _active_batch.reset(token)
