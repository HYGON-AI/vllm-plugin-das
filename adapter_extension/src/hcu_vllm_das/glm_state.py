# SPDX-License-Identifier: Apache-2.0
"""GLM5Next eager PCP8: restore ordered state before KDA and pool updates."""
from functools import lru_cache
from vllm.models.glm5next.common.attention import Indexer, Glm5NextIndexerCache
from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

@lru_cache(None)
def backend(base):
    class Replicated(base):
        @classmethod
        def supports_pcp(cls):
            return True
    return Replicated

@lru_cache(None)
def index_backend(base):
    class Builder(base.get_builder_cls()):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.pcp_world_size=1
            self.use_pcp=False
            self.pcp_rank=0
    class GlobalIndexer(base):
        @staticmethod
        def get_builder_cls():
            return Builder
    return GlobalIndexer

from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.v1.attention.ops.pcp import (_gather_prefill_cache_inputs,
    maybe_gather_mla_latent_cache_inputs)
from hcu_adapter.infra.native_namespace import bind_native
from vllm.logger import init_logger

logger = init_logger(__name__)


def gather_latent(kv, pe, slots, decode, use_pcp, pcp_shard_decode_requests=False):
    if not use_pcp or decode is None or pe.shape[-1] != 0:
        return maybe_gather_mla_latent_cache_inputs(kv, pe, slots, decode, use_pcp,
                                                   pcp_shard_decode_requests)
    assert slots is not None and len(kv)==len(pe)
    (full,), mapping = _gather_prefill_cache_inputs(
        (kv,), slots, decode, pcp_shard_decode_requests)
    return full, pe.new_empty((full.shape[0], *pe.shape[1:])), mapping

_MISSING = object()


def _restore(changes):
    for attrs, name, previous, _ in reversed(changes):
        if previous is _MISSING:
            attrs.pop(name, None)
        else:
            attrs[name] = previous


def install(runner):
    owners = (runner.get_model(), runner.get_draft_model(), runner.model_state, runner.pcp_manager)
    current = getattr(runner, "_glm_pcp_binding", None)
    if current is not None:
        previous, hooks = current
        if any(attrs.get(name) is not value for attrs, name, _, value in hooks):
            raise RuntimeError("GLM PCP hook owner changed")
        if all(old is new for old, new in zip(previous, owners)):
            return
        # Reused layers or state must be wrapped from their original methods.
        _restore(hooks)
    try:
        _install(runner, owners)
    except BaseException:
        if current is not None:
            for attrs, name, _, value in hooks:
                attrs[name] = value
        raise


def _install(runner, owners):
    model, draft, state, manager = owners
    if not isinstance(state,MambaHybridModelState) or manager.pcp_world_size!=8:
        raise RuntimeError(f"GLM PCP requires MambaHybridModelState, got {type(state)}")
    # Validate the draft before replacing any model-state hooks.
    target = list(model.modules())
    seen = {id(m) for m in target}
    extra = []
    if draft is not None:
        extra = [m for m in draft.modules() if id(m) not in seen]
        if not any(isinstance(m, Indexer) for m in extra):
            raise RuntimeError("No draft indexer")
    elif getattr(getattr(runner, "vllm_config", None), "speculative_config", None) is not None:
        raise RuntimeError("Expected GLM MTP")
    original=state.prepare_attn
    pre=state.preprocess_state
    batch=None
    def preprocess(input_batch,block_tables,kv_cache_config,num_computed_tokens):
        global_input=manager.global_batch
        tables=manager._block_tables.gather_block_tables(global_input.idx_mapping,
                    global_input.num_reqs_after_padding,num_computed_tokens=num_computed_tokens)
        return pre(global_input,tables,kv_cache_config,num_computed_tokens)
    def prepare(input_batch,cudagraph_mode,block_tables,slot_mappings,attn_groups,kv_cache_config,**kw):
        nonlocal batch
        batch=None
        if input_batch is not manager._local_batch:
            return original(input_batch,cudagraph_mode,block_tables,slot_mappings,attn_groups,kv_cache_config,**kw)
        batch=manager.global_batch
        def replicated(g):
            return g.backend.get_name() in ('GDN_ATTN','DEEPSEEK_V32_INDEXER','KPOOL_TAIL')
        local=[[g for g in gs if not replicated(g)] for gs in attn_groups]
        glob=[[g for g in gs if replicated(g)] for gs in attn_groups]
        result=original(input_batch,cudagraph_mode,block_tables,slot_mappings,local,kv_cache_config,**kw)
        tables=manager._block_tables.gather_block_tables(batch.idx_mapping,batch.num_reqs_after_padding,
                    num_computed_tokens=runner.req_states.num_computed_tokens.gpu)
        slots=manager._global_batch_slot_mappings[:,:batch.num_tokens]
        extra=original(batch,cudagraph_mode,tables,slots,glob,kv_cache_config,**kw)
        if result.keys() & extra.keys():raise RuntimeError("Overlapping GLM PCP metadata")
        return {**result,**extra}

    def wrap_kda(fn):
        def forward(hidden_states,positions):
            if batch is None:return fn(hidden_states,positions)
            full=manager.restore_hidden_states(hidden_states)
            output=fn(full,batch.positions[:len(full)])
            return output.index_select(0,manager._local_gather_idx)
        return forward
    def wrap_idx(layer,fn,is_draft):
        def forward(hidden_states,qr,positions,rotary_emb):
            if batch is None or (is_draft and manager.draft_prefill_batch is None):
                return fn(hidden_states,qr,positions,rotary_emb)
            full=manager.restore_hidden_states(hidden_states)
            full_qr=manager.restore_hidden_states(qr)
            out=fn(full,full_qr,batch.positions[:len(full)],rotary_emb)
            rows=out.index_select(0,manager._local_gather_idx)
            layer.topk_indices_buffer[:len(rows)].copy_(rows)
            return layer.topk_indices_buffer
        return forward
    # Build every replacement before publishing any of them. A validation
    # failure must leave the original methods available for a later retry.
    changes = [(state, "prepare_attn", prepare), (state, "preprocess_state", preprocess)]
    counts = [0, 0]
    for layer in target + extra:
        if isinstance(layer, MLAAttention) and layer.use_pcp:
            if getattr(layer.update_kv_cache, "__func__", None) is not MLAAttention.update_kv_cache:
                raise RuntimeError("Unexpected PCP MLA update owner")
            update = bind_native(
                MLAAttention.update_kv_cache,
                {"maybe_gather_mla_latent_cache_inputs": gather_latent},
            ).__get__(layer)
            changes.append((layer, "update_kv_cache", update))
        if isinstance(layer, Glm5NextLinearAttention):
            cls = backend(layer.get_attn_backend())
            changes.append((layer, "get_attn_backend", lambda cls=cls: cls))
            changes.append((layer, "forward", wrap_kda(layer.forward)))
            counts[0] += 1
        elif isinstance(layer, Glm5NextIndexerCache):
            cls = index_backend(layer.get_attn_backend())
            changes.append((layer, "get_attn_backend", lambda cls=cls: cls))
        elif isinstance(layer, Indexer):
            changes.append((layer, "forward", wrap_idx(layer, layer.forward, id(layer) not in seen)))
            counts[1] += 1
    if not all(counts):
        raise RuntimeError(f"Incomplete GLM PCP layer coverage {counts}")

    changes.append((runner, "_glm_pcp_owner", model))
    # Snapshot instance overrides, not bound class methods. Record before
    # setattr in case a custom setter writes the value and then raises.
    undo = []
    try:
        for obj, name, value in changes:
            attrs = vars(obj)
            undo.append((attrs, name, attrs.get(name, _MISSING), value))
            setattr(obj, name, value)
        logger.debug("GLM PCP ordered layers: KDA=%d indexer=%d", *counts)
        vars(runner)["_glm_pcp_binding"] = (owners, undo)
    except BaseException:
        _restore(undo)
        raise
