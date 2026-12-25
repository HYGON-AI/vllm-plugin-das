# SPDX-License-Identifier: Apache-2.0
"""Rank-local V4 queries with globally ordered, replicated compressed KV."""
from copy import copy
from functools import cache
from inspect import signature
from types import MethodType

import torch
from hcu_adapter.bridges import vllm_flashmla
from hcu_adapter.kernels.mla_sparse_prefill_dtk import try_prefill
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.models.deepseek_v4.amd import rocm
from vllm.models.deepseek_v4.attention import DeepseekV4Indexer
from vllm.models.deepseek_v4.compressor import CompressorBackend, CompressorMetadata
from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping
from vllm.v1.attention.backends.mla.indexer import DeepseekV4IndexerBackend
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWABackend, DeepseekSparseSWAMetadata,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata

from ..environment import _flag, optional_custom_ops_allowed
from ..hy4_constructor import bind_constructor


class _LocalSlots:
    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        cm = common_attn_metadata
        group = get_pcp_group()
        slots = cm.slot_mapping.view(group.world_size, -1)[group.rank_in_group]
        return super().build(common_prefix_len, cm.replace(slot_mapping=slots),
                             *args, **kwargs)


class _MLABuilder(_LocalSlots, rocm.DeepseekV4ROCMAiterMLASparseMetadataBuilder):
    pass


class _SWABuilder(_LocalSlots, rocm.DeepseekV4ROCMAiterSparseSWAMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Zigzag PCP splits one request into up to two local queries.
        self.no_replay_start = self.no_replay_start.new_zeros(
            2 * self.vllm_config.scheduler_config.max_num_seqs + 1)


class _CompressorBackend(CompressorBackend):
    @classmethod
    def supports_pcp(cls):
        return True


def _bind_global_compressor(compressor, *, paired=False):
    # V4State supplies global state slots, positions and request indices.
    compressor.state_cache.get_attn_backend = lambda: _CompressorBackend
    compressor.register_forward_pre_hook(_global_positions if paired else _global_scores)


class _MLABackend(rocm.DeepseekV4ROCMAiterMLASparseBackend):
    @classmethod
    def supports_pcp(cls):
        return True

    @staticmethod
    def get_builder_cls():
        return _MLABuilder


class _SWABackend(DeepseekSparseSWABackend):
    @classmethod
    def supports_pcp(cls):
        return True

    @staticmethod
    def get_builder_cls():
        return _SWABuilder


class _IndexerBuilder(DeepseekV4IndexerBackend.get_builder_cls()):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False,
              *, global_writes=False):
        if not global_writes or not self.use_pcp or self.compress_ratio != 4:
            return super().build(common_prefix_len, common_attn_metadata, fast_build)
        # Keep Core's PCP query planning (use_pcp=True). Only slot assembly
        # sees one local segment: V4State replaces it before the first write.
        cm = common_attn_metadata
        slots = cm.slot_mapping.view(self.pcp_world_size, -1)[self.pcp_rank]
        local = copy(self)
        local.pcp_world_size, local.pcp_rank = 1, 0
        return super(_IndexerBuilder, local).build(
            common_prefix_len, cm.replace(slot_mapping=slots), fast_build)


class _IndexerBackend(DeepseekV4IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return _IndexerBuilder


class _GlobalWrites(ModelSpecificAttnMetadata):
    def get_extra_attn_kwargs(self, attn_metadata_builder, num_reqs):
        return {"global_writes": True} if isinstance(attn_metadata_builder, _IndexerBuilder) else {}


class V4State(DefaultModelState):
    """Reuse MRV2's global request order for writes and local chunk metadata for reads."""

    def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                     attn_groups, kv_cache_config, **kwargs):
        if input_batch.pcp is not None and kwargs.get("model_specific_attn_metadata") is None:
            kwargs["model_specific_attn_metadata"] = _GlobalWrites()
        meta = super().prepare_attn(input_batch, cudagraph_mode, block_tables, slot_mappings,
                                    attn_groups, kv_cache_config, **kwargs)
        if input_batch.pcp is None:
            return meta
        manager = self.runner.pcp_manager
        batch = manager.global_batch
        n = batch.num_tokens
        tables = self.runner.block_tables
        # PCP gathers local rows into its own buffers. Core's forward buffers
        # remain available for the unpartitioned compressor state tables.
        blocks = tables.gather_block_tables(batch.idx_mapping, batch.num_reqs)
        # PCPManager.prepare_slot_mappings already populated this batch's
        # global rows before converting them to the rank-major layout.
        slots = manager._global_batch_slot_mappings[:, :n]
        ids = torch.bucketize(torch.arange(n, device=batch.positions.device),
                              batch.query_start_loc[1:batch.num_reqs + 1],
                              right=True, out_int32=True)
        for i, groups in enumerate(attn_groups):
            for group in groups:
                spec = group.kv_cache_spec
                item = meta[group.layer_names[0]]
                if isinstance(item, CompressorMetadata):
                    item.block_table = blocks[i]
                    item.token_to_req_indices = ids
                    item.slot_mapping = slots[i]
                    item.num_decode_tokens = 0
                    item.c128_boundary = None
                elif isinstance(item, DeepseekSparseSWAMetadata):
                    item.cache_positions = batch.positions[:n]
                    item.cache_slot_mapping = slots[i]
                elif spec.tokens_per_state in (4, 128):
                    # The indexer reads local queries but its compressor, like
                    # the MLA compressor, now writes restored global rows.
                    item.slot_mapping = get_compressed_slot_mapping(
                        n, slots[i], batch.query_start_loc, batch.seq_lens,
                        blocks[i], spec.num_states, spec.tokens_per_state)
        meta["_v4_restore"] = (manager.restore_hidden_states, batch.positions[:n])
        return meta


def _global_positions(module, inputs):
    # C4 scores have already been restored together. Query positions elsewhere
    # in the attention layer must stay local to this PCP rank.
    meta = get_forward_context().attn_metadata
    if not isinstance(meta, dict) or "_v4_restore" not in meta:
        return None
    return inputs[0], meta["_v4_restore"][1], inputs[2]


def _restore_pair(main, index, restore):
    # Core's fused GEMM returns adjacent views. Reuse that allocation even
    # in inference_mode, where tensors do not record their view base.
    rows, width = main.shape
    stride = (width + index.shape[1], 1)
    if (main.stride() == index.stride() == stride
            and main.untyped_storage().data_ptr() == index.untyped_storage().data_ptr()
            and index.storage_offset() == main.storage_offset() + width
            and main.shape[0] == index.shape[0] and main.dtype == index.dtype):
        packed = main.as_strided((rows, stride[0]), stride)
    else:
        packed = torch.cat((main, index), dim=-1)
    return restore(packed).split((width, index.shape[1]), dim=-1)


def _restore_bundle(kv, main, index, restore):
    # Reinterpret BF16 pairs and FP32 scores as 32-bit words. No cast,
    # reduction or arithmetic is allowed on the payload.
    # BF16 views need aligned pairs for the reinterpretation. Never change
    # the number of collectives based on a rank-local storage layout.
    if kv.stride(-1) != 1 or kv.storage_offset() % 2 or kv.stride(0) % 2:
        kv = kv.clone(memory_format=torch.contiguous_format)
    tensors = (kv, main) if index is None else (kv, main, index)
    words = tuple(t.view(torch.int32) for t in tensors)
    packed = restore(torch.cat(words, dim=-1))
    pieces = packed.split([w.shape[-1] for w in words], dim=-1)
    full_kv = pieces[0].view(kv.dtype).contiguous()
    full_main = pieces[1].view(main.dtype)
    full_index = None if index is None else pieces[2].view(index.dtype)
    return full_kv, full_main, full_index


def _global_scores(module, inputs):
    meta = get_forward_context().attn_metadata
    if not isinstance(meta, dict) or "_v4_restore" not in meta:
        return None
    restore, positions = meta["_v4_restore"]
    scores, _, rotary = inputs
    return restore(scores.contiguous()), positions, rotary


def _paged(q, cache, weights, lengths, tables, schedule, max_model_len, *, compress_ratio):
    # V4 C4 stores token-major FP8 rows followed by one FP32 scale per row.
    # The generic V4.1 decode scorer assumes shuffled 16x16 tiles.
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_fp8_paged_mqa_logits_triton

    if compress_ratio != 4 or cache.shape[1] != 64:
        raise ValueError("V4 requires C4 with 64 index keys per page")
    return rocm_fp8_paged_mqa_logits_triton(
        q, cache, weights, lengths, tables, max_model_len, cache_layout="NORMAL")


@cache
def _v4_indexer():
    # The AITER FP8 scorer fails HCU LLVM lowering at long C4 lengths.
    # Keep the Adapter's native gather, chunk loop and top-k.
    from hcu_adapter.bridges.vllm_dsv41 import indexer as bridge
    from hcu_adapter.features.dsa.hy4_sparse_indexer import _lightop_provider

    selected = _lightop_provider()
    if selected is None:
        raise RuntimeError("DeepSeek V4 PCP needs the gfx938 LightOp MQA provider")
    owner, scorer = selected
    logits = bind_constructor(bridge.prefill_logits, {"_PREFILL_SCORER": scorer})
    bindings = {"rocm_fp8_mqa_logits": logits, "rocm_fp8_paged_mqa_logits": _paged}
    native = bind_constructor(bridge._indexer, bindings)
    return owner, scorer, bind_constructor(bridge.indexer, {"_indexer": native})


class _Scorer(SparseAttnIndexer):
    def forward_hip(self, hidden_states, q_quant, k, weights):
        owner, scorer, indexer = _v4_indexer()
        if owner.fp8_mqa_logits is not scorer:
            raise RuntimeError("V4 prefill scorer changed during execution")
        return indexer(self, hidden_states, q_quant, k, weights)

    forward_native = forward_hip


class _Indexer(DeepseekV4Indexer):
    def _get_attn_cls(self):
        return _Scorer


@cache
def _provider():
    if vllm_flashmla.selected_mode() == "native":
        vllm_flashmla.require_healthy()
        return vllm_flashmla._native_provider()
    return None


def _prefill(**kwargs):
    provider = _provider()
    if provider is not None:
        vllm_flashmla._require_dispatch_healthy()
        if try_prefill(**kwargs, provider=provider):
            return
    rocm.rocm_sparse_attn_prefill(**kwargs)


@cache
def _forward_mqa(device):
    from .. import inverse_rope_hcu, inverse_rope_policy

    forward = rocm.DeepseekV4ROCMAiterMLAAttention.forward_mqa
    if inverse_rope_policy.selected_mode() != "hcu":
        return forward
    inverse = rocm.rocm_inverse_rope_rows_
    op = inverse_rope_hcu.prepare_operator(inverse, device)
    return bind_constructor(forward, {
        "rocm_inverse_rope_rows_": inverse_rope_hcu.route(inverse, op),
    })


def _direct_prefill(forward):
    from hcu_adapter.kernels import mla_sparse_prefill_dtk as mla

    # Optional adapter ABI. Older releases keep the original tiled path.
    scope = getattr(mla, "zero_copy_output_scope", None)
    can_swap = getattr(mla, "can_swap_prefill_output", None)
    if not callable(scope) or not callable(can_swap):
        return forward
    try:
        signature(scope).bind(None, dsv4_direct=True)
    except (TypeError, ValueError):
        return forward

    def run(self, q, kv, positions, output):
        # ROCm allocates o_padded in forward. Keep that exact tensor alive
        # through attention, in-place inverse RoPE and the output projection.
        if (isinstance(output, torch.Tensor) and output.shape == q.shape
                and q.shape[0] in (2304, 4096)):
            meta = get_forward_context().attn_metadata
            if isinstance(meta, dict) and "_v4_restore" in meta:
                swa = meta[self.swa_cache_layer.prefix]
                if (not swa.num_decodes and not swa.num_decode_tokens
                        and swa.num_prefill_tokens == q.shape[0]
                        and can_swap(output)):
                    with scope(output, dsv4_direct=True):
                        return forward(self, q, kv, positions, output)
        return forward(self, q, kv, positions, output)

    return run


class V4Attention(rocm.DeepseekV4ROCMAiterMLAAttention):
    backend_cls = _MLABackend
    swa_backend_cls = _SWABackend
    _forward_prefill = bind_constructor(
        rocm.DeepseekV4ROCMAiterMLAAttention._forward_prefill,
        {"rocm_sparse_attn_prefill": _prefill},
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # All ranks must launch collectives in identical order, even when
        # only some have reached the short-context indexer threshold.
        forward = _forward_mqa(self.q_norm.weight.device)
        optimize = optional_custom_ops_allowed()
        if optimize and _flag("HCU_DSV4_PCP_DIRECT_MLA", default=True):
            forward = _direct_prefill(forward)
        self.forward_mqa = MethodType(forward, self)
        self.aux_stream_list = None
        self._use_aiter_sparse_mla = False
        pair = optimize and _flag("HCU_DSV4_PCP_PAIR_SCORES", default=False)
        self._bundle_kv = (optimize and self.compressor is not None
                           and _flag("HCU_DSV4_PCP_BUNDLE_KV", default=not pair))
        self._pair_scores = (pair and not self._bundle_kv and self.indexer is not None
                             and self.compressor is not None)
        paired = self._pair_scores or self._bundle_kv
        if self.compressor is not None:
            _bind_global_compressor(self.compressor, paired=paired)
        if self.indexer is not None:
            self.indexer.aux_stream = None
            self.indexer.k_cache.get_attn_backend = lambda: _IndexerBackend
            _bind_global_compressor(self.indexer.compressor, paired=paired)

    def _run_parallel_input_projections(self, hidden_states):
        result = super()._run_parallel_input_projections(hidden_states)
        if not self._pair_scores:
            return result
        meta = get_forward_context().attn_metadata
        if not isinstance(meta, dict) or "_v4_restore" not in meta:
            return result
        qr_kv, main, index, weights = result
        main, index = _restore_pair(main, index, meta["_v4_restore"][0])
        return qr_kv, main, index, weights

    def _prepare_and_attn(self, hidden_states, qr, kv, qr_scale, kv_score,
                          indexer_kv_score, indexer_weights, positions, o_padded):
        if self._bundle_kv:
            meta = get_forward_context().attn_metadata
            if isinstance(meta, dict) and "_v4_restore" in meta:
                global_kv, kv_score, indexer_kv_score = _restore_bundle(
                    kv, kv_score, indexer_kv_score, meta["_v4_restore"][0])
                # The eager sequential pipeline passes kv directly to
                # _fused_qnorm_rope_kv_insert. Keep both views call-local.
                kv = (kv, global_kv)
        return super()._prepare_and_attn(
            hidden_states, qr, kv, qr_scale, kv_score, indexer_kv_score,
            indexer_weights, positions, o_padded)

    def _get_indexer_cls(self, vllm_config):
        return _Indexer

    def _forward_decode(self, q, *args, **kwargs):
        # MRV2 uses a zero-length request on idle PCP ranks. KV collectives
        # already ran, but the local attention kernel cannot reshape zero rows.
        if q.shape[0] == 0:
            return 0
        return super()._forward_decode(q, *args, **kwargs)

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        if not isinstance(attn_metadata, dict) or "_v4_restore" not in attn_metadata:
            return super()._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)
        swa = attn_metadata[self.swa_cache_layer.prefix]
        restore, cache_positions = attn_metadata["_v4_restore"]
        cache = self.swa_cache_layer.kv_cache
        cos_sin = self.rotary_emb.cos_sin_cache
        if isinstance(kv, tuple):
            kv, global_kv = kv
        else:
            global_kv = restore(kv.contiguous())
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            global_kv, cache, swa.cache_slot_mapping, cache_positions,
            cos_sin, swa.block_size, None, False)
        return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q, kv, cache.view(cache.shape[0], -1), swa.slot_mapping[:0], positions,
            cos_sin, self.padded_heads, self.eps, swa.block_size)
