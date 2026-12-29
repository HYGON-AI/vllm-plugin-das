# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Owned V41 FP4 classes reusing official constructors and forward methods."""
from __future__ import annotations

from .adapter_api import adapter_module as _adapter_module

import hashlib
import inspect
from types import FunctionType

import torch
validate_config = _adapter_module('fp4_indexer').validate_config
_op_disabled = _adapter_module('kill_switch').op_disabled
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41 import attention as common
from vllm.models.deepseek_v41.amd import rocm
from vllm.models.deepseek_v41.common.ops import indexer_k_store as store
from vllm.v1.attention.backends.mla import indexer as metadata

from . import fp4_packer, wo_a_layout
from .dsv41.prefill_defaults import indexer_logits_default
from .fp4_indexer_lightop import Fp4Query, cache_view, load_providers, providers, rotate_bf16
from .fp4_workspace import bounded_prefill_rows, uses_bounded_workspace
from .v41_pcp import HcuV41PcpAttention
from .qkv_split import qualify_qkv_split, try_attention_split
from .v41_pcp_layer_split import LayerSplitAttentionMixin, LayerSplitIndexerMixin


# Reviewed vLLM v0.36.0 (770a0d5e). Core owns cache and compressor
# construction via hooks. Only the FP4 policy needs a private namespace.
_HASHES = {
    'attention': 'c3eefd2b724a635f1ba4d3f8c498c6f6a8065bfe2859686adb327e82f7cd786c',
    'cache': '9c851d7343afbaab3201a8a019a9834b4299be12e7499ca9fcdb09ccd846ed20',
    'indexer': '35d7fdf8a86d321559e2081ca205d15e52ac55496cad0f5a3f24504889600901',
    'metadata': 'a4953e668be085335137989b6443331a732c433647794ad96b30730de77d3771',
}
_originals = {}


def _constructor(kind, function, substitutions):
    if hashlib.sha256(inspect.getsource(function).encode()).hexdigest() != _HASHES[kind]:
        raise RuntimeError('FP4 native constructor source changed: ' + kind)
    if not all(key in function.__globals__ for key in substitutions):
        raise RuntimeError('FP4 constructor anchor missing: ' + kind)
    namespace = dict(function.__globals__)
    namespace.update(substitutions)
    result = FunctionType(function.__code__, namespace, function.__name__,
                          function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = function.__annotations__
    result.__qualname__ = function.__qualname__
    _originals[kind] = function
    return result


def check_native_contract():
    current = dict(attention=common.DeepseekV4Attention.__init__,
                   cache=common.DeepseekV4IndexerCache.__init__,
                   indexer=common.DeepseekV4Indexer.__init__,
                   metadata=metadata.DeepseekV32IndexerMetadataBuilder.__init__)
    if any(current[k] is not fn for k, fn in _originals.items()):
        raise RuntimeError('FP4 native constructor identity changed')


def preflight(cfg):
    plan = validate_config(cfg)
    if plan is None:
        raise ValueError('FP4 owned model requires explicit FP4 opt-in')
    from .v41_indexer_activation import admit_config, check_health
    admit_config(cfg)
    check_health()
    fp4_packer.check_health()
    if fp4_packer._state is None or fp4_packer._state['mode'] != 'triton':
        raise RuntimeError('FP4 lowering not published before model allocation')
    check_native_contract()
    load_providers()
    return plan


def _select(cfg):
    return validate_config(cfg) is not None


_METADATA_INIT = _constructor(
    'metadata', metadata.DeepseekV32IndexerMetadataBuilder.__init__,
    {'dsa_indexer_uses_fp4': _select, '_use_flattening': lambda cfg: True,
     '_supports_varlen_paged_mqa_logits': lambda: False})


class Fp4MetadataBuilder(metadata.DeepseekV32IndexerMetadataBuilder):
    def __init__(self, *args, block_table_width: int, **kwargs) -> None:
        _METADATA_INIT(self, *args, block_table_width=block_table_width, **kwargs)
        self._prefill_logits_bytes = indexer_logits_default(self.vllm_config)
        if uses_bounded_workspace(self.device):
            self.max_prefill_buffer_size = bounded_prefill_rows(
                self.max_prefill_buffer_size, self.vllm_config.model_config.max_model_len)

    def _split_indexer_prefill_chunks(
        self, compressed_seq_lens_cpu, prefill_query_lens_cpu, workspace_size,
        max_logits_bytes, request_offset=0, fused_mqa_topk_eligible=False,
    ):
        return super()._split_indexer_prefill_chunks(
            compressed_seq_lens_cpu, prefill_query_lens_cpu, workspace_size,
            self._prefill_logits_bytes or max_logits_bytes, request_offset,
            fused_mqa_topk_eligible=fused_mqa_topk_eligible)


class Fp4IndexerBackend(metadata.DeepseekV41IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return Fp4MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        # Logical block is always 64 tokens; ratio-2 pages are 32 physical
        # records handled by decode staging, not a different logical block.
        return [64]


class Fp4IndexerCache(common.DeepseekV4IndexerCache):
    # Keep normal V41 metadata, never claim gfx950's AITER page order.
    __init__ = _constructor('cache', common.DeepseekV4IndexerCache.__init__,
                            {'dsa_indexer_uses_fp4': lambda cfg: False})

    def get_attn_backend(self):
        return Fp4IndexerBackend

    def get_kv_cache_config(self, vllm_config):
        plan = validate_config(vllm_config)
        if (plan is None or self.head_dim != 68
                or self.compress_ratio not in plan.ratios):
            raise ValueError('FP4 cache/spec admission changed before allocation')
        return super().get_kv_cache_config(vllm_config)

    def bind_kv_cache(self, kv_cache):
        cache_view(kv_cache.squeeze(1))
        return super().bind_kv_cache(kv_cache)


_INDEXER_INIT = _constructor('indexer', common.DeepseekV4Indexer.__init__,
                             {'_indexer_uses_fp4': _select})


class Fp4Indexer(common.DeepseekV4Indexer):
    def _wq_b_proj(self, qr, qr_scale=None):
        if isinstance(qr, torch.Tensor) and qr.dtype == torch.int8:
            from .int8_wq_b import project

            return project(self.wq_b, qr, qr_scale, indexer=True)
        return super()._wq_b_proj(qr, qr_scale)

    def __init__(self, *args, **kwargs):
        cfg = args[0] if args else kwargs['vllm_config']
        preflight(cfg)
        _INDEXER_INIT(self, *args, **kwargs)

    def _produce_k(self, latent, positions, rotary_emb):
        meta = get_forward_context().attn_metadata
        if not isinstance(meta, dict) or latent is None:
            return
        cache = cache_view(self.k_cache.kv_cache)
        slots = meta[self.k_cache.prefix].slot_mapping
        k_pre, _ = self.wk(latent)
        if (not self.owns_k or k_pre.dtype != torch.bfloat16 or k_pre.ndim != 2
                or k_pre.shape[1] != 128 or k_pre.stride(1) != 1
                or slots.dtype not in (torch.int32, torch.int64)
                or slots.numel() > k_pre.shape[0] or slots.numel() > positions.numel()):
            raise ValueError('FP4 producer BF16/slot contract mismatch')
        if not slots.numel():
            return
        # The official fused norm/RoPE/quant/store owns every mathematical
        # and sentinel operation. Only its existing layout parameters differ.
        kernel = store._indexer_k_norm_rope_quant_store_kernel
        kernel[(slots.numel(),)](
            k_pre, k_pre.stride(0), positions, self.k_norm.weight,
            self.k_norm.variance_epsilon, rotary_emb.cos_sin_cache,
            rotary_emb.cos_sin_cache.stride(0), cache, slots, cache.shape[1],
            HEAD_SIZE=128, ROPE_HEAD_DIM=64, COMPRESS_RATIO=self.compress_ratio,
            TOKEN_STRIDE=64, SCALE_DIM=4, KV_BLOCK_STRIDE=cache.stride(0),
            FP8_MAX=448.0, USE_FP4=True, MX_SCALE=False, SHUFFLE=False,
            BLOCK_TILE_SIZE=1, HEAD_TILE_SIZE=1, num_warps=1)

    def forward_q(self, qr, qr_scale, indexer_weights, positions, rotary_emb):
        q = self._wq_b_proj(qr, qr_scale).view(-1, self.n_head, self.head_dim)
        packed, weights = common.fused_indexer_q_rope_quant(
            positions, q, rotary_emb.cos_sin_cache, indexer_weights,
            self.softmax_scale, self.n_head**-0.5, use_fp4=True,
            weights_out_dtype=torch.float32)
        reader = getattr(self, 'indexer_op', None)
        lazy = (q, positions, rotary_emb.cos_sin_cache, getattr(reader, 'fp4_prefill_default', False))
        return Fp4Query(*packed, lazy_bf16=lazy), None, weights


def _compressor_factory(*args, **kwargs):
    cfg = args[0] if args else kwargs['vllm_config']
    if cfg.parallel_config.prefill_context_parallel_size > 1 and cfg.speculative_config is not None:
        from .pcp_dspark import HcuPcpDSparkCompressor
        return HcuPcpDSparkCompressor(*args, **kwargs)
    return common.DeepseekCompressor(*args, **kwargs)


_COMMON_INIT = _constructor('attention', common.DeepseekV4Attention.__init__,
                            {'_indexer_uses_fp4': _select})


class _Fp4CommonAttention(common.DeepseekV4Attention):
    compressor_cls = staticmethod(_compressor_factory)

    def _indexer_cache_cls(self):
        return Fp4IndexerCache

    def __init__(self, *args, **kwargs):
        cfg = args[0] if args else kwargs['vllm_config']
        preflight(cfg)
        _COMMON_INIT(self, *args, **kwargs)


class Fp4Attention(rocm.DeepseekV41ROCMAiterMLAAttention, _Fp4CommonAttention):
    # MRO routes native super().__init__ to our private common constructor;
    # Its post-init, attention/forward and loading stay native.
    def __init__(self, *args, **kwargs):
        from .environment import _flag, optional_custom_ops_allowed

        cfg = args[0] if args else kwargs['vllm_config']
        super().__init__(*args, **kwargs)
        if (not self.use_pcp and not self.kv_mxfp8 and not self.accepts_unnormed_unroped_query
                and self.n_local_heads == self.padded_heads == 64):
            qualify_qkv_split(self.rotary_emb.cos_sin_cache.device)
        self._hcu_wo_a_layout = wo_a_layout.configured(cfg, self.wo_a.weight.device)
        self._int8_wq_b_device = None
        self._int8_wq_b_direct = None
        allow_custom = optional_custom_ops_allowed()
        if allow_custom and type(self) is Fp4Attention and _flag('HCU_DSV41_WQ_B_INT8_DIRECT', default=True):
            from .int8_wq_b import configure_direct_gemm

            self._int8_wq_b_direct = configure_direct_gemm(cfg)
        if allow_custom and _flag('VLLM_HCU_DSV41_INT8_WQ_B', default=True) and type(self.indexer) is Fp4Indexer:
            from .int8_wq_b import configured_device

            self._int8_wq_b_device = configured_device(self.indexer.vllm_config)
        from .qnorm_token_fp8 import configure
        from .qnorm_token_int8 import configure as configure_int8

        self._hcu_qnorm_token_fp8 = configure(self, cfg)
        self._hcu_qnorm_token_int8 = (
            None if self._hcu_qnorm_token_fp8 is not None else configure_int8(self, cfg)
        )

    def _o_proj(self, attn_out, positions):
        if self._hcu_wo_a_layout and wo_a_layout.supported(self, attn_out):
            return self._wo_b_after_wo_a(wo_a_layout.project(self, attn_out))
        return super()._o_proj(attn_out, positions)

    def _indexer_cls(self, k_cache):
        return Fp4Indexer

    @staticmethod
    def _compressor_kv_score_mm(hidden_states, weight):
        from .adapter_api import optional_adapter_module
        from .environment import fp8_fusions_enabled

        # Earlier providers changed reduction order at M=65/129. Only the
        # fixed-partition API is eligible. Never hide launch or OOM errors.
        mod = None
        if fp8_fusions_enabled() and not _op_disabled('vllm_compressor_gemm'):
            mod = optional_adapter_module('hcu_adapter.kernels.compressor_gemm_triton')
        supported = getattr(mod, 'supported', None)
        project = getattr(mod, 'bf16_to_fp32_mm', None)
        if (getattr(mod, 'SPLIT_K', None) == 8 and callable(supported)
                and callable(project) and supported(hidden_states, weight) is True):
            result = project(hidden_states, weight)
            if result is not None and result is not NotImplemented:
                return result
        return torch.mm(hidden_states, weight.T, out_dtype=torch.float32)

    def _run_parallel_input_projections(self, hidden_states):
        if self.compressor is None:
            return super()._run_parallel_input_projections(hidden_states)
        from vllm import envs
        try:
            from vllm.utils.multi_stream_utils import execute_in_parallel
        except ImportError:
            from vllm.utils.torch_utils import execute_in_parallel

        aux_streams = self.aux_stream_list
        if aux_streams is not None:
            aux_streams = aux_streams[:2]
        compressor = self.compressor
        aux_fns = [
            lambda: self._compressor_kv_score_mm(hidden_states, compressor.fused_wkv_wgate.weight),
            None,
        ]
        if self.indexer is not None:
            indexer = self.indexer
            aux_fns[1] = lambda: indexer.weights_proj(hidden_states)[0]
        qr_kv, (kv_score, indexer_weights) = execute_in_parallel(
            lambda: self._fused_wqa_wkv_gemm(hidden_states),
            aux_fns,
            self.ln_events[0],
            self.ln_events[1:3],
            aux_streams,
            enable=hidden_states.shape[0] <= envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD,
        )
        return qr_kv, kv_score, indexer_weights

    def _forward_csa2_full(self, hidden_states, positions):
        try:
            from vllm.utils.multi_stream_utils import execute_in_parallel
        except ImportError:
            from vllm.utils.torch_utils import execute_in_parallel

        attn_metadata = get_forward_context().attn_metadata
        compressor = self.compressor
        indexer = self.indexer
        assert compressor is not None and indexer is not None
        aux_streams = self.aux_stream_list
        assert aux_streams is not None and len(aux_streams) >= 2

        def default_chain():
            qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
            q = self._wq_b_proj(qr, qr_scale).view(
                -1, self.n_local_heads, self.head_dim
            )
            return (
                self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata),
                qr,
                qr_scale,
                kv,
            )

        def compressor_chain():
            kv_score = self._compressor_kv_score_mm(
                hidden_states, compressor.fused_wkv_wgate.weight
            )
            latent = compressor(kv_score, positions)
            compressor.insert_cache(latent, positions, self.rotary_emb)
            return latent

        def indexer_weights_chain():
            weights, _ = indexer.weights_proj(hidden_states)
            return weights

        (q, qr, qr_scale, kv), (latent, indexer_weights) = execute_in_parallel(
            default_chain,
            [compressor_chain, indexer_weights_chain],
            self.ln_events[0],
            self.ln_events[1:3],
            aux_streams[:2],
            enable=True,
            default_first=True,
        )

        indexer._produce_k(latent, positions, self.indexer_rotary_emb)
        index_q, index_q_scale, index_weights_out = indexer.forward_q(
            qr, qr_scale, indexer_weights, positions, self.indexer_rotary_emb
        )
        return q, kv, index_q, index_q_scale, index_weights_out

    def _split_qkv_and_norm(self, qr_kv):
        from .qnorm_token_fp8 import try_split
        from .qnorm_token_int8 import try_split as try_split_int8

        fused = try_split(self, qr_kv)
        if fused is not None:
            return fused
        fused_int8 = try_split_int8(self, qr_kv)
        if fused_int8 is not None:
            return fused_int8
        qr, qr_scale, kv = super()._split_qkv_and_norm(qr_kv)
        if (self._int8_wq_b_device is not None and type(self) is Fp4Attention
                and type(self.indexer) is Fp4Indexer
                and self._prepare_and_attn_fn == self._prepare_and_attn
                and getattr(self.indexer.forward_q, '__func__', None) is Fp4Indexer.forward_q):
            from .int8_wq_b import share

            # FULL, reindex and serial prep already carry the pair over their
            # own fork/join (or call) boundaries. It is never stored on a layer.
            qr, qr_scale = share(self.indexer.vllm_config, self._int8_wq_b_device,
                                 self, qr, qr_scale)
        return qr, qr_scale, kv

    def _wq_b_proj(self, qr, qr_scale=None):
        if self._int8_wq_b_direct is not None:
            from .int8_wq_b import project_direct

            out = project_direct(self._int8_wq_b_direct, self.wq_b, qr, qr_scale)
            if out is not None:
                return out
        if isinstance(qr, torch.Tensor) and qr.dtype == torch.int8:
            from .int8_wq_b import project

            return project(self.wq_b, qr, qr_scale, indexer=False)
        return super()._wq_b_proj(qr, qr_scale)

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        result = try_attention_split(self, q, kv, positions, attn_metadata)
        if result is not None:
            return result
        return super()._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)


class Fp4PcpAttention(HcuV41PcpAttention, _Fp4CommonAttention):
    """Native PCP preparation plus the FP4 private common constructor.

    MRO keeps the upstream post-init and PCP local-row/empty-rank handling. Only
    the index cache and indexer change; collectives and source-layer sharing
    remain in the unmodified common forward.
    """
    def _indexer_cls(self, k_cache):
        return Fp4Indexer


class Fp4LayerSplitIndexer(LayerSplitIndexerMixin, Fp4Indexer):
    """Keep the official FP4 producer/reader; write only on the source owner."""


class Fp4LayerSplitPcpAttention(LayerSplitAttentionMixin, Fp4PcpAttention):
    """FP4 constructors plus shared main/SWA ownership and bounded replay."""

    def _indexer_cls(self, k_cache):
        return Fp4LayerSplitIndexer


_FP4_OUTPUT_PROJECTION = Fp4Attention._o_proj
