# SPDX-License-Identifier: Apache-2.0
"""HCU FlashAttention providers for v0.33 AMD Qwen4Exp QSA."""

import logging
import os
from copy import copy
from functools import lru_cache, wraps
from importlib import import_module
from types import ModuleType

import torch
from vllm.models.qwen4_exp.amd import model as core_model
from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer

from hcu_vllm_das.attention import qwen4_graph_dispatch
from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
from hcu_vllm_das.attention.qwen4_mixed_prefill import (
    MIN_QUERY_LENGTH,
    raw_state_backend,
)

# Core's QSA imports its model module. Start with the model, as Core's
# registry does, so both modules finish defining their classes.
qsa = import_module(core_model.Qwen4ExpQSAAttention.__module__)
_E5M2 = "fp8_e5m2"
_E4M3 = "fp8_e4m3"
_FP8_ARCHES = {_E5M2: "gfx936", _E4M3: "gfx938"}
# Small decode batches are faster with the Core selector on gfx938.
_BF16_FUSED_MIN_ROWS = 512
logger = logging.getLogger(__name__)


def _supports_fp8_arch(cache_dtype, architecture, quant_config):
    if _FP8_ARCHES.get(cache_dtype) == architecture:
        return True
    if (cache_dtype, architecture) != (_E5M2, "gfx938"):
        return False
    from ..quantization.qwen4_channel_int8 import Qwen4ChannelInt8Config

    return isinstance(quant_config, Qwen4ChannelInt8Config)


@lru_cache(maxsize=1)
def _load_vendor_qsa():
    from flash_attn import (
        qsa_paged_select_tokens_func,
        sparse_gqa_paged_attn_fp8_func,
    )
    from flash_attn.flash_attn_interface import flash_attn_cuda

    if not (
        callable(getattr(flash_attn_cuda, "qsa_paged_select_tokens", None))
        and callable(
            getattr(flash_attn_cuda, "sparse_gqa_paged_attention_fp8", None)
        )
    ):
        raise RuntimeError("FlashAttention wheel lacks the native QSA selector or FP8 reader")
    logger.info("Qwen4Exp QSA selected FlashAttention FP8 and fused token selection")
    return qsa_paged_select_tokens_func, sparse_gqa_paged_attn_fp8_func


@lru_cache(maxsize=1)
def _load_native_selector():
    try:
        flash_attn = import_module("flash_attn")
        interface = import_module("flash_attn.flash_attn_interface")
    except ImportError:
        return None
    # Inspect real exports because the Adapter stub fabricates callable names.
    selector = vars(flash_attn).get("qsa_paged_select_tokens_func")
    native = vars(interface).get("flash_attn_cuda")
    if (
        not callable(selector)
        or not isinstance(native, ModuleType)
        or not callable(vars(native).get("qsa_paged_select_tokens"))
    ):
        return None
    logger.info(
        "Qwen4Exp BF16 QSA enabled FlashAttention token selection for batches "
        "of at least %d rows", _BF16_FUSED_MIN_ROWS,
    )
    return selector


class HcuFP8QSAFlashAttentionBackend(qsa.Qwen4ExpQSAFlashAttentionBackend):
    supported_kv_cache_dtypes = list(_FP8_ARCHES)

    @staticmethod
    def get_name():
        return "QWEN4_EXP_QSA_HCU_FLASH_ATTN"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype):
        return kv_cache_dtype is None or kv_cache_dtype in cls.supported_kv_cache_dtypes

    @classmethod
    def supports_combination(
        cls, head_size, dtype, kv_cache_dtype, block_size, use_mla, has_sink,
        use_sparse, use_mm_prefix, device_capability,
    ):
        if has_sink or use_mla or use_mm_prefix:
            return "HCU QSA FP8 uses sparse GQA without sinks or MM prefix attention"
        return None


def _cache_views(kv_cache, head_size):
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


def _dflash_prepare_enabled():
    from hcu_vllm_das.environment import optional_custom_ops_allowed

    return (
        optional_custom_ops_allowed()
        and os.getenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn") == "flash_attn"
    )


def _dflash_prepare(config, attention, arch, options):
    # The fused writer targets device KV directly. Preserve the HiSparse
    # publisher and all non-DFlash routes. Core also checks the gate and RoPE layout.
    spec = getattr(config, "speculative_config", None)
    if (
        getattr(spec, "method", None) != "dflash"
        or arch != "gfx936"
        or options is not None
        or not getattr(attention, "use_fused_qsa_prepare", False)
        or not _dflash_prepare_enabled()
    ):
        return None
    from hcu_adapter._base import Missing

    package = import_module("flash_attn")
    interface = import_module("flash_attn.flash_attn_interface")
    prepare = vars(package).get("qsa_prepare_fp8_func")
    extension = vars(interface).get("flash_attn_cuda")
    native = getattr(extension, "__dict__", {}).get("qsa_prepare_fp8")
    if any(isinstance(fn, Missing) or not callable(fn) for fn in (prepare, native)):
        raise RuntimeError("Qwen4 DFlash E5M2 requires FlashAttention qsa_prepare_fp8")
    return prepare


def install():
    attention = qsa.Qwen4ExpQSAAttention
    impl = qsa.Qwen4ExpQSAFlashAttentionImpl
    if getattr(attention.__init__, "_hcu_vendor_qsa", False):
        return

    from vllm import envs

    # Fused and plain graphs have different opaque QSA operator inputs.
    factor = "VLLM_HCU_QWEN4_DFLASH_PREPARE_ENABLED"
    if envs.environment_variables.setdefault(factor, _dflash_prepare_enabled) is not _dflash_prepare_enabled:
        raise RuntimeError("Qwen4 DFlash prepare compile factor already registered")

    init_attention = attention.__init__
    cache_spec = getattr(attention, "get_kv_cache_spec", None)
    fused_prepare_core = QSAIndexer._fused_prepare
    select_tokens = QSAIndexer._select
    update_cache = impl.do_kv_cache_update
    run_attention = impl.forward_qsa

    @wraps(init_attention)
    def initialize(self, *, vllm_config, config, layer_id, quant_config=None,
                   reduce_results=True, prefix=""):
        cache = vllm_config.cache_config
        kv_cache_dtype = cache.cache_dtype if cache is not None else None
        options = (getattr(vllm_config, "additional_config", None) or {}).get("hcu_qwen4_hisparse")
        if options is not None:
            from .qwen4_host_cache import QsaHostCache, geometry, select_layer

            shape = geometry(vllm_config, kv_cache_dtype, options)
            if not select_layer(options, config, layer_id):
                options = None
        fp8_arch = _FP8_ARCHES.get(kv_cache_dtype)
        if fp8_arch is not None:
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if not _supports_fp8_arch(
                kv_cache_dtype, device.gcnArchName.split(":")[0], quant_config
            ):
                raise NotImplementedError(
                    f"HCU QSA {kv_cache_dtype} is validated on {fp8_arch}"
                )
            select, read = _load_vendor_qsa()
            # Give the released constructor its accepted BF16 view. Its side
            # caches keep the Core layout, and the shared config keeps the requested dtype.
            vllm_config = copy(vllm_config)
            vllm_config.cache_config = copy(cache)
            vllm_config.cache_config.cache_dtype = "auto"
        init_attention(
            self, vllm_config=vllm_config, config=config, layer_id=layer_id,
            quant_config=quant_config, reduce_results=reduce_results, prefix=prefix,
        )
        if fp8_arch is not None:
            # The indexer specifies BF16 independently. Read the final block
            # size from the shared config after Core aligns the hybrid caches.
            self.indexer.raw_key_cache.cache_config = cache
            self.indexer.compressed_key_cache.cache_config = cache
            self.kv_cache_dtype = kv_cache_dtype
            self.kv_cache_torch_dtype = torch.uint8
            self.attn_backend = HcuFP8QSAFlashAttentionBackend
            self.impl.kv_cache_dtype = kv_cache_dtype
            self.impl._hcu_qsa_reader = read
            self.indexer._hcu_qsa_selector = select
            self.indexer.raw_key_cache.get_attn_backend = raw_state_backend
            prepare = (
                _dflash_prepare(vllm_config, self, device.gcnArchName.split(":")[0], options)
                if kv_cache_dtype == _E5M2
                else None
            )
            self.use_fused_qsa_prepare = prepare is not None
            if prepare is not None:
                self.indexer._hcu_e5m2_fused_prepare = prepare
                logger.info("Qwen4 DFlash uses FlashAttention E5M2 QSA prepare")
            if options is not None:
                if (self.num_kv_heads != 2 or self.head_dim != 256
                        or self.indexer.token_topk != 2048 or self.indexer.compress_ratio != 4):
                    raise ValueError("Qwen4 HCU HiSparse requires 2 KV heads, D256 and 2048x4 QSA")
                current = torch.device("cuda", torch.cuda.current_device())
                self.impl._hcu_hisparse = QsaHostCache(
                    *shape, current, resident_size=options.get("resident_size", 0),
                )
        elif (
            cache is not None
            and cache.cache_dtype in ("auto", "bfloat16")
            and torch.cuda.is_available()
        ):
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if getattr(device, "gcnArchName", "").split(":")[0] == "gfx938":
                self.indexer._hcu_qsa_large_batch_selector = _load_native_selector()

    @wraps(cache_spec)
    def get_spec(self, vllm_config):
        spec = cache_spec(self, vllm_config)
        host = getattr(self.impl, "_hcu_hisparse", None)
        if host is None or not host.resident_size:
            return spec
        return host.offload_spec(spec)

    @wraps(fused_prepare_core)
    def fused_prepare(
        self, projected_q, raw_keys, positions, raw_metadata, compressed_metadata,
        attn, qkv, slot_mapping, gate_out,
    ):
        e5m2_prepare = getattr(self, "_hcu_e5m2_fused_prepare", None)
        if e5m2_prepare is None or getattr(attn, "kv_cache_dtype", None) != _E5M2:
            return fused_prepare_core(
                self, projected_q, raw_keys, positions, raw_metadata,
                compressed_metadata, attn, qkv, slot_mapping, gate_out,
            )
        num_tokens = raw_metadata.num_actual_tokens
        raw_key_cache = self.raw_key_cache
        q = projected_q.new_empty(num_tokens, self.index_n_heads, self.index_head_dim)
        key_cache, value_cache = _cache_views(attn.kv_cache, attn.head_dim)
        main_outputs = e5m2_prepare(
            projected_q,
            raw_keys,
            positions,
            self.rotary_emb.cos_sin_cache,
            self.q_layernorm.weight,
            self.k_layernorm.weight,
            self.q_layernorm.variance_epsilon,
            q,
            raw_key_cache.kv_cache,
            raw_metadata.slot_mapping,
            raw_metadata.block_table,
            raw_metadata.query_start_loc,
            raw_metadata.logical_positions,
            self.compressed_key_cache.kv_cache,
            compressed_metadata.slot_mapping,
            compressed_metadata.k_work_metadata,
            compress_ratio=self.compress_ratio,
            mrope_section=getattr(self.rotary_emb, "mrope_section", None),
            cache_has_rope_pos=bool(raw_key_cache.cache_rope_positions),
            main_qkv=qkv[:num_tokens],
            main_q_norm_weight=attn.q_norm.weight,
            main_k_norm_weight=attn.k_norm.weight,
            main_eps=attn.q_norm.variance_epsilon,
            main_k_cache=key_cache,
            main_v_cache=value_cache,
            main_slot_mapping=slot_mapping[:num_tokens],
            main_k_scale=attn._k_scale,
            main_v_scale=attn._v_scale,
            main_gate_out=None if gate_out is None else gate_out[:num_tokens],
        )
        return q, main_outputs

    @wraps(select_tokens)
    def select(self, query, metadata, out):
        vendor = getattr(self, "_hcu_qsa_selector", None)
        if vendor is None:
            large_batch_selector = getattr(self, "_hcu_qsa_large_batch_selector", None)
            if (
                large_batch_selector is None
                or query.shape[0] < _BF16_FUSED_MIN_ROWS
                or query.shape[1:] != (4, 128)
                or query.dtype != torch.bfloat16
                or self.token_topk != 2048
                or self.compress_ratio != 4
                or out is None
                or not out.is_contiguous()
            ):
                return select_tokens(self, query, metadata, out)
            vendor = large_batch_selector
        return vendor(
            query, self.compressed_key_cache.kv_cache, metadata.block_table,
            metadata.token_to_req, metadata.logical_positions, metadata.seq_lens,
            self.token_topk, self.compress_ratio, out=out,
        )

    @wraps(update_cache)
    def update(self, layer, key, value, kv_cache, slot_mapping):
        if getattr(self, "_hcu_qsa_reader", None) is None or self.kv_cache_dtype != _E5M2:
            return update_cache(self, layer, key, value, kv_cache, slot_mapping)
        if slot_mapping.numel():
            host = getattr(self, "_hcu_hisparse", None)
            if host is not None and host.resident_size:
                host.bind(kv_cache)
                key_cache, value_cache = host.mapped_views()
            else:
                key_cache, value_cache = _cache_views(kv_cache, self.head_size)
            reshape_and_cache_e5m2(
                key, value, key_cache, value_cache, slot_mapping,
                layer._k_scale, layer._v_scale,
            )

            if host is not None:
                if host.resident_size:
                    host.invalidate(slot_mapping)
                else:
                    host.publish(kv_cache, slot_mapping)

    @wraps(run_attention)
    def attend(self, layer, query, key, value, kv_cache, attn_metadata, output,
               token_to_req, output_scale=None, output_block_scale=None):
        vendor = getattr(self, "_hcu_qsa_reader", None)
        if vendor is None:
            return run_attention(
                self, layer, query, key, value, kv_cache, attn_metadata, output,
                token_to_req, output_scale, output_block_scale,
            )
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("HCU QSA does not support fused output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("HCU QSA does not support ALiBi or sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("HCU QSA does not support sliding-window attention")
        n = attn_metadata.num_actual_tokens
        output.zero_()
        if n:
            key_cache, value_cache = _cache_views(kv_cache, self.head_size)
            logical_indices = layer.topk_indices_buffer[:n]
            host = getattr(self, "_hcu_hisparse", None)
            read_table = attn_metadata.block_table
            if (host is not None and n <= host.max_rows
                    and 0 < attn_metadata.max_query_len <= host.rows_per_request):
                # Mirror and resident caches change the addresses only.
                # Keep the same G12 dispatch, padding and crop as GPU-only QSA.
                logical_indices = host.resolve(n, logical_indices, token_to_req[:n], read_table)
                key_cache, value_cache = host.reader.k, host.reader.v
                read_table = host.reader.table
                token_to_req = host.reader.requests[:n]
            elif host is not None:
                host.report_once()
                if host.resident_size:
                    key_cache, value_cache, read_table = host.prefill(attn_metadata)
            max_seq_len = attn_metadata.max_seq_len
            if self.kv_cache_dtype in _FP8_ARCHES and 0 < max_seq_len < logical_indices.shape[1]:
                # The native selector packs valid tokens, including the causal
                # tail, before padding. FULL capture uses the model length bound.
                width = (max_seq_len + 15) // 16 * 16
                logical_indices = logical_indices[:, :width]
            attention_query, attention_output = query[:n], output[:n]
            kv_heads = key_cache.shape[-2]
            mmac_shape = (
                kv_heads in (1, 2)
                and key_cache.shape[-1] == 256
                and query.shape[1:] == (8 * kv_heads, 256)
            )
            start = 0
            use_mmac = False
            if (
                self.kv_cache_dtype in _FP8_ARCHES
                and n >= 512
                and max_seq_len >= 2048
                and attn_metadata.max_query_len >= 512
                and mmac_shape
            ):
                side = layer.indexer._metadata()
                use_mmac = side is not None and side[0].num_prefill_tokens == n
                if (
                    side is not None
                    and not use_mmac
                    and getattr(layer, "is_draft_layer", None) is False
                ):
                    offset = getattr(side[0], "_hcu_mixed_prefill_start", None)
                    if (
                        type(offset) is int
                        and side[0].num_actual_tokens == n
                        and 0 < offset <= n - MIN_QUERY_LENGTH
                        and not qwen4_graph_dispatch.in_target_full_capture()
                        and (not query.is_cuda or not torch.cuda.is_current_stream_capturing())
                    ):
                        start = offset
                        use_mmac = True
            if (
                qwen4_graph_dispatch.in_target_full_capture()
                and self.kv_cache_dtype in _FP8_ARCHES
                and 1 <= n <= qwen4_graph_dispatch.TARGET_FULL_G12_MAX_TOKENS
                and mmac_shape
                and 1 <= getattr(attn_metadata, "max_query_len", 0) <= 4
            ):
                side = layer.indexer._metadata()
                use_mmac = (
                    side is not None
                    and getattr(side[0], "num_prefill_tokens", None) == 0
                    and getattr(side[0], "num_decode_tokens", None) == n
                )
            if start:
                vendor(
                    attention_query[:start], key_cache, value_cache,
                    logical_indices[:start], read_table,
                    token_to_req[:start], out=attention_output[:start],
                    k_scale=layer._k_scale, v_scale=layer._v_scale,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
                attention_query = attention_query[start:]
                logical_indices = logical_indices[start:]
            if use_mmac:
                # The native FP8 MMAC reader takes twelve query heads per
                # KV head. Pad each group separately to preserve the Q-to-KV
                # mapping for TP1 (16 Q / 2 KV) and TP2 (8 Q / 1 KV).
                attention_query = torch.nn.functional.pad(
                    attention_query.unflatten(1, (kv_heads, 8)), (0, 0, 0, 4),
                ).flatten(1, 2)
                attention_output = torch.empty_like(attention_query)
            vendor(
                attention_query, key_cache, value_cache, logical_indices,
                read_table, token_to_req[start:n], out=attention_output,
                k_scale=layer._k_scale, v_scale=layer._v_scale,
                kv_cache_dtype=self.kv_cache_dtype,
            )
            if use_mmac:
                output[start:n].unflatten(1, (kv_heads, 8)).copy_(
                    attention_output.unflatten(1, (kv_heads, 12))[:, :, :8],
                )
                if (
                    n <= qwen4_graph_dispatch.TARGET_FULL_G12_MAX_TOKENS
                    and qwen4_graph_dispatch.in_target_full_warmup()
                    and query.device.type == "cuda"
                    and not getattr(self, "_hcu_qsa_g12_warmup_logged", False)
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    qwen4_graph_dispatch.logger.info(
                        "Qwen4 G12 warmup vendor receipt layer=%s n=%s heads=%s "
                        "side_decode=%s side_prefill=%s scope=%s",
                        getattr(layer, "layer_name", None), n, attention_query.shape[1],
                        side[0].num_decode_tokens, side[0].num_prefill_tokens,
                        qwen4_graph_dispatch.in_target_full_capture(),
                    )
                    self._hcu_qsa_g12_warmup_logged = True
        return output

    qwen4_graph_dispatch.install(
        (core_model.Qwen4ExpForConditionalGeneration, core_model.Qwen4ExpForCausalLM),
        attention,
    )
    initialize._hcu_vendor_qsa = True
    attention.__init__ = initialize
    if cache_spec is not None:
        attention.get_kv_cache_spec = get_spec
    QSAIndexer._fused_prepare = fused_prepare
    QSAIndexer._select = select
    impl.do_kv_cache_update = update
    impl.forward_qsa = attend
