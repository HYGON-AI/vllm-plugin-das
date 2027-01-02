# SPDX-License-Identifier: Apache-2.0
"""HCU FlashAttention providers for v0.36 Qwen4Exp QSA."""

import logging
from copy import copy
from dataclasses import replace
from functools import lru_cache, wraps
from importlib import import_module
from types import ModuleType

import torch
from hcu_adapter.bridges.vllm_capabilities import FP8_KV_DTYPE
from vllm.models.qwen4_exp.amd import model as core_model
from vllm.models.qwen4_exp.amd.qsa_indexer import QSAIndexer

from hcu_vllm_das.environment import optional_custom_ops_allowed
from hcu_vllm_das.attention import qwen4_graph_dispatch
from hcu_vllm_das.attention.qwen4_cache_views import cache_views as _cache_views
from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
from hcu_vllm_das.attention.qwen4_mixed_prefill import (
    MIN_CONTEXT_LENGTH,
    MIN_QUERY_LENGTH,
    raw_state_backend,
)
from hcu_vllm_das.attention.qwen4_mtp_prefill import (
    in_first_prefill as _in_mtp_first_prefill,
)

# Core's QSA imports its model module. Start with the model, as Core's
# registry does, so both modules finish defining their classes.
qsa = import_module(core_model.Qwen4ExpQSAAttention.__module__)
_E5M2 = "fp8_e5m2"
_E4M3 = "fp8_e4m3"
_FP8_ARCHES = {
    dtype: tuple(arch for arch, fmt in FP8_KV_DTYPE.items() if fmt == dtype)
    for dtype in (_E5M2, _E4M3)
}
# Small decode batches are faster with the Core selector on gfx938.
_BF16_FUSED_MIN_ROWS = 512
logger = logging.getLogger(__name__)


def _supports_fp8_arch(cache_dtype, architecture, quant_config):
    if architecture in _FP8_ARCHES.get(cache_dtype, ()):
        return True
    if (cache_dtype, architecture) != (_E5M2, "gfx938"):
        return False
    from ..quantization.qwen4_channel_int8 import Qwen4ChannelInt8Config

    return isinstance(quant_config, Qwen4ChannelInt8Config)


def _checked_hisparse(value):
    # Resident KV holds one descriptor per page, not an ordinary device
    # cache. Refuse a conflicting configuration before allocation or use.
    if value is not None and not optional_custom_ops_allowed():
        raise ValueError(
            "Qwen4 HiSparse conflicts with VLLM_HCU_USE_CUSTOM_OPS=0. "
            "Remove hcu_qwen4_hisparse and restart the service."
        )
    return value


def _prefill_metadata(layer, main):
    side = layer.indexer._metadata()
    if side is None:
        return None
    raw = side[0]
    if (getattr(raw, "num_actual_tokens", main.num_actual_tokens) != main.num_actual_tokens
            or getattr(raw, "max_query_len", main.max_query_len) != main.max_query_len):
        return None
    return raw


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


class HcuFP8QSAFlashAttentionBackend(qsa.Qwen4ExpQSABackend):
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


def read_fp8(impl, layer, query, key_cache, value_cache, indices, read_table,
             token_to_req, attn_metadata, output, *, kv_cache_dtype, row_offset=0,
             host=None, raw=None):
    """Apply the same FP8 reader policy after each cache owner resolves addresses."""
    vendor = impl._hcu_qsa_reader
    # HiSparse stages the prefill separately. Indexer offsets still refer to
    # the whole batch, while requests and output are local to this span.
    n = query.shape[0]
    total = attn_metadata.num_actual_tokens
    # FP8 storage still needs the dtype-specific reader. Gate only the
    # optional transforms here, after either cache owner resolved addresses.
    optimize = kv_cache_dtype in _FP8_ARCHES and optional_custom_ops_allowed()
    # Only crop when the main cache provides its own bound. Do not
    # specialize a captured decode graph to an indexer's current step.
    max_seq_len = getattr(attn_metadata, "max_seq_len", 0)
    if optimize and 0 < max_seq_len < indices.shape[1]:
        # The native selector packs valid tokens, including the causal
        # tail, before padding. FULL capture uses the model length bound.
        width = (max_seq_len + 15) // 16 * 16
        indices = indices[:, :width]
    attention_query, attention_output = query, output
    kv_heads = key_cache.shape[-2]
    mmac_layout = (
        kv_heads in (1, 2)
        and key_cache.shape[-1] == 256
        and query.shape[1:] == (8 * kv_heads, 256)
    )
    target_mmac = getattr(layer, "is_draft_layer", None) is False and mmac_layout
    prefill_mmac = target_mmac or (
        getattr(layer, "is_draft_layer", None) is True
        and _in_mtp_first_prefill()
        and mmac_layout
    )
    start = 0
    use_mmac = False
    if (
        optimize
        and n >= MIN_QUERY_LENGTH
        and row_offset + n == total
        and getattr(attn_metadata, "max_query_len", 0) >= MIN_QUERY_LENGTH
        and prefill_mmac
    ):
        if raw is None:
            raw = _prefill_metadata(layer, attn_metadata)
        # 0.36 keeps the host-side sequence bound on the raw indexer.
        long_context = (max_seq_len or getattr(raw, "max_seq_len", 0)) >= MIN_CONTEXT_LENGTH
        use_mmac = long_context and raw is not None and n == total and raw.num_prefill_tokens == n
        if long_context and raw is not None and not use_mmac:
            offset = getattr(raw, "_hcu_mixed_prefill_start", None)
            if (
                type(offset) is int
                and raw.num_actual_tokens == total
                and 0 < offset <= total - MIN_QUERY_LENGTH
                and offset >= row_offset
                and not qwen4_graph_dispatch.in_target_full_capture()
                and (not query.is_cuda or not torch.cuda.is_current_stream_capturing())
            ):
                start = offset - row_offset
                use_mmac = True
    if (
        optimize
        and qwen4_graph_dispatch.in_target_full_capture()
        and n == total
        and 1 <= n <= qwen4_graph_dispatch.TARGET_FULL_G12_MAX_TOKENS
        and target_mmac
        and 1 <= getattr(attn_metadata, "max_query_len", 0) <= 4
    ):
        raw = _prefill_metadata(layer, attn_metadata)
        use_mmac = (
            raw is not None
            and getattr(raw, "num_prefill_tokens", None) == 0
            and getattr(raw, "num_decode_tokens", None) == n
        )
    requests = token_to_req[start:n]
    if start:
        vendor(
            attention_query[:start], key_cache, value_cache,
            indices[:start], read_table,
            token_to_req[:start], out=attention_output[:start],
            k_scale=layer._k_scale, v_scale=layer._v_scale,
            kv_cache_dtype=kv_cache_dtype,
        )
        attention_query = attention_query[start:]
        indices = indices[start:]
        if host is not None and host.resident_size:
            # Splitting G12 by request changes the reader's reduction
            # order. Reuse resident pages only for the entire suffix.
            staged = host.prefill_suffix(attn_metadata, raw, start)
            if staged is not None:
                first, (key_cache, value_cache, read_table) = staged
                requests = requests - first
    if use_mmac:
        # The native FP8 MMAC reader takes twelve query heads per
        # KV head. Pad each group separately to preserve the Q-to-KV
        # mapping for TP1 (16 Q / 2 KV) and TP2 (8 Q / 1 KV).
        attention_query = torch.nn.functional.pad(
            attention_query.unflatten(1, (kv_heads, 8)), (0, 0, 0, 4),
        ).flatten(1, 2)
        attention_output = torch.empty_like(attention_query)
    vendor(
        attention_query, key_cache, value_cache, indices,
        read_table, requests, out=attention_output,
        k_scale=layer._k_scale, v_scale=layer._v_scale,
        kv_cache_dtype=kv_cache_dtype,
    )
    if use_mmac:
        output[start:n].unflatten(1, (kv_heads, 8)).copy_(
            attention_output.unflatten(1, (kv_heads, 12))[:, :, :8],
        )
        if (
            n <= qwen4_graph_dispatch.TARGET_FULL_G12_MAX_TOKENS
            and qwen4_graph_dispatch.in_target_full_warmup()
            and query.device.type == "cuda"
            and not getattr(impl, "_hcu_qsa_g12_warmup_logged", False)
            and not torch.cuda.is_current_stream_capturing()
        ):
            qwen4_graph_dispatch.logger.info(
                "Qwen4 G12 warmup vendor receipt layer=%s n=%s heads=%s "
                "side_decode=%s side_prefill=%s scope=%s",
                getattr(layer, "layer_name", None), n, attention_query.shape[1],
                raw.num_decode_tokens, raw.num_prefill_tokens,
                qwen4_graph_dispatch.in_target_full_capture(),
            )
            impl._hcu_qsa_g12_warmup_logged = True


def install():
    attention = qsa.Qwen4ExpQSAAttention
    impl = qsa.Qwen4ExpQSAImpl
    if getattr(attention.__init__, "_hcu_vendor_qsa", False):
        return

    init_attention = attention.__init__
    cache_spec = attention.get_kv_cache_config
    select_tokens = QSAIndexer._select
    update_cache = impl.do_kv_cache_update
    run_attention = impl.forward

    @wraps(init_attention)
    def initialize(self, *, vllm_config, config, layer_id, quant_config=None,
                   reduce_results=True, prefix=""):
        cache = vllm_config.cache_config
        kv_cache_dtype = cache.cache_dtype if cache is not None else None
        options = _checked_hisparse(
            (getattr(vllm_config, "additional_config", None) or {}).get("hcu_qwen4_hisparse")
        )
        official = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None)
        if official is not None and options is not None:
            raise ValueError("Choose either Core HiSparse or the legacy QSA mirror")
        if official is not None and not optional_custom_ops_allowed():
            raise ValueError("HCU QSA HiSparse requires custom ops")
        original_cfg = vllm_config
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
                    f"HCU QSA {kv_cache_dtype} requires one of {fp8_arch}"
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
            # The fused Core preparation stores BF16 rows directly.
            self.use_fused_qsa_prepare = False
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
            and optional_custom_ops_allowed()
            and torch.cuda.is_available()
        ):
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if getattr(device, "gcnArchName", "").split(":")[0] == "gfx938":
                self.indexer._hcu_qsa_large_batch_selector = _load_native_selector()

        if official is not None:
            from . import qwen4_core_hisparse

            qwen4_core_hisparse.bind(self, original_cfg, config)

    @wraps(cache_spec)
    def get_spec(self, vllm_config):
        spec = cache_spec(self, vllm_config)
        if getattr(self, "hisparse_cache", None) is not None:
            from .qwen4_core_hisparse import sparse_spec

            return sparse_spec(self, spec)
        host = _checked_hisparse(getattr(self.impl, "_hcu_hisparse", None))
        if host is None or not host.resident_size:
            return spec
        return replace(spec, spec=host.offload_spec(spec.spec))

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
                or not optional_custom_ops_allowed()
            ):
                return select_tokens(self, query, metadata, out)
            vendor = large_batch_selector
        return vendor(
            query, self.compressed_key_cache.kv_cache, metadata.block_table,
            metadata.token_to_req, metadata.logical_positions, metadata.seq_lens,
            self.token_topk, self.compress_ratio, out=out,
        )

    @wraps(update_cache)
    def update(self, layer, key, value, kv_cache, slot_mapping, *, positions=None):
        if getattr(layer, "hisparse_cache", None) is not None:
            from .qwen4_core_hisparse import write

            return write(layer, key, value, slot_mapping, positions, write_cache)
        return write_cache(self, layer, key, value, kv_cache, slot_mapping, positions=positions)

    def write_cache(self, layer, key, value, kv_cache, slot_mapping, *, positions=None):
        if getattr(self, "_hcu_qsa_reader", None) is None or self.kv_cache_dtype != _E5M2:
            return update_cache(self, layer, key, value, kv_cache, slot_mapping, positions=positions)
        if slot_mapping.numel():
            host = _checked_hisparse(getattr(self, "_hcu_hisparse", None))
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
    def attend(self, layer, query, kv_cache, attn_metadata, output, *, token_to_req):
        if getattr(layer, "hisparse_cache", None) is not None:
            from .qwen4_core_hisparse import attend as run_hisparse

            return run_hisparse(layer, query, attn_metadata, output, token_to_req)
        if getattr(self, "_hcu_qsa_reader", None) is None:
            return run_attention(
                self, layer, query, kv_cache, attn_metadata, output, token_to_req=token_to_req
            )
        host = _checked_hisparse(getattr(self, "_hcu_hisparse", None))
        n = attn_metadata.num_actual_tokens
        output.zero_()
        if n:
            key_cache, value_cache = _cache_views(kv_cache, self.head_size)
            logical_indices = layer.topk_indices_buffer[:n]
            read_table = attn_metadata.block_table
            raw = None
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
                    raw = _prefill_metadata(layer, attn_metadata)
                    key_cache, value_cache, read_table = host.prefill(attn_metadata, indexer=raw)
            read_fp8(
                self, layer, query[:n], key_cache, value_cache, logical_indices,
                read_table, token_to_req, attn_metadata, output[:n],
                kv_cache_dtype=self.kv_cache_dtype, host=host, raw=raw,
            )
        return output

    qwen4_graph_dispatch.install(
        (core_model.Qwen4ExpForConditionalGeneration, core_model.Qwen4ExpForCausalLM),
        attention,
    )
    initialize._hcu_vendor_qsa = True
    attention.__init__ = initialize
    attention.get_kv_cache_config = get_spec
    QSAIndexer._select = select
    impl.do_kv_cache_update = update
    impl.forward = attend
