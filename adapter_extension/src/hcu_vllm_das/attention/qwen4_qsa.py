# SPDX-License-Identifier: Apache-2.0
"""HCU FlashAttention providers for v0.33 AMD Qwen4Exp QSA."""

from copy import copy
from functools import lru_cache, wraps
from importlib import import_module
import inspect
import logging
from types import ModuleType

import torch
from vllm.models.qwen4_exp.amd import model as core_model
from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer

from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
from hcu_adapter.extensions import ExtensionCommitError
from hcu_vllm_das.environment import qsa_selector_policy

# Core's QSA imports its model module. Start with the model, as Core's
# registry does, so both modules finish defining their classes.
qsa = import_module(core_model.Qwen4ExpQSAAttention.__module__)
_E5M2 = "fp8_e5m2"
_E4M3 = "fp8_e4m3"
_FP8_ARCHES = {_E5M2: "gfx936", _E4M3: "gfx938"}
# Small decode batches are faster with the Core selector on gfx938.
_BF16_FUSED_MIN_ROWS = 512
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_vendor_selector():
    from flash_attn import qsa_paged_select_tokens_func
    from flash_attn.flash_attn_interface import flash_attn_cuda

    if not callable(getattr(flash_attn_cuda, "qsa_paged_select_tokens", None)):
        raise RuntimeError("FlashAttention wheel lacks the native QSA selector")
    inspect.signature(qsa_paged_select_tokens_func).bind(
        *([None] * 6), token_topk=2048, compress_ratio=4, max_seq_len=None, out=None,
    )
    return qsa_paged_select_tokens_func


@lru_cache(maxsize=1)
def _load_fp8_reader():
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from flash_attn.flash_attn_interface import flash_attn_cuda

    if not callable(getattr(flash_attn_cuda, "sparse_gqa_paged_attention_fp8", None)):
        raise RuntimeError("FlashAttention wheel lacks the native QSA FP8 reader")
    inspect.signature(sparse_gqa_paged_attn_fp8_func).bind(
        *([None] * 6), out=None, k_scale=None, v_scale=None, kv_cache_dtype=_E5M2,
    )
    return sparse_gqa_paged_attn_fp8_func


@lru_cache(maxsize=1)
def _load_vendor_qsa():
    select, read = _load_vendor_selector(), _load_fp8_reader()
    logger.info("Qwen4Exp QSA selected FlashAttention E5M2 and fused token selection")
    return select, read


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


def _order_core_indices(indices, out=None):
    # Core's TopK order is unspecified. The native FP8 reader reduces in
    # that order, so canonicalize the selected multiset before consumption.
    # Keep duplicates and move only the -1 padding to the end of each row.
    padding = torch.iinfo(indices.dtype).max
    ordered = indices.masked_fill(indices < 0, padding).sort(dim=-1).values
    ordered.masked_fill_(ordered == padding, -1)
    if out is not None:
        out.copy_(ordered)
        return out
    return ordered


def install():
    attention = qsa.Qwen4ExpQSAAttention
    impl = qsa.Qwen4ExpQSAFlashAttentionImpl
    policy = qsa_selector_policy()
    if getattr(attention.__init__, "_hcu_vendor_qsa", False):
        health = getattr(attention.__init__, "_hcu_qsa_health", None)
        if not callable(health):
            raise RuntimeError("QSA has an older or foreign provider; restart the process")
        health()
        return health

    init_attention = attention.__init__
    select_tokens = QSAIndexer._select
    update_cache = impl.do_kv_cache_update
    run_attention = impl.forward_qsa

    @wraps(init_attention)
    def initialize(self, *, vllm_config, config, layer_id, quant_config=None,
                   reduce_results=True, prefix=""):
        cache = vllm_config.cache_config
        kv_cache_dtype = cache.cache_dtype if cache is not None else None
        fp8_arch = _FP8_ARCHES.get(kv_cache_dtype)
        use_selector = policy == "fused" or (policy == "auto" and fp8_arch is not None)
        if use_selector and kv_cache_dtype not in ("auto", "bfloat16", *_FP8_ARCHES):
            raise NotImplementedError("Fused QSA selection requires BF16/FP8 KV")
        if fp8_arch is not None or use_selector:
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            arch = device.gcnArchName.split(":")[0]
            if fp8_arch is not None and arch != fp8_arch:
                raise NotImplementedError(f"HCU QSA {kv_cache_dtype} is validated on {fp8_arch}")
            if fp8_arch is None and arch not in {"gfx936", "gfx938"}:
                raise NotImplementedError("HCU fused QSA requires gfx936/gfx938")
        if fp8_arch is not None:
            if use_selector:
                select, read = _load_vendor_qsa()
            else:
                read = _load_fp8_reader()
            # Give the released constructor its accepted BF16 view. Its side
            # caches keep the Core layout, and the shared config keeps the requested dtype.
            vllm_config = copy(vllm_config)
            vllm_config.cache_config = copy(cache)
            vllm_config.cache_config.cache_dtype = "auto"
        elif use_selector:
            select = _load_vendor_selector()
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
            self.indexer._hcu_qsa_order_core_indices = not use_selector
            # The fused Core preparation stores BF16 rows directly.
            self.use_fused_qsa_prepare = False
        elif (
            policy == "auto" and cache is not None
            and cache.cache_dtype in ("auto", "bfloat16")
            and torch.cuda.is_available()
        ):
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if getattr(device, "gcnArchName", "").split(":")[0] == "gfx938":
                self.indexer._hcu_qsa_large_batch_selector = _load_native_selector()
        if use_selector:
            self.indexer._hcu_qsa_selector = select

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
                indices = select_tokens(self, query, metadata, out)
                if getattr(self, "_hcu_qsa_order_core_indices", False):
                    return _order_core_indices(indices, out)
                return indices
            vendor = large_batch_selector
        if out is not None and (
            out.device != query.device or out.dtype != torch.int32
            or out.shape != (query.shape[0], self.token_topk + self.compress_ratio - 1)
        ):
            raise ValueError("QSA selection out must be same-device int32 [M, K+C-1]")
        direct_out = out if out is not None and out.is_contiguous() else None
        indices = vendor(
            query, self.compressed_key_cache.kv_cache, metadata.block_table,
            metadata.token_to_req, metadata.logical_positions, metadata.seq_lens,
            self.token_topk, self.compress_ratio, max_seq_len=None, out=direct_out,
        )
        if out is not None:
            if indices is not out:
                out.copy_(indices)
            return out
        return indices

    @wraps(update_cache)
    def update(self, layer, key, value, kv_cache, slot_mapping):
        if getattr(self, "_hcu_qsa_reader", None) is None or self.kv_cache_dtype != _E5M2:
            return update_cache(self, layer, key, value, kv_cache, slot_mapping)
        if slot_mapping.numel():
            key_cache, value_cache = _cache_views(kv_cache, self.head_size)
            reshape_and_cache_e5m2(
                key, value, key_cache, value_cache, slot_mapping,
                layer._k_scale, layer._v_scale,
            )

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
            vendor(
                query[:n], key_cache, value_cache, layer.topk_indices_buffer[:n],
                attn_metadata.block_table, token_to_req[:n], out=output[:n],
                k_scale=layer._k_scale, v_scale=layer._v_scale,
                kv_cache_dtype=self.kv_cache_dtype,
            )
        return output

    def health():
        if (qsa_selector_policy() != policy
                or core_model.Qwen4ExpQSAAttention is not attention
                or attention.__init__ is not initialize
                or QSAIndexer._select is not select
                or impl.do_kv_cache_update is not update
                or impl.forward_qsa is not attend):
            raise ExtensionCommitError("QSA selector policy or owner changed; restart")

    initialize._hcu_vendor_qsa = True
    initialize._hcu_qsa_health = health
    try:
        attention.__init__ = initialize
        QSAIndexer._select = select
        impl.do_kv_cache_update = update
        impl.forward_qsa = attend
    except BaseException as error:
        raise ExtensionCommitError("QSA publication failed; restart") from error
    return health
