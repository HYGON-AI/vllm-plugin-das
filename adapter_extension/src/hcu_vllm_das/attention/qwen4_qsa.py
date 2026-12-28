# SPDX-License-Identifier: Apache-2.0
"""HCU FlashAttention providers for v0.33 AMD Qwen4Exp QSA."""

import logging
import os
import sys
import warnings
from copy import copy
from functools import lru_cache, partial, wraps
from inspect import signature
from importlib import import_module
from types import ModuleType

import torch
from vllm.models.qwen4_exp.amd import model as core_model
from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer

from hcu_vllm_das.attention import qwen4_graph_dispatch
from hcu_vllm_das.environment import qwen4_optional_ops_enabled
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
logger = logging.getLogger("vllm.hcu_das_qwen4_qsa")
_QSA_PREPARE_FACTOR = "VLLM_HCU_QSA_E5M2_PREPARE_ENABLED"


def _uses_e5m2_prepare():
    return _load_e5m2_fused_prepare() is not None


def _resolve_e5m2_prepare():
    # Core traces two different opaque ops. The non-fused op does not carry
    # qkv, so loading its cached graph with a fused indexer is invalid.
    from vllm import envs

    prepare = _load_e5m2_fused_prepare()
    owner = envs.environment_variables.setdefault(_QSA_PREPARE_FACTOR, _uses_e5m2_prepare)
    if owner is not _uses_e5m2_prepare:
        raise RuntimeError("QSA prepare compile factor already has another owner")
    return prepare


@lru_cache(maxsize=1)
def _load_e5m2_fused_prepare():
    mode = os.getenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    if not qwen4_optional_ops_enabled() or mode == "0":
        return None
    kernel_dir = os.getenv("VLLM_HCU_QSA_PREPARE_DIR")
    if not kernel_dir:
        # Resolve the Python wrapper and native op before any cache writes.
        try:
            package = import_module("flash_attn")
            extension = import_module("flash_attn.flash_attn_interface").flash_attn_cuda
        except (ImportError, OSError, AttributeError) as exc:
            logger.warning("Falling back to guarded unfused QSA: %s", exc)
            return None
        from hcu_adapter._base import Missing

        prepare = vars(package).get("qsa_prepare_fp8_func")
        # A lazy stub may fabricate a callable for an absent native symbol.
        native = getattr(extension, "__dict__", {}).get("qsa_prepare_fp8")
        if any(isinstance(fn, Missing) or not callable(fn) for fn in (prepare, native)):
            logger.warning(
                "FlashAttention lacks the FP8 QSA prepare API. "
                "Falling back to guarded unfused QSA."
            )
            return None
        required = {"use_logical_rope_positions", "rope_valid"}
        if not required.issubset(signature(prepare).parameters):
            raise RuntimeError(
                "Qwen4 FP8 QSA requires a FlashAttention wheel with "
                "use_logical_rope_positions and rope_valid"
            )
        logger.info("Qwen4Exp QSA enabled FlashAttention qsa_prepare_fp8_func with RoPE checks")
        return prepare
    if os.path.isdir(kernel_dir) and kernel_dir not in sys.path:
        sys.path.insert(0, kernel_dir)
    try:
        from qsa_prepare_fp8_e5m2 import qsa_prepare_fp8_e5m2
    except Exception as exc:
        logger.warning("Qwen4Exp QSA failed to load qsa_prepare_fp8_e5m2: %s", exc)
        return None
    logger.info("Qwen4Exp QSA enabled single-launch qsa_prepare_fp8_e5m2")
    return qsa_prepare_fp8_e5m2


def _text_only(model_config, speculative_config=None):
    # MTP constructs a text-only draft config even for a multimodal target.
    # Its shifted positions need not match the target's logical token indices.
    if model_config is getattr(speculative_config, "draft_model_config", None):
        return False
    # A 1-D decode can follow a multi-axis prefix, including after PD transfer.
    mm = getattr(model_config, "multimodal_config", None)
    return (
        getattr(model_config, "is_multimodal_model", None) is False
        or getattr(mm, "language_model_only", False)
    )


def _text_rope_positions(positions, logical_positions, slot_mapping):
    # Runner V2 can supply three identical axes even in language-only mode.
    # Validate every live axis before using logical group positions.
    padding = (logical_positions < 0) | (slot_mapping < 0)
    torch._assert_async(
        (padding | (positions == logical_positions)).all(),
        "Qwen4 QSA requires zero-based text positions",
    )
    return positions[0] if positions.ndim == 2 else positions


def _checked_history_table(raw, slots, ratio, num_blocks):
    # A completed group needs the ring only when its first key precedes
    # this request's chunk. Whole groups and graph padding can use block 0.
    table = raw.block_table[:, :1]
    if not slots.numel():
        return table
    starts = raw.query_start_loc
    if starts.numel() < 2 or table.shape[0] < starts.numel() - 1 or not table.shape[1]:
        raise ValueError("Qwen4 QSA requires a history block entry per request")
    req = raw.token_to_req.long()
    safe = req.clamp(0, starts.numel() - 2)
    rows = torch.arange(slots.numel(), device=slots.device)
    offset = rows - starts[safe]
    block = table[safe, 0]
    valid = (
        (req == safe) & (offset >= 0) & (rows < starts[safe + 1])
        & (raw.logical_positions >= ratio - 1)
    )
    needs_history = offset < ratio - 1
    has_history = (block > 0) & (block < num_blocks)
    torch._assert_async(
        ((slots < 0) | (valid & (~needs_history | has_history))).all(),
        "Qwen4 QSA invalid compression row or missing history block",
    )
    # Core masks negative IDs but treats the reserved null page as readable.
    return table.masked_fill(table == 0, -1)


def _update_and_compress(self, token_k, positions, raw_metadata, compressed_metadata):
    """Use Core's logical-position compressor only for verified text history."""
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        qsa_compress_groups_with_ratio,
        qsa_store_cache_rows,
    )
    from vllm.models.qwen4_exp.common.qsa_cache import canonical_qsa_rope_positions

    raw = raw_metadata
    slots = compressed_metadata.slot_mapping
    keys = self.raw_key_cache.key_cache
    rope = self.raw_key_cache.rope_position_cache
    token_k = token_k[:raw.num_actual_tokens]
    positions = positions[..., :raw.num_actual_tokens]
    text = getattr(self, "_hcu_unfused_text_only", False)
    if text:
        # Graph warmup can have nonnegative logical positions but no writes.
        # A full group can also write a compressed key without a ring slot.
        active_slots = torch.maximum(raw.slot_mapping, slots)
        positions = _text_rope_positions(positions, raw.logical_positions, active_slots)
    position_rows = canonical_qsa_rope_positions(positions).to(device=keys.device)
    table = _checked_history_table(raw, slots, self.compress_ratio, keys.shape[0])
    pooled, first = qsa_compress_groups_with_ratio(
        token_k, position_rows, keys, table, raw.token_to_req, raw.query_start_loc,
        raw.logical_positions, slots, self.compress_ratio, None if text else rope,
    )
    # Reject corrupt cached axes before Core indexes cos_sin_cache. Never
    # substitute a logical position for a multi-axis prefix or an MTP draft.
    limit = self.rotary_emb.cos_sin_cache.shape[0]
    valid = (first >= 0) & (first < limit)
    torch._assert_async(valid.all(), "Qwen4 QSA invalid compressed RoPE position")
    normalized = self.normalize_compressed_keys(pooled, first.masked_fill(~valid, 0))
    qsa_store_cache_rows(self.compressed_key_cache.kv_cache, slots, normalized)
    qsa_store_cache_rows(keys, raw.slot_mapping, token_k)
    if rope is not None:
        qsa_store_cache_rows(rope, raw.slot_mapping, position_rows)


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


def _prefix_selector(selector, cache):
    # Unordered top-k can choose different tied blocks when replaying a
    # cached suffix. Stabilize both the initial fill and subsequent hits.
    if cache.cache_dtype != _E5M2 or not getattr(cache, "enable_prefix_caching", False):
        return selector
    try:
        supported = "deterministic" in signature(selector).parameters
    except (TypeError, ValueError):
        supported = False
    if not supported:
        warnings.warn(
            "FlashAttention lacks deterministic QSA selection; repeated "
            "prefix hits may produce different outputs.",
            RuntimeWarning,
            stacklevel=2,
        )
        return selector
    return partial(selector, deterministic=True)


def _cache_views(kv_cache, head_size):
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


def _unchunk_decode_enabled(stable):
    # Read once per layer. Do not override explicit non-stable chunk sizes.
    mode = os.getenv("VLLM_HCU_QSA_DECODE_UNCHUNK", "off")
    return (
        not stable
        and mode == "normal"
        and not os.getenv("DAS_QWEN4_G8_READER")
        and "VLLM_HCU_QSA_ATTN_CHUNK_ROWS" not in os.environ
        and qwen4_optional_ops_enabled()
    )


def _can_unchunk_decode(layer, metadata, query, key_cache, indices, stable):
    # This branch only replaces a previously sliced E5M2 vendor call.
    # Four rows per request are the TP1 DMTP k=3 decode layout.
    n = query.shape[0]
    if (
        stable
        or not 40 < n <= 128
        or n % 4
        or getattr(metadata, "max_query_len", None) != 4
        or query.shape[1:] != (16, 256)
        or query.dtype != torch.bfloat16
        or key_cache.shape[1:] != (2144, 2, 256)
        or key_cache.dtype != torch.uint8
        or indices.shape != (n, 2051)
    ):
        return False

    # A short query alone cannot distinguish decode from a mixed batch.
    # Only use CPU-side metadata available before HIP graph capture.
    from vllm.forward_context import is_forward_context_available

    lookup = getattr(getattr(layer, "indexer", None), "_metadata", None)
    if lookup is None or not is_forward_context_available():
        return False
    try:
        side = lookup()
    except KeyError:
        return False
    if not side or len(side) != 2:
        return False
    # Core may count a one-token prompt plus placeholder drafts as decode.
    # The MRV2 graph admission guard excludes those batches from FULL replay.
    if not (
        qwen4_graph_dispatch.in_target_full_capture()
        or getattr(side[0], "_hcu_qsa_decode_only", False)
    ):
        return False
    return all(
        getattr(m, "num_actual_tokens", None) == n
        and getattr(m, "num_decode_tokens", None) == n
        and getattr(m, "num_prefill_tokens", None) == 0
        and getattr(m, "num_prefills", None) == 0
        and getattr(m, "decode_query_len", None) == 4
        for m in side
    )


def install():
    attention = qsa.Qwen4ExpQSAAttention
    impl = qsa.Qwen4ExpQSAFlashAttentionImpl
    if getattr(attention.__init__, "_hcu_vendor_qsa", False):
        return

    init_attention = attention.__init__
    select_tokens = QSAIndexer._select
    fused_prepare_core = QSAIndexer._fused_prepare
    update_cache = impl.do_kv_cache_update
    run_attention = impl.forward_qsa

    @wraps(init_attention)
    def initialize(self, *, vllm_config, config, layer_id, quant_config=None,
                   reduce_results=True, prefix=""):
        cache = vllm_config.cache_config
        kv_cache_dtype = cache.cache_dtype if cache is not None else None
        fp8_arch = _FP8_ARCHES.get(kv_cache_dtype)
        stable = False
        if fp8_arch is not None and os.environ.get("VLLM_HCU_QWEN4_STABLE_PREFIX") == "1":
            from ..qwen4_stable_prefix import eligible

            stable = eligible(vllm_config)
        if fp8_arch is not None:
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if device.gcnArchName.split(":")[0] != fp8_arch:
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
        self.indexer._hcu_unfused_text_only = _text_only(
            getattr(vllm_config, "model_config", None),
            getattr(vllm_config, "speculative_config", None),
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
            self.impl._hcu_unchunk_decode = (
                kv_cache_dtype == _E5M2 and _unchunk_decode_enabled(stable)
            )
            if self.impl._hcu_unchunk_decode:
                qwen4_graph_dispatch.install_decode_phase()
            g8_path = os.getenv("DAS_QWEN4_G8_READER")
            if g8_path and not stable and kv_cache_dtype == _E5M2:
                from . import qwen4_g8_reader

                self.impl._hcu_g8_reader = qwen4_g8_reader.load(g8_path)
            self.indexer._hcu_qsa_selector = select
            if stable:
                self.indexer._hcu_qsa_selector = _prefix_selector(select, cache)
                self.indexer._hcu_stable_prefix = True
                self.impl._stable_prefix = True
            self.indexer.raw_key_cache.get_attn_backend = raw_state_backend
            e5m2_fused_prepare = (
                _resolve_e5m2_prepare()
                if kv_cache_dtype == _E5M2 and getattr(self, "use_fused_qsa_prepare", False)
                else None
            )
            if e5m2_fused_prepare is not None:
                self.indexer._hcu_e5m2_fused_prepare = e5m2_fused_prepare
                if not os.getenv("VLLM_HCU_QSA_PREPARE_DIR"):
                    self.indexer._hcu_qsa_text_only = self.indexer._hcu_unfused_text_only
                    if layer_id == 0 or "mtp" in prefix:
                        logger.info(
                            "Qwen4 QSA %s use_logical_rope_positions=%s",
                            prefix, self.indexer._hcu_qsa_text_only,
                        )
                self.use_fused_qsa_prepare = True
            else:
                # The fused Core preparation stores BF16 rows directly.
                self.use_fused_qsa_prepare = False
        elif (
            cache is not None
            and cache.cache_dtype in ("auto", "bfloat16")
            and torch.cuda.is_available()
        ):
            device = torch.cuda.get_device_properties(torch.cuda.current_device())
            if getattr(device, "gcnArchName", "").split(":")[0] == "gfx938":
                self.indexer._hcu_qsa_large_batch_selector = _load_native_selector()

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
        text_only = getattr(self, "_hcu_qsa_text_only", None)
        rope_args = {}
        if text_only is not None:
            if text_only:
                positions = _text_rope_positions(
                    positions, raw_metadata.logical_positions, slot_mapping[:num_tokens]
                )
            # Reset on every graph replay without synchronizing with the host.
            rope_args = dict(
                use_logical_rope_positions=text_only,
                rope_valid=torch.ones((), dtype=torch.int32, device=positions.device),
            )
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
            **rope_args,
        )
        if rope_args:
            torch._assert_async(
                rope_args["rope_valid"],
                "Qwen4 QSA rejected invalid or estimated RoPE coordinates",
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
        capturing = (
            qwen4_graph_dispatch.in_target_full_capture()
            or (query.is_cuda and torch.cuda.is_current_stream_capturing())
        )
        max_seq_len = None
        if not capturing:
            raw_max = getattr(metadata, "max_seq_len", None)
            if type(raw_max) is int and raw_max > 0:
                max_seq_len = raw_max
        kwargs = {"out": out}
        if max_seq_len is not None:
            kwargs["max_seq_len"] = max_seq_len
        return vendor(
            query, self.compressed_key_cache.kv_cache, metadata.block_table,
            metadata.token_to_req, metadata.logical_positions, metadata.seq_lens,
            self.token_topk, self.compress_ratio, **kwargs,
        )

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
            logical_indices = layer.topk_indices_buffer[:n]
            max_seq_len = attn_metadata.max_seq_len
            if self.kv_cache_dtype in _FP8_ARCHES and 0 < max_seq_len < logical_indices.shape[1]:
                # The native selector packs valid tokens, including the causal
                # tail, before padding. FULL capture uses the model length bound.
                width = (max_seq_len + 15) // 16 * 16
                logical_indices = logical_indices[:, :width]
            attention_query, attention_output = query[:n], output[:n]
            start = 0
            use_mmac = False
            stable = getattr(self, "_stable_prefix", False)
            pad_g12 = not stable and os.getenv("VLLM_HCU_QSA_PAD_G12", "0") == "1"
            if (
                pad_g12
                and self.kv_cache_dtype in _FP8_ARCHES
                and n >= 512
                and max_seq_len >= 2048
                and attn_metadata.max_query_len >= 512
                and query.shape[1:] == (8, 256)
                and key_cache.shape[-2:] == (1, 256)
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
                pad_g12
                and qwen4_graph_dispatch.in_target_full_capture()
                and self.kv_cache_dtype in _FP8_ARCHES
                and 1 <= n <= qwen4_graph_dispatch.TARGET_FULL_G12_MAX_TOKENS
                and query.shape[1:] == (8, 256)
                and key_cache.shape[-2:] == (1, 256)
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
                    logical_indices[:start], attn_metadata.block_table,
                    token_to_req[:start], out=attention_output[:start],
                    k_scale=layer._k_scale, v_scale=layer._v_scale,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
                attention_query = attention_query[start:]
                logical_indices = logical_indices[start:]
            if use_mmac:
                # The native FP8 MMAC reader takes twelve query heads per
                # KV head. Each query head's attention is independent.
                attention_query = torch.nn.functional.pad(attention_query, (0, 0, 0, 4))
                attention_output = torch.empty_like(attention_query)
            chunk_rows = 64 if stable else int(os.getenv("VLLM_HCU_QSA_ATTN_CHUNK_ROWS", "40"))
            attn_n = attention_query.shape[0]
            g8 = getattr(self, "_hcu_g8_reader", None)
            if g8 is not None and not use_mmac and not start:
                from .qwen4_g8_reader import dispatch

                if dispatch(
                    g8, attention_query, key_cache, value_cache, logical_indices,
                    attn_metadata.block_table, token_to_req[:n], attention_output,
                    layer._k_scale, layer._v_scale, getattr(attn_metadata, "max_query_len", None),
                ):
                    return output
            if (
                not use_mmac
                and self.kv_cache_dtype == _E5M2
                and chunk_rows > 0
                and chunk_rows < attn_n
                and (stable or (attn_n <= 128 and getattr(attn_metadata, "max_query_len", 999) <= 16))
                and not (
                    getattr(self, "_hcu_unchunk_decode", False)
                    and not start
                    and g8 is None
                    and chunk_rows == 40
                    and _can_unchunk_decode(
                        layer, attn_metadata, attention_query, key_cache, logical_indices, stable
                    )
                )
            ):
                t2r_slice = token_to_req[start:n]
                for off in range(0, attn_n, chunk_rows):
                    end = min(off + chunk_rows, attn_n)
                    vendor(
                        attention_query[off:end],
                        key_cache,
                        value_cache,
                        logical_indices[off:end],
                        attn_metadata.block_table,
                        t2r_slice[off:end],
                        out=attention_output[off:end],
                        k_scale=layer._k_scale,
                        v_scale=layer._v_scale,
                        kv_cache_dtype=self.kv_cache_dtype,
                    )
            else:
                vendor(
                    attention_query, key_cache, value_cache, logical_indices,
                    attn_metadata.block_table, token_to_req[start:n], out=attention_output,
                    k_scale=layer._k_scale, v_scale=layer._v_scale,
                    kv_cache_dtype=self.kv_cache_dtype,
                )
            if use_mmac:
                output[start:n].copy_(attention_output[:, :8])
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
    QSAIndexer._update_and_compress = _update_and_compress
    QSAIndexer._fused_prepare = fused_prepare
    QSAIndexer._select = select
    impl.do_kv_cache_update = update
    impl.forward_qsa = attend
