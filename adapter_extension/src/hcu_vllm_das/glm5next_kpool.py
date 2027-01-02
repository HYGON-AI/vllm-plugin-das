# SPDX-License-Identifier: Apache-2.0
"""Use Core's pooled GLM indexer on HCU without advertising CDNA support."""
from copy import copy
from dataclasses import replace
from functools import partial
from inspect import Parameter, signature, unwrap
from types import FunctionType, SimpleNamespace

import torch
from vllm.models.glm5next.amd import sparse_indexer as native
from vllm.platforms import current_platform
from vllm.logger import init_logger

from .environment import optional_custom_ops_allowed
from .moe.int8_experts import _device_architecture

logger = init_logger(__name__)


def _supports_packed_kpool(cfg):
    # Adapter checks this registered capability after validating the reader
    # layout. Never call the reader from this predicate.
    return (
        cfg is not None and current_platform.device_name == "hcu"
        and optional_custom_ops_allowed()
        and getattr(cfg, "kv_transfer_config", None) is None
        and getattr(cfg.parallel_config, "nnodes", 1) == 1
        and not native.rocm_aiter_ops.is_enabled()
        and cfg.kernel_config.sparse_indexer_topk_backend in ("auto", "torch", "per_row")
    )


def _eligible(cfg):
    if not _supports_packed_kpool(cfg):
        return False

    # Match the reader's packed NoPE ABI. Older Adapters qualify a narrower
    # set of devices and TP sizes, so let them decide without widening it.
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk

    supports = getattr(dtk, "supports_packed_nope", None)
    if supports is not None:
        return supports(cfg)
    legacy = getattr(dtk, "supports_glm5next_packed_nope", None)
    return legacy is not None and legacy(cfg, _device_architecture())


def use_packed_breakable(cfg):
    """Reuse Core's breakable default only for the packed Kpool reader."""
    from vllm.config import CompilationMode
    from vllm.config.utils import is_runtime_default
    from vllm.config.vllm import OPTIMIZATION_LEVEL_TO_CONFIG

    model = cfg.model_config
    if (not getattr(getattr(model, "hf_text_config", None), "index_kpool_compress", False)
            or model.enforce_eager):
        return False
    # Do not run the legacy Adapter's device probe during engine configuration.
    from hcu_adapter.kernels import vllm_sparse_flashmla_dtk as dtk
    if not hasattr(dtk, "supports_packed_nope"):
        return False
    cc = cfg.compilation_config
    # Core resolves breakable graphs before applying the optimization level.
    # A copied configuration may already carry the result of that decision.
    if not is_runtime_default(cc.mode) and not (
        cc.mode == CompilationMode.NONE and cc.use_breakable_cudagraph
    ):
        return False
    mode = cc.cudagraph_mode
    if is_runtime_default(mode):
        defaults = OPTIMIZATION_LEVEL_TO_CONFIG[cfg.optimization_level]
        mode = defaults["compilation_config"]["cudagraph_mode"]
    return mode.requires_piecewise_compilation() and _eligible(cfg)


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
            *, tail, tail_slots, writer=None):
    # A completion can be the first token of ANY request in a mixed batch.
    # Match both owner and ring offset; missing lanes come from that request's
    # previous prefill, before Core seeds the tail for the next step.
    ring = tail.shape[2]
    if kpool <= 0 or ring < kpool or ring % kpool or tail_slots.shape != slot_mapping.shape:
        raise ValueError("GLM5Next Kpool requires whole pools in each tail and matching slots")
    lane = torch.arange(kpool, device=k.device)
    row = torch.arange(k.shape[0], device=k.device)[:, None] + lane - (kpool - 1)
    index = row.clamp_min(0)
    # MTP reserves multiple pools per physical block. Gather only the pool
    # containing this token, including after a wrap or draft rejection.
    slots = tail_slots.clamp_min(0).long()
    block = slots[:, None] // ring
    pool_slots = (slots - slots % kpool)[:, None] + lane
    offsets = pool_slots % ring
    local = (row >= 0) & (tail_slots[index] == pool_slots)
    keys = torch.where(local[..., None], k[index], tail[block, 0, offsets])
    gates = torch.where(local[..., None], gate_score[index], tail[block, 1, offsets])
    if writer is None:
        writer = native.kpool_ops.kpool_compress_and_write_cache
    writer(
        kv_cache, keys, gates, ape, slot_mapping.long(), pool_size=kpool,
        head_dim=head_dim, write_mask=(slot_mapping >= 0) & (tail_slots >= 0),
        round_scale=round_scale, write_cache=True, return_compressed=False,
    )


def _core_owns_shuffle():
    """0.36 routes both page sizes via the public paged MQA dispatcher."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    kernel = getattr(ops, "_fp8_paged_mqa_logits_decode_kernel", None)
    try:
        # A partially patched DTK Core must still fail the legacy ABI checks.
        if ("SHUFFLE_CACHE" in signature(getattr(kernel, "fn", kernel)).parameters
                or "cache_layout" in signature(ops.rocm_fp8_paged_mqa_logits_triton).parameters):
            return False
        return ("shuffled" in signature(ops.fp8_paged_mqa_logits_torch).parameters
                and "cache_layout" in signature(ops.rocm_fp8_paged_mqa_logits).parameters
                and all(ops.indexer_k_cache_is_shuffled(page) for page in (32, 64)))
    except (AttributeError, TypeError, ValueError):
        return False


def _require_shuffle_decode():
    if _core_owns_shuffle():
        return
    # Upstream 0.33 and DTK expose the same kernel name. The 32-pool
    # launcher and native 64-pool dispatch must both understand tiled KV.
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    kernel = getattr(ops, "_fp8_paged_mqa_logits_decode_kernel", None)
    dispatch = getattr(ops, "rocm_fp8_paged_mqa_logits_triton", None)
    for fn, key in ((getattr(kernel, "fn", kernel), "SHUFFLE_CACHE"), (dispatch, "cache_layout")):
        try:
            param = signature(fn).parameters.get(key)
        except (TypeError, ValueError):
            param = None
        if param is None or param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise RuntimeError(
                "GLM5Next Kpool requires DTK Core with SHUFFLE_CACHE and cache_layout "
                f"(tested on 3e7a4fe4); missing explicit {key} support"
            )


def _paged32(q, cache, weights, lengths, tables, schedule, max_model_len):
    # Core's public launcher fixes BLOCK_KV=64. A 32-pool page instead
    # reaches its row-major Torch fallback, but Kpool writes 16x16 SHUFFLE.
    # Reuse the same Core kernel with one tile per physical page. No host
    # reads of sequence lengths, reshuffling or whole-cache conversions.
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as ops

    batch, steps, heads, dim = q.shape
    page = cache.shape[1]
    if (page, heads, dim) != (32, 32, 128) or cache.dtype != torch.uint8:
        raise ValueError("Unexpected GLM5Next SHUFFLE decode geometry")
    rows = batch * steps
    flat = cache.view(cache.shape[0], page * (dim + 4))
    keys = flat.view(ops.FP8_DTYPE)
    scales = flat.view(torch.float32)
    lens = lengths.reshape(-1).contiguous()
    (out,) = ops.current_workspace_manager().get_simultaneous(
        ((rows, max_model_len), torch.float32),
    )
    splits = max(1, min(ops._decode_cu_count(), native.cdiv(max_model_len, page), 1024 // rows))
    ops._fp8_paged_mqa_logits_decode_kernel[(rows, splits)](
        q, keys, scales, weights, lens, tables, out,
        q.stride(0), q.stride(1), q.stride(2), weights.stride(0),
        keys.stride(0), scales.stride(0), page * dim // 4,
        tables.stride(0), out.stride(0), tables.shape[1], max_model_len,
        NUM_HEADS=heads, HEAD_SIZE=dim, BLOCK_SIZE=page, BLOCK_KV=page,
        N_SPLITS=splits, NEXT_N=steps, CTX_PER_ROW=steps == 1 or lens.numel() != batch,
        SHUFFLE_CACHE=True, num_warps=4, num_stages=2,
    )
    return out


def _bind_paged_logits(run, scorer):
    # Core imports the scorer *inside* the decode branch. Scope the binding
    # to this callable; never replace a process-wide module or import hook.
    module = "vllm.v1.attention.ops.rocm_aiter_mla_sparse"
    names = ("rocm_fp8_paged_mqa_logits",)
    if module not in run.__code__.co_names or names not in run.__code__.co_consts:
        raise RuntimeError("GLM5Next Core decode import changed")
    original = run.__builtins__["__import__"]

    def resolve(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name == module and fromlist == names:
            return SimpleNamespace(rocm_fp8_paged_mqa_logits=scorer)
        return original(name, globals, locals, fromlist, level)

    namespace = dict(run.__globals__, __builtins__=dict(run.__builtins__, __import__=resolve))
    bound = FunctionType(run.__code__, namespace, run.__name__, run.__defaults__, run.__closure__)
    bound.__kwdefaults__ = run.__kwdefaults__
    return bound


def _bind_metadata(run, k_cache_prefix, q_quant, tail_kv_cache, tail_prefix, *, normal_writer=None):
    """Isolate per-call tail and decode metadata for both cache layouts."""
    from hcu_adapter.infra.native_namespace import bind_native

    context = native.get_forward_context()
    metadata = context.attn_metadata
    prefix = native._resolve_layer_name(k_cache_prefix)
    meta = metadata[prefix] if isinstance(metadata, dict) else None
    changes, bindings = {}, {}
    if meta is not None and meta.num_prefills:
        tail_meta = metadata[native._resolve_layer_name(tail_prefix)]
        if tail_kv_cache is None:
            raise ValueError("GLM5Next KPool prefill requires a request tail cache")
        if normal_writer is None:
            prefill = meta.prefill
            budget = native.envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024**2
            chunks = [tile for chunk in prefill.chunks
                      for tile in _tiles(chunk, q_quant.shape[1], budget)]
            changes["prefill"] = replace(prefill, chunks=chunks)
        slots = tail_meta.slot_mapping[meta.num_decode_tokens:meta.slot_mapping.shape[0]]
        bindings["_kpool_compress_insert"] = partial(
            _insert, tail=tail_kv_cache, tail_slots=slots, writer=normal_writer)
    # Core passes the same lengths to paged logits and TopK. Neither kernel
    # takes a row stride, so normalize once, including mixed prefill/decode.
    if meta is not None and meta.num_decodes and not meta.decode.seq_lens.is_contiguous():
        changes["decode"] = replace(meta.decode, seq_lens=meta.decode.seq_lens.contiguous())
    if changes:
        private = copy(context)
        private.attn_metadata = metadata.copy()
        private.attn_metadata[prefix] = replace(meta, **changes)
        bindings["get_forward_context"] = lambda: private
    if bindings:
        run = bind_native(run, bindings)
    return run, meta


@native.eager_break_during_capture
def _pooled(hidden_states, k_cache_prefix, kv_cache, q_quant, *args,
            tail_kv_cache, tail_prefix, topk_backend):
    # Keep Core's graph break around the entire operation, including metadata
    # reads on replay. Do not mutate shared forward metadata or Core globals.
    run, meta = _bind_metadata(
        unwrap(native.sparse_attn_indexer_kpool), k_cache_prefix, q_quant, tail_kv_cache, tail_prefix)
    if meta is not None and meta.num_decodes:
        page = kv_cache.shape[1]
        if page not in (32, 64):
            raise ValueError(f"Unsupported GLM5Next Kpool decode page: {page} pools")
        tile32 = page == 32 and not _core_owns_shuffle()
        if tile32:
            run = _bind_paged_logits(run, _paged32)
        elif q_quant.is_cuda and _core_owns_shuffle():
            # Upstream 0.36 SHUFFLE fallback reads lengths on the host.
            from .glm5next_paged_logits import shuffled_logits
            run = _bind_paged_logits(run, shuffled_logits)
        logger.info_once("HCU GLM5Next Kpool decode: %d pools/page, SHUFFLE, %s",
                                page, "DTK tile32" if tile32 else "device logits")
    return run(hidden_states, k_cache_prefix, kv_cache, q_quant, *args,
               tail_kv_cache, tail_prefix, topk_backend)


class HcuGlm5NextKpool(native.SparseAttnIndexerKpool):
    supports_packed_kpool = staticmethod(_supports_packed_kpool)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .glm_pd_profile import pd_role
        self._pd_forward = None
        if (pd_role(native.get_current_vllm_config_or_none()) and _device_architecture() == "gfx938"
                and optional_custom_ops_allowed()):
            import os
            if (os.getenv("VLLM_HCU_INDEXER_KCACHE_LAYOUT") != "normal"
                    or self.use_fp4_cache or self.head_dim != 128):
                raise ValueError("GLM P/D requires NORMAL FP8 KPool with D128")
            from .glm_pd_kpool import forward
            self._pd_forward = forward
        self._hcu_kpool = _eligible(native.get_current_vllm_config_or_none())
        if self._hcu_kpool:
            if (self.tail_cache is None or self.use_fp4_cache or self.skip_k_cache_insert
                    or self.quant_block_size != 128 or self.head_dim != 128
                    or self.topk_tokens != 2048 or self.scale_fmt != "ue8m0"):
                raise ValueError("Packed D512 requires FP8 KPool with tail cache, D128 and top-k 2048")
            _require_shuffle_decode()
            logger.info_once("HCU %s GLM5Next using Core FP8 Kpool indexer", _device_architecture())

    def forward_hip(self, hidden_states, q_quant, k, weights, *, gate_score=None,
                    compress_ape=None, index_kpool=1, positions=None):
        if getattr(self, "_pd_forward", None) is not None and index_kpool == 4:
            return self._pd_forward(self, hidden_states, q_quant, k, weights,
                                    gate_score, compress_ape, index_kpool, positions)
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
