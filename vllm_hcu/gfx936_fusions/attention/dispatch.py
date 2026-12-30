"""Process-scoped dispatch for the qualified gfx936 vLLM inference profile."""
import functools
import json
import logging
import os
from pathlib import Path

import torch

from vllm_hcu.patch.import_coordinator import OptionalPatchUnavailable
from vllm_hcu.platforms import envs as henvs

from .._hash import sha256_file
from ..aot import BinaryUnavailable
from ..model import _Audit, eager

_POLICY_PATH = Path(__file__).resolve().parents[1] / "policy" / "attention.json"


def _text_class(lengths, max_q):
    """Return the number of leading singleton queries and the tuning cell."""
    b = len(lengths)
    if not b or min(lengths) < 1 or max(lengths) != max_q or max_q <= 1:
        return 0, None
    lead = next((i for i, length in enumerate(lengths) if length != 1), b)
    if not lead:
        return lead, "prompt_single" if b == 1 else "prompt_batch"
    cohort = "one" if b - lead == 1 else "few" if lead * 2 >= b else "many"
    size = "short" if max_q <= 64 else "medium" if max_q <= 2048 else "long"
    return lead, f"extend_{cohort}_{size}"


def install_hcu_metadata(module):
    # Verify the backend before touching either of its dispatch entry points.
    policy = load_policy()
    build = module.FlashAttentionMetadataBuilder.build

    @functools.wraps(build)
    def with_geometry(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        meta = build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        if not henvs.optional_custom_op_enabled():
            return meta
        if meta.use_cascade or meta.max_query_len <= 1 or not isinstance(meta.causal, bool) or not meta.causal:
            return meta
        n = common_attn_metadata.num_reqs
        cu = common_attn_metadata.query_start_loc_cpu
        if cu.device.type != "cpu" or cu.numel() < n + 1 or n > 64:
            return meta
        starts = cu[:n+1].tolist()
        lengths = tuple(b-a for a,b in zip(starts,starts[1:]))
        lead, cell = _text_class(lengths, meta.max_query_len)
        if cell is None or starts[0] != 0 or starts[-1] != meta.num_actual_tokens:
            return meta
        upper = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
        bounds = None
        if upper is not None and upper.device.type == "cpu" and upper.numel() >= n:
            bounds = upper[lead:n].tolist()
            if any(k < q for k,q in zip(bounds,lengths[lead:])):
                return meta
        # CPU sequence lengths are upper bounds for asynchronous speculative
        # decode. Only the fixed-length FA call requires an exact KV length.
        engine = getattr(self, "vllm_config", None)
        no_speculation = getattr(engine, "speculative_config", True) is None
        meta._gfx936_attention_geometry = (
            lengths, lead, cell, bounds, no_speculation,
            meta.query_start_loc, meta.seq_lens,
        )
        return meta

    module.FlashAttentionMetadataBuilder.build = with_geometry
    module._gfx936_prefill = functools.partial(try_prefill, policy)


@functools.cache
def _warn_unavailable():
    logging.getLogger(__name__).warning(
        "Skipping gfx936 prefill: FlashAttention binary could not be verified "
        "against the measured backend. Keeping native attention."
    )


def load_policy():
    import flash_attn_2_cuda

    policy = json.loads(_POLICY_PATH.read_text())
    binary = getattr(flash_attn_2_cuda, "__file__", None)
    digest = None
    if binary:
        try:
            digest = sha256_file(binary)
        except OSError:
            pass
    if digest is None or digest != policy["backend_sha256"]:
        _warn_unavailable()
        raise OptionalPatchUnavailable("Unverified FlashAttention binary for gfx936 prefill")
    return policy["cells"]


@functools.lru_cache(maxsize=1)
def _route_audit(pid):
    # Forked workers must open their own streams.
    return _Audit("VLLM_HCU_GFX936_ATTN_AUDIT", "routes")


def record(cell, name, count):
    _route_audit(os.getpid()).observe(cell, name, count)


def try_prefill(policy, impl, layer, query, key, value, output, meta, window):
    """Run a qualified full batch before Split-PD, or leave it to the backend."""
    if torch.compiler.is_compiling() or not henvs.optional_custom_op_enabled():
        return False
    # A neighboring decode can switch the same prompt from varlen to fixed
    # or grouped attention. Keep the backend's batch-invariant path intact.
    if impl.batch_invariant_enabled:
        return False

    from vllm_hcu.v1.attention.backends import fa_utils

    geometry = getattr(meta, "_gfx936_attention_geometry", None)
    if (geometry is None or not eager(query)
            or fa_utils._flash_attn_layout() != "bhsd"
            or impl.supports_quant_query_input or impl.scale != 0.0625
            or impl.alibi_slopes is not None or impl.logits_soft_cap or impl.sinks is not None
            or meta.scheduler_metadata is not None or meta.causal is not True
            or meta.use_cascade or (window is not None and tuple(window) != (-1, -1))
            or not all(type(scale) in (int, float) and scale == 1.0 for scale in (
                getattr(layer, "_k_scale_float", None), getattr(layer, "_v_scale_float", None)
            ))
            or layer._k_scale.numel() != 1 or layer._v_scale.numel() != 1):
        return False

    lengths, lead, cell, bounds, exact, cu, lens = geometry
    # update_block_table may replace the full table for a different layer.
    table = meta.block_table
    count, batch = meta.num_actual_tokens, len(lengths)
    max_q, max_k = meta.max_query_len, meta.max_seq_len
    # A sliced or rebased batch cannot reuse the parent's CPU geometry.
    if (cu is not meta.query_start_loc or lens is not meta.seq_lens
            or getattr(meta, "split_num_reqs", 0) not in (0, batch)
            or max_q != max(lengths)
            or count != sum(lengths) or max_k > 40960
            or (count == max_q * batch and max_q <= 8)
            or table is None or table.ndim != 2 or table.size(0) < batch
            or table.size(1) * 64 < max_k
            or lens is None or lens.ndim != 1 or cu.ndim != 1
            or lens.numel() != table.size(0) or cu.numel() != lens.numel() + 1
            or not cu.is_contiguous() or not lens.is_contiguous()
            or any(t.dtype != torch.int32 or t.device != query.device for t in (cu, lens, table))):
        return False

    # A graph buffer can contain extra rows. Trim only after confirming the
    # original tensors and aligned capacities, without changing shared metadata.
    if table.size(0) > batch:
        cu, lens, table = cu[:batch + 1], lens[:batch], table[:batch]
    q, out = query[:count], output[:count]
    if (q.shape != (count, 16, 256) or out.shape != q.shape or out.dtype != q.dtype
            or out.device != q.device or not q.is_contiguous() or not out.is_contiguous()
            or key.ndim != 4 or key.shape != value.shape or key.shape[1:] != (64, 2, 256)
            or key.dtype != torch.float8_e5m2 or value.dtype != key.dtype
            or key.device != q.device or value.device != q.device):
        return False
    k, v = key.transpose(1, 2), value.transpose(1, 2)
    if k.stride()[1:] != (16384, 256, 1) or v.stride()[1:] != (16384, 256, 1):
        return False

    config = policy.get(cell)
    if config is None:
        record(cell, "installed", count)
        return False
    name = config["name"]
    use_grouped = name.startswith("grouped_")
    if not use_grouped:
        if not name.startswith("compact_"):
            return False
        capacity = sum(bounds) if bounds is not None else (batch - lead) * max_k
        max_suffix = max(bounds) if bounds else max_k
        fixed = config.get("fixed", False)
        if (not 0 < capacity <= 262144
                or (fixed and (not exact or not bounds or len(bounds) != 1))):
            return False

    # Packing reads logical IDs with the original cache strides. Native PA
    # needs dense virtual pages and remapped IDs, including the decode prefix.
    params = dict(
        q=q, k=k, v=v, out=out, cu_seqlens_q=cu, seqused_k=lens,
        block_table=table if table.stride(1) == 1 else table.contiguous(),
        max_seqlen_q=max_q, max_seqlen_k=max_k, causal=True,
        layout="bhsd", softmax_scale=impl.scale,
        k_descale=layer._k_scale.reshape(1), v_descale=layer._v_scale.reshape(1),
    )
    # Mixed batches still need PA. Pure prompts can retain varlen attention
    # with the 64-bit source packer when the binary cannot address the cache.
    pa_table = params["block_table"] if lead or use_grouped else None
    pages = fa_utils.prepare_native_pa_pages(k, v, pa_table)
    # A singleton need not be first, and speculative decode can have more
    # than one query. Keep the old fallback for either mixed layout.
    if pages is None and (pa_table is not None or not exact or 1 in lengths
                          or getattr(meta, "num_decodes", 0)):
        fa_utils._run_stride_aware_paged_attention(params)
        record(cell, "stride_aware", count)
        return True
    try:
        if use_grouped:
            from .grouped_rows import grouped

            grouped(params, lead, lengths, config["width"], pages)
        else:
            from .compact_prefill import compact

            compact(params, lead, config["rows"], capacity, max_suffix, fixed, pages)
            if pages is None:
                name = "compact_64bit"
    except BinaryUnavailable:
        record(cell, "installed", count)
        return False
    record(cell, name, count)
    return True
