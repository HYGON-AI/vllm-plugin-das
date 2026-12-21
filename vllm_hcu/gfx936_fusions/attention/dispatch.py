"""Process-scoped dispatch for the qualified gfx936 vLLM inference profile."""
import functools
import hashlib
import json
import os
from pathlib import Path

import torch

from ..aot import BinaryUnavailable
from ..model import eager
from .contracts import text_class

_audit_after = os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER")


def install_hcu_metadata(module):
    build = module.FlashAttentionMetadataBuilder.build
    policy = load_policy()

    @functools.wraps(build)
    def with_geometry(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        meta = build(self, common_prefix_len, common_attn_metadata, *args, **kwargs)
        if meta.use_cascade or meta.max_query_len <= 1 or not isinstance(meta.causal, bool) or not meta.causal:
            return meta
        n = common_attn_metadata.num_reqs
        cu = common_attn_metadata.query_start_loc_cpu
        if cu.device.type != "cpu" or cu.numel() < n + 1 or n > 64:
            return meta
        starts = cu[:n+1].tolist()
        lengths = tuple(b-a for a,b in zip(starts,starts[1:]))
        lead, cell = text_class(lengths, meta.max_query_len)
        if cell is None or starts[0] != 0 or starts[-1] != meta.num_actual_tokens:
            return meta
        upper = common_attn_metadata.seq_lens_cpu_upper_bound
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


@functools.lru_cache(maxsize=1)
def load_policy():
    import flash_attn_2_cuda
    path = Path(__file__).resolve().parents[1] / "policy" / "attention.json"
    policy = json.loads(path.read_text())
    with open(flash_attn_2_cuda.__file__, "rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != policy["backend_sha256"]:
            raise RuntimeError("FlashAttention binary differs from microbench backend")
    return policy["cells"]


@functools.lru_cache(maxsize=2)
def audit_stream(pid):
    folder = os.environ.get("VLLM_HCU_GFX936_ATTN_AUDIT")
    if not folder:
        return None
    Path(folder).mkdir(parents=True,exist_ok=True)
    return (Path(folder)/f"routes-{pid}.tsv").open("a",buffering=1)


def record(cell,name,count):
    global _audit_after
    if _audit_after:
        if not os.path.exists(_audit_after):
            return
        _audit_after = None
    stream = audit_stream(os.getpid())
    if stream is not None:
        stream.write(f"{cell}\t{name}\t{count}\n")


def try_prefill(policy, impl, layer, query, key, value, output, meta, window):
    """Run a qualified full batch before Split-PD, or leave it to the backend."""
    from vllm_hcu.v1.attention.backends import fa_utils

    geometry = getattr(meta, "_gfx936_attention_geometry", None)
    if (geometry is None or torch.compiler.is_compiling() or not eager(query)
            or fa_utils._flash_attn_layout() != "bhsd"
            or impl.supports_quant_query_input or impl.scale != 0.0625
            or impl.alibi_slopes is not None or impl.logits_soft_cap or impl.sinks is not None
            or meta.scheduler_metadata is not None or meta.causal is not True
            or meta.use_cascade or (window is not None and tuple(window) != (-1, -1))
            or getattr(layer, "_k_scale_float", None) != 1.0
            or getattr(layer, "_v_scale_float", None) != 1.0
            or layer._k_scale.numel() != 1 or layer._v_scale.numel() != 1):
        return False

    lengths, lead, cell, bounds, exact, cu, lens = geometry
    # update_block_table may replace the full table for a different layer.
    table = meta.block_table
    count, batch = meta.num_actual_tokens, len(lengths)
    max_q, max_k = meta.max_query_len, meta.max_seq_len
    # A sliced or rebased batch cannot reuse the parent's CPU geometry.
    if (cu is not meta.query_start_loc or lens is not meta.seq_lens
            or max_q != max(lengths)
            or count != sum(lengths) or max_k > 40960
            or (count == max_q * batch and max_q <= 8)
            or table is None or table.ndim != 2 or table.size(0) != batch
            or table.size(1) * 64 < max_k
            or lens is None or lens.numel() != batch or cu.numel() != batch + 1
            or not cu.is_contiguous() or not lens.is_contiguous()
            or any(t.dtype != torch.int32 or t.device != query.device for t in (cu, lens, table))):
        return False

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
    pages = None
    if lead or use_grouped:
        pages = fa_utils.prepare_native_pa_pages(k, v, params["block_table"])
        if pages is None:
            # Decide before _pack, prefix PA or any other write to the output.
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
    except BinaryUnavailable:
        record(cell, "installed", count)
        return False
    record(cell, name, count)
    return True
