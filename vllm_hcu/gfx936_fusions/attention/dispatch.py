"""Process-scoped dispatch for the qualified gfx936 vLLM inference profile."""
import contextvars
import functools
import hashlib
import json
import os
from pathlib import Path

import torch

from ..aot import BinaryUnavailable
from .contracts import text_class

_active = contextvars.ContextVar("gfx936_attention_step", default=None)
_audit_after = os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER")


def install_hcu_metadata(module):
    build = module.FlashAttentionMetadataBuilder.build
    forward = module.FlashAttentionImpl.forward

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
        meta._gfx936_attention_geometry = (lengths,lead,cell,bounds,meta.query_start_loc,no_speculation)
        return meta

    @functools.wraps(forward)
    def with_layer(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        step = getattr(attn_metadata, "_gfx936_attention_geometry", None)
        if step is None or getattr(layer, "_k_scale_float", None) != 1. or getattr(layer, "_v_scale_float", None) != 1.:
            return forward(self,layer,query,key,value,kv_cache,attn_metadata,*args,**kwargs)
        token = _active.set(step)
        try:
            return forward(self,layer,query,key,value,kv_cache,attn_metadata,*args,**kwargs)
        finally:
            _active.reset(token)

    module.FlashAttentionMetadataBuilder.build = with_geometry
    module.FlashAttentionImpl.forward = with_layer


@functools.lru_cache(maxsize=1)
def load_policy():
    import flash_attn_2_cuda
    path = Path(__file__).resolve().parents[1] / "policy" / "attention.json"
    policy = json.loads(path.read_text())
    with open(flash_attn_2_cuda.__file__, "rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest() != policy["backend_sha256"]:
            raise RuntimeError("FlashAttention binary differs from microbench backend")
    return policy["cells"]


@functools.lru_cache(maxsize=4)
def is_gfx936(device):
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.split(":")[0] == "gfx936"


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


def common_flags(p):
    window = p.get("window_size")
    return ((window is None or tuple(window)==(-1,-1))
            and not any(p.get(key) for key in ("dropout_p","softcap","num_splits",
                                                "return_attn_probs","return_softmax_lse"))
            and all(p.get(key) is None for key in ("alibi_slopes","q_v","s_aux","cp_tot_seqused_k",
                                                   "scheduler_metadata"))
            and p.get("cp_world_size",1)==1 and p.get("cp_rank",0)==0)


def select(p,policy):
    q,k,v = (p[n] for n in ("q","k","v"))
    cu = p["cu_seqlens_q"]
    maxq = p["max_seqlen_q"]
    if (not common_flags(p) or q.ndim != 3 or q.dtype!=torch.bfloat16 or
            not q.is_cuda or not is_gfx936(q.device) or cu is None or cu.dtype!=torch.int32 or
            not cu.is_contiguous() or cu.device!=q.device or k.device!=q.device or v.device!=q.device or
            not all(t.stride(-1)==1 for t in (q,k,v))):
        return None
    step = _active.get()
    if step is None or p.get("layout")!="bhsd" or q.shape[1:]!=(16,256):
        return None
    lengths,lead,cell,bounds,meta_cu,exact_bounds = step
    b = len(lengths)
    table, lens, out = p.get("block_table"),p.get("seqused_k"),p.get("out")
    if (cu is not meta_cu or maxq!=max(lengths) or sum(lengths)!=q.size(0)
            or not p["causal"] or p.get("q_descale") is not None or p.get("cu_seqlens_k") is not None
            or p.get("softmax_scale")!=0.0625 or k.ndim!=4 or k.shape[1:]!=(2,64,256)
            or k.dtype!=torch.float8_e5m2 or k.dtype!=v.dtype or k.shape!=v.shape
            or k.stride()[1:]!=(16384,256,1) or v.stride()[1:]!=(16384,256,1)
            or table is None or table.dtype!=torch.int32 or table.stride(1)!=1 or table.size(0)!=b
            or lens is None or lens.dtype!=torch.int32 or lens.device!=q.device
            or lens.numel()!=b or not lens.is_contiguous() or table.device!=q.device
            or out is None or out.dtype!=q.dtype or out.device!=q.device or out.shape!=q.shape or not out.is_contiguous()
            or not q.is_contiguous() or p["max_seqlen_k"]>40960
            or any(p.get(n) is not None and p[n].numel()!=1 for n in ("k_descale","v_descale"))):
        return None
    if q.size(0)==maxq*b and maxq<=8:
        # The deployed backend already dispatches this uniform MTP geometry to PA.
        return None
    config=policy.get(cell)
    if config is None:
        return None
    name=config["name"]
    if name.startswith("compact_"):
        from .compact_prefill import compact
        cap=sum(bounds) if bounds is not None else (b-lead)*p["max_seqlen_k"]
        maxk=max(bounds) if bounds else p["max_seqlen_k"]
        fixed=config.get("fixed",False)
        if not 0<cap<=262144 or (fixed and (not exact_bounds or bounds is None or len(bounds)!=1)):
            return None
        return cell,name,lambda:compact(p,lead,config["rows"],cap,maxk,fixed)
    if name.startswith("grouped_"):
        from .grouped_rows import grouped
        return cell,name,lambda:grouped(p,lead,lengths,config["width"])
    return None


def wrap(original):
    import inspect
    signature=inspect.signature(original)
    policy=load_policy()

    @functools.wraps(original)
    def dispatched(*args,**kwargs):
        if (kwargs.get("max_seqlen_q",0)<=1 or torch.is_grad_enabled()
                or torch.cuda.is_current_stream_capturing()):
            return original(*args,**kwargs)
        call=signature.bind(*args,**kwargs)
        call.apply_defaults()
        choice=select(call.arguments,policy)
        q = call.arguments["q"]
        if choice is not None:
            cell, name, launch = choice
            try:
                result = launch()
            except BinaryUnavailable:
                pass
            else:
                record(cell, name, q.size(0))
                return result
        if q.ndim == 3 and tuple(q.shape[1:]) in ((16, 72), (16, 256)):
            step = _active.get()
            cell = step[2] if step is not None and q.size(-1) == 256 else f"d{q.size(-1)}"
            record(cell, "installed", q.size(0))
        return original(*args, **kwargs)

    return dispatched
