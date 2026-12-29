# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx946 Qwen 27B short-query FP8 Triton attention. No device-to-host reads."""

import logging
import os
from functools import lru_cache
from itertools import groupby, pairwise

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=128)
def _record(kind, batch, length, rows):
    logging.getLogger("vllm.hcu.shaobo_qwen35").info(
        "Q27 FP8 segment %s bs=%d max_q=%d tokens=%d module=%s",
        kind,
        batch,
        length,
        rows,
        __file__,
    )


def mixed_plan(starts, total, max_q):
    """Split only contiguous runs, keeping fragment queries with the context."""
    if not 16 < max_q <= 4096 or not 0 < total <= 16384:
        return ()
    if not 3 <= len(starts) <= 65 or starts[0] != 0 or starts[-1] != total:
        return ()
    lens = [b - a for a, b in pairwise(starts)]
    if min(lens) < 1 or max(lens) != max_q:
        return ()
    # Isolated 4-token prompt tails are left on the long path.
    groups = []
    lo = 0
    for short, run in groupby(lens, key=lambda n: n == 4):
        count = sum(1 for _ in run)
        if short and count >= 4:
            groups.append((lo, lo + count))
        lo += count
    if len(groups) != 1:
        return ()
    a, b = groups[0]
    if a and b != len(lens):
        return ()
    mid = a or b
    return (
        (0, mid, 0, starts[mid], max(lens[:mid])),
        (mid, len(lens), starts[mid], total, max(lens[mid:])),
    )


def mode_for(config):
    mode = os.getenv("VLLM_HCU_Q27_FP8_SEGMENT", "")
    if (
        mode not in ("1", "mixed", "hybrid")
        or os.getenv("VLLM_HCU_SHAOBO_QWEN35_FP8") != "1"
        or os.getenv("VLLM_HCU_SHAOBO_QWEN35_TUNED") != "1"
    ):
        return ""
    from vllm_hcu.model_executor.layers.shaobo_qwen35.binding import _eligible

    if not _eligible(config):
        return ""
    text = config.model_config.hf_text_config
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (
        props.gcnArchName.split(":")[0] != "gfx946"
        or props.multi_processor_count != 96
        or getattr(text, "intermediate_size", None) != 17408
        or getattr(text, "head_dim", None) != 256
        or getattr(text, "num_key_value_heads", None) != 4
    ):
        return ""
    return mode


# (batch, maximum query length) -> (rows, KV tile, warps, stages, partitions)
CONFIG = {
    (16, 1): (16, 64, 1, 1, 8),
    (28, 1): (16, 64, 1, 1, 4),
    (32, 1): (16, 64, 1, 1, 4),
    (40, 1): (16, 64, 1, 1, 2),
    (64, 1): (16, 64, 1, 1, 2),
    (16, 4): (32, 64, 2, 1, 16),
    (24, 4): (32, 64, 2, 1, 8),
    (32, 4): (32, 64, 2, 1, 8),
    (48, 4): (32, 64, 2, 1, 4),
    (64, 4): (32, 32, 1, 2, 8),
}


def prepare(mode, starts, batch, tokens, max_q):
    if mode not in ("mixed", "hybrid") or max_q <= 16 or starts.device.type != "cpu":
        return ()
    if torch.cuda.is_current_stream_capturing():
        return ()
    return mixed_plan(starts[: batch + 1].tolist(), tokens, max_q)


@lru_cache(maxsize=1)
def _native_vendor():
    try:
        import flash_attn_2_cuda as ext
        from flash_attn import flash_attn_varlen_func
    except (ImportError, OSError):
        return None
    if not all(
        callable(getattr(ext, name, None))
        for name in ("fp8_prefix_prefill_varlen_fwd", "fp8_prefix_decode_varlen_fwd")
    ):
        return None
    return flash_attn_varlen_func


def _native_inputs(a):
    """Opt in to the validated native PA ABI only after all layout checks."""
    if os.getenv("VLLM_HCU_Q27_FP8_NATIVE") != "1":
        return None
    vendor = _native_vendor()
    if vendor is None:
        return None
    from .fa_utils import _page_view

    k, rk = _page_view(a["k"].transpose(1, 2))
    v, rv = _page_view(a["v"].transpose(1, 2))
    if rk != 2 or rv != rk:
        return None
    # Match run_paged_attention's signed byte limit on the dense virtual
    # views. Check before remapping or launching either half of a hybrid
    # batch. The live page IDs can change on each graph replay.
    span = max(k.numel() * k.element_size(), v.numel() * v.element_size())
    if span > torch.iinfo(torch.int32).max:
        _record(
            "kv-span-fallback",
            a["seqused_k"].numel(),
            a["max_seqlen_q"],
            a["q"].shape[0],
        )
        return None
    from vllm_hcu.model_executor.layers.shaobo_qwen35.scope import remap_pages

    pages, reused = remap_pages(a["block_table"])
    if reused:
        _record(
            "reused-pages", a["seqused_k"].numel(), a["max_seqlen_q"], a["q"].shape[0]
        )
    return vendor, k, v, pages


def _other_shapes(fallback, a, args):
    native = _native_inputs(a)
    if native is None:
        return fallback(**a)
    return _run_native(a, args, native)


def _run_native(a, args, native):
    vendor, k, v, pages = native
    q = a["q"]
    length = a["max_seqlen_q"]
    seq = a["seqused_k"]
    vendor(
        q=q,
        k=k,
        v=v,
        out=a["out"],
        layout="bhsd",
        cu_seqlens_q=a["cu_seqlens_q"],
        seqused_k=seq,
        block_table=pages,
        max_seqlen_q=length,
        max_seqlen_k=a["max_seqlen_k"],
        softmax_scale=a["softmax_scale"],
        causal=True,
        is_bf16_output=True,
        q_descale=args["q_descale"],
        k_descale=args["k_descale"],
        v_descale=args["v_descale"],
    )
    _record("native", seq.numel(), length, q.shape[0])
    return a["out"]


def invoke(mode, plan, fallback, **a):
    q, k, v, out = (a[x] for x in ("q", "k", "v", "out"))
    from vllm_hcu.model_executor.layers.shaobo_qwen35.scope import active

    if not active(q):
        return fallback(**a)
    fp8 = torch.float8_e4m3fn
    if (
        mode not in ("1", "mixed", "hybrid")
        or q.dtype != fp8
        or q.shape[1:] != (24, 256)
        or k.dtype != fp8
        or v.dtype != fp8
        or v.shape != k.shape
        or k.shape[1:] != (128, 4, 256)
        or k.stride()[1:] != (256, 32768, 1)
        or k.stride() != v.stride()
        or k.stride(0) != 262144
        or out.dtype != torch.bfloat16
        or out.shape != q.shape
        or not out.is_contiguous()
        or a["causal"] is not True
        or a.get("softcap")
        or a.get("alibi_slopes") is not None
        or a.get("window_size") not in (None, (-1, -1), (-1, 0), [-1, -1], [-1, 0])
        or a.get("s_aux") is not None
        or a.get("scheduler_metadata") is not None
        or a.get("block_table") is None
    ):
        return fallback(**a)
    if plan and torch.cuda.is_current_stream_capturing():
        plan = ()
    args = a.copy()
    for name in ("q_descale", "k_descale", "v_descale"):
        s = a.get(name)
        if (
            s is None
            or not s.numel()
            or s.dtype != torch.float32
            or any(n > 1 and st != 0 for n, st in zip(s.shape, s.stride()))
        ):
            return fallback(**a)
        args[name] = s.as_strided((1,), (1,))

    table, seq, cu = a["block_table"], a["seqused_k"], a["cu_seqlens_q"]
    b = seq.numel()
    if (
        not q.is_cuda
        or not q.is_contiguous()
        or a.get("softmax_scale") != 0.0625
        or not 1 <= b <= 64
        or table.ndim != 2
        or table.shape[0] != b
        or table.stride(1) != 1
        or cu.shape != (b + 1,)
        or seq.shape != (b,)
        or not seq.is_contiguous()
        or not cu.is_contiguous()
        or any(x.dtype != torch.int32 for x in (cu, seq, table))
        or any(
            x.device != q.device
            for x in (
                k,
                v,
                cu,
                seq,
                out,
                table,
                args["q_descale"],
                args["k_descale"],
                args["v_descale"],
            )
        )
    ):
        return fallback(**a)
    length = a["max_seqlen_q"]
    _record("dispatch", b, length, q.shape[0])
    rows = q.shape[0]
    if not plan:
        cfg = CONFIG.get((b, length))
        if cfg is None or rows != b * length:
            return _other_shapes(fallback, a, args)
        launch(
            q,
            k,
            v,
            out,
            table,
            seq,
            cu,
            args["q_descale"],
            args["k_descale"],
            args["v_descale"],
            b,
            cfg,
        )
        _record("short", b, length, rows)
        return out
    if mode not in ("mixed", "hybrid") or plan[-1][1] != b or plan[-1][3] != rows:
        return fallback(**a)
    short = next((j - i for i, j, start, end, mx in plan if mx == 4), 0)
    cfg = CONFIG.get((short, 4))
    if cfg is None:
        return _other_shapes(fallback, a, args)
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned.segment import (
        launch as context,
    )

    if mode == "hybrid":
        native = _native_inputs(a)
        if native is None:
            return fallback(**a)
        vendor, nk, nv, pages = native
    for i, j, start, end, mx in plan:
        offsets = cu[i : j + 1]
        if start:
            offsets = offsets - start
        if mx == 4:
            launch(
                q[start:end],
                k,
                v,
                out[start:end],
                table[i:j],
                seq[i:j],
                offsets,
                args["q_descale"],
                args["k_descale"],
                args["v_descale"],
                j - i,
                cfg,
            )
        elif mode == "hybrid":
            # Use the original KV upper bound, never read sequence lengths back.
            sub = dict(
                a,
                q=q[start:end],
                out=out[start:end],
                cu_seqlens_q=offsets,
                seqused_k=seq[i:j],
                max_seqlen_q=mx,
                block_table=table[i:j],
            )
            _run_native(sub, args, (vendor, nk, nv, pages[i:j]))
        else:
            dq = (q[start:end].float() * args["q_descale"]).to(torch.bfloat16)
            context(
                dq,
                k,
                v,
                out[start:end],
                table[i:j],
                seq[i:j],
                offsets,
                args["k_descale"],
                args["v_descale"],
                j - i,
                (128, 32, 4, 1, 1),
            )
    _record(mode, b, length, rows)
    return out


@triton.jit
def q27_fp8_short(
    Q,
    K,
    V,
    O,
    Table,
    Len,
    CU,
    QS,
    KS,
    VS,
    Part,
    Max,
    Sum,
    N: tl.constexpr,
    M: tl.constexpr,
    PS: tl.constexpr,
    Pitch: tl.constexpr,
    BM: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    NS: tl.constexpr,
):
    b = tl.program_id(0)
    base = tl.load(CU + b)
    ql = tl.load(CU + b + 1) - base
    seq = tl.load(Len + b)
    if ql <= 0:
        return
    h = tl.program_id(1)
    seg = tl.program_id(2)
    r = tl.arange(0, BM)
    row = r // 6
    valid = (row < ql) & (r < 6 * BQ)
    d = tl.arange(0, 256)
    i = (base + row) * 24 + h * 6 + r % 6
    q = tl.load(Q + i[:, None] * 256 + d[None, :], valid[:, None], 0.0)
    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, 256), tl.float32)
    ks = tl.load(QS) * tl.load(KS)
    vs = tl.load(VS)
    end = tl.minimum(seq, seq - ql + BQ)
    total = tl.cdiv(end, BT)
    width = tl.cdiv(total, NS)
    for j in range(seg * width, tl.minimum(total, (seg + 1) * width)):
        page = tl.load(Table + b * PS + (j * BT) // 128).to(tl.int64)
        t = tl.arange(0, BT) + j * BT
        off = page * Pitch + h * 32768 + (t % 128) * 256
        kk = tl.load(K + off[:, None] + d[None, :], (t < seq)[:, None], 0.0)
        vv = tl.load(V + off[:, None] + d[None, :], (t < seq)[:, None], 0.0)
        a = tl.dot(q, tl.trans(kk)) * (0.0625 * ks)
        a = tl.where(t[None, :] <= seq - ql + row[:, None], a, -float("inf"))
        mx = tl.maximum(m, tl.max(a, 1))
        safe = tl.where(mx == -float("inf"), 0.0, mx)
        p = tl.exp2((a - safe[:, None]) * 1.44269504)
        c = tl.exp2((m - safe) * 1.44269504)
        acc = tl.dot(p.to(tl.float8e4nv), vv, acc * c[:, None])
        l = l * c + tl.sum(p, 1)
        m = mx
    if NS == 1:
        tl.store(
            O + i[:, None] * 256 + d[None, :],
            (acc * vs) / l[:, None],
            mask=valid[:, None],
        )
    else:
        slot = seg * M * 24 + i
        tl.store(Max + slot, m, valid)
        tl.store(Sum + slot, l, valid)
        tl.store(Part + slot[:, None] * 256 + d[None, :], acc * vs, mask=valid[:, None])


@triton.jit
def q27_fp8_reduce(
    O, Part, Max, Sum, CU, N: tl.constexpr, M: tl.constexpr, NS: tl.constexpr
):
    i = tl.program_id(0)
    if i >= tl.load(CU + N) * 24:
        return
    seg = tl.arange(0, NS)
    d = tl.arange(0, 256)
    slot = seg * M * 24 + i
    mx = tl.load(Max + slot)
    w = tl.exp(mx - tl.max(mx, 0))
    denom = tl.sum(w * tl.load(Sum + slot), 0)
    s = tl.load(Part + slot[:, None] * 256 + d[None, :])
    tl.store(O + i * 256 + d, tl.sum(s * w[:, None], 0) / denom)


def launch(q, k, v, out, table, seq, cu, qs, ks, vs, n, cfg):
    bm, tile, warps, stages, ns = cfg
    m = q.shape[0]
    bq = bm // 6
    if ns > 1:
        tmp = torch.empty((ns, m, 24, 256), device=q.device, dtype=torch.float32)
        mx = torch.empty((ns, m, 24), device=q.device, dtype=torch.float32)
        sm = torch.empty_like(mx)
    else:
        tmp = mx = sm = None
    kernel = q27_fp8_short[(n, 4, ns)](
        q,
        k,
        v,
        out,
        table,
        seq,
        cu,
        qs,
        ks,
        vs,
        tmp,
        mx,
        sm,
        n,
        m,
        table.stride(0),
        k.stride(0),
        bm,
        tile,
        bq,
        ns,
        num_warps=warps,
        num_stages=stages,
    )
    if ns > 1:
        q27_fp8_reduce[(m * 24,)](
            out, tmp, mx, sm, cu, n, m, ns, num_warps=1 if ns <= 8 else 4
        )
    return kernel
