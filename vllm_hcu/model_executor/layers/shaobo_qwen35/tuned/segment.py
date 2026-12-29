# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""gfx946 GQA on 128-token pages. KV segments are merged in FP32."""

import torch
import triton
import triton.language as tl
from vllm.v1.attention.ops.triton_attention_helpers import resolve_seq_and_query_len


@triton.jit
def q27_seg(
    Q,
    K,
    V,
    O,
    Table,
    Len,
    CU,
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
    b, j0, base, ql, seq = resolve_seq_and_query_len(CU, Len, tl.program_id(0), N, BQ)
    if j0 * BQ >= ql:
        return
    h = tl.program_id(1)
    seg = tl.program_id(2)
    r = tl.arange(0, BM)
    row = j0 * BQ + r // 6
    valid = (row < ql) & (r < 6 * BQ)
    d = tl.arange(0, 256)
    i = (base + row) * 24 + h * 6 + r % 6
    q = tl.load(Q + i[:, None] * 256 + d[None, :], valid[:, None], 0.0)
    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, 256), tl.float32)
    ks = tl.load(KS)
    vs = tl.load(VS)
    end = tl.minimum(seq, seq - ql + (j0 + 1) * BQ)
    total = tl.cdiv(end, BT)
    width = tl.cdiv(total, NS)
    for j in range(seg * width, tl.minimum(total, (seg + 1) * width)):
        page = tl.load(Table + b * PS + (j * BT) // 128).to(tl.int64)
        t = tl.arange(0, BT) + j * BT
        off = page * Pitch + h * 32768 + (t % 128) * 256
        kk = tl.load(K + off[:, None] + d[None, :], (t < seq)[:, None], 0.0)
        vv = tl.load(V + off[:, None] + d[None, :], (t < seq)[:, None], 0.0)
        k = (kk.to(tl.float32) * ks).to(tl.bfloat16)
        v = (vv.to(tl.float32) * vs).to(tl.bfloat16)
        a = tl.dot(q, tl.trans(k)) * 0.0625
        a = tl.where(t[None, :] <= seq - ql + row[:, None], a, -float("inf"))
        mx = tl.maximum(m, tl.max(a, 1))
        safe = tl.where(mx == -float("inf"), 0.0, mx)
        p = tl.exp(a - safe[:, None])
        c = tl.exp(m - safe)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * c[:, None])
        l = l * c + tl.sum(p, 1)
        m = mx
    if NS == 1:
        tl.store(
            O + i[:, None] * 256 + d[None, :], acc / l[:, None], mask=valid[:, None]
        )
    else:
        slot = seg * M * 24 + i
        tl.store(Max + slot, m, valid)
        tl.store(Sum + slot, l, valid)
        tl.store(Part + slot[:, None] * 256 + d[None, :], acc, mask=valid[:, None])


@triton.jit
def q27_merge(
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


def launch(q, k, v, out, table, seq, cu, ks, vs, n, cfg):
    bm, tile, warps, stages, ns = cfg
    m = q.shape[0]
    bq = bm // 6
    if ns > 1:
        tmp = torch.empty((ns, m, 24, 256), device=q.device, dtype=torch.float32)
        mx = torch.empty((ns, m, 24), device=q.device, dtype=torch.float32)
        sm = torch.empty_like(mx)
    else:
        tmp = mx = sm = None
    q27_seg[(m // bq + n, 4, ns)](
        q,
        k,
        v,
        out,
        table,
        seq,
        cu,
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
        q27_merge[(m * 24,)](
            out, tmp, mx, sm, cu, n, m, ns, num_warps=1 if ns <= 8 else 4
        )


def try_launch(grid, kw):
    """Only the verified causal HND layouts have a segmented implementation."""
    from vllm.v1.kv_cache_interface import KVQuantMode

    from .config import ODD, SEG

    if (
        not isinstance(grid, (tuple, list))
        or len(grid) != 2
        or grid[1] != 4
        or kw.get("IS_3D", True)
        or not kw.get("USE_CAUSAL")
    ):
        return False
    if (
        kw.get("HEAD_SIZE"),
        kw.get("num_query_heads"),
        kw.get("num_queries_per_kv"),
        kw.get("BLOCK_SIZE"),
    ) != (256, 24, 6, 128):
        return False
    if any(
        kw.get(x)
        for x in (
            "USE_TD",
            "USE_TD_QO",
            "SLIDING_WINDOW",
            "USE_ALIBI_SLOPES",
            "USE_QQ_BIAS",
            "USE_SOFTCAP",
            "USE_SINKS",
            "USE_PER_SEQ_CAUSAL",
            "USE_MM_PREFIX",
            "USE_R_SWA",
            "USE_FP8",
            "Q_IS_FP8",
        )
    ):
        return False
    if (
        kw.get("CHUNK_LOOKBACK", -1) != -1
        or kw.get("KV_QUANT_MODE") != KVQuantMode.FP8_PER_TENSOR
    ):
        return False
    if type(kw.get("scale")) not in (float, int) or kw["scale"] != 0.0625:
        return False
    q, k, v, out, table, seq, cu, ks, vs = [
        kw.get(name)
        for name in (
            "query_ptr",
            "key_cache_ptr",
            "value_cache_ptr",
            "output_ptr",
            "block_tables_ptr",
            "seq_lens_ptr",
            "query_start_len_ptr",
            "k_scale",
            "v_scale",
        )
    ]
    if not getattr(q, "is_cuda", False) or not all(
        getattr(x, "device", None) == q.device
        for x in (k, v, out, table, seq, cu, ks, vs)
    ):
        return False
    if (
        q.dtype != torch.bfloat16
        or out.dtype != q.dtype
        or k.dtype != torch.float8_e4m3fn
        or k.dtype != v.dtype
    ):
        return False
    if (
        k.shape[1:] != (128, 4, 256)
        or k.shape != v.shape
        or k.stride()[1:] != (256, 32768, 1)
        or v.stride() != k.stride()
        or not q.is_contiguous()
        or not out.is_contiguous()
        or q.shape[1:] != (24, 256)
        or out.shape != q.shape
    ):
        return False
    m = q.shape[0]
    bs = kw.get("num_seqs")
    if (
        not isinstance(bs, int)
        or bs <= 0
        or table.ndim != 2
        or table.stride(1) != 1
        or table.size(0) < bs
        or seq.numel() < bs
        or cu.numel() < bs + 1
        or not seq.is_contiguous()
        or not cu.is_contiguous()
    ):
        return False
    if any(
        s.numel() == 0
        or any(d > 1 and stride for d, stride in zip(s.shape, s.stride()))
        for s in (ks, vs)
    ):
        return False
    tag = (
        "pf" + str(m // 4096)
        if m in (4096, 8192, 16384)
        else "q4b" + str(bs)
        if m == bs * 4
        else None
    )
    cfg = ODD.get(m) or SEG.get(tag)
    if not cfg:
        return False
    launch(q, k, v, out, table, seq, cu, ks, vs, bs, cfg)
    return True
