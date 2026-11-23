# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the sparse-mask sparse-indexer decode scorer path.

No CUDA is used here: the deepgemm entry point is replaced with a CPU fake and
``torch.cuda.is_current_stream_capturing`` is monkeypatched, so only the gating
rules and the argument contract are exercised.
"""

import torch

from vllm_hcu.platforms import envs as henvs
from vllm_hcu.v1.attention.ops import rocm_aiter_mla_sparse as M


def _q(rows=4, next_n=1, heads=32, dtype=torch.float8_e4m3fn):
    return torch.empty(rows, next_n, heads, 128, dtype=dtype)


def _kv(page=64, dtype=torch.uint8, width=132, pages=8):
    return torch.empty(pages, page, 1, width, dtype=dtype)


def _enable(monkeypatch, mode="always", capturing=False):
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", mode)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: object())


def test_mode_defaults_to_auto(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", raising=False)
    assert henvs.VLLM_HCU_INDEXER_SPARSE_MASK_SCORER == "auto"
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "always")
    assert henvs.VLLM_HCU_INDEXER_SPARSE_MASK_SCORER == "always"


def test_auto_only_inside_capture(monkeypatch):
    _enable(monkeypatch, "auto", capturing=False)
    assert not M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")
    _enable(monkeypatch, "auto", capturing=True)
    assert M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")


def test_always_and_off_modes(monkeypatch):
    _enable(monkeypatch, "always", capturing=False)
    assert M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")
    _enable(monkeypatch, "off", capturing=True)
    assert not M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")


def test_unsupported_combinations(monkeypatch):
    _enable(monkeypatch, "always")
    cases = [
        dict(q=_q(), kv=_kv(), next_n=2, block_size=64, layout="normal"),
        dict(q=_q(), kv=_kv(), next_n=1, block_size=32, layout="normal"),
        dict(q=_q(), kv=_kv(), next_n=1, block_size=64, layout="preshuffle"),
        dict(q=_q(next_n=2), kv=_kv(), next_n=1, block_size=64, layout="normal"),
        dict(q=_q(heads=12), kv=_kv(), next_n=1, block_size=64, layout="normal"),
        dict(q=_q(dtype=torch.bfloat16), kv=_kv(), next_n=1, block_size=64,
             layout="normal"),
        dict(q=_q(), kv=_kv(dtype=torch.int8), next_n=1, block_size=64,
             layout="normal"),
        dict(q=_q(), kv=_kv(page=32), next_n=1, block_size=64, layout="normal"),
    ]
    for case in cases:
        assert not M._sparse_mask_decode_scorer_supported(
            case["q"], case["kv"], case["next_n"], case["block_size"], case["layout"]
        ), case


def test_logits_call_contract(monkeypatch):
    """max_context_len must be block-table capacity * 64, rows independent."""
    captured = {}

    def fake_fn(q, kv, w, ctx, bt, max_context_len, *, clean_logits, num_warps,
                group_size):
        captured.update(
            max_context_len=max_context_len,
            clean_logits=clean_logits,
            num_warps=num_warps,
            group_size=group_size,
        )
        values = torch.zeros(4, max_context_len, dtype=torch.float32)
        mask = torch.zeros(4, (max_context_len + 15) // 16, dtype=torch.int16)
        return [values, mask]

    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: fake_fn)
    bt = torch.zeros(4, 9375, dtype=torch.int32)  # capacity 9375 * 64 = 600000
    ctx = torch.full((4,), 131072, dtype=torch.int32)
    values = M._sparse_mask_decode_logits(_q(), _kv(), torch.rand(4, 32), ctx, bt)

    assert captured == {
        "max_context_len": 600000,
        "clean_logits": True,
        "num_warps": 4,
        "group_size": 1,
    }
    assert values.shape == (4, 600000)
    assert int(ctx.max()) <= values.shape[1]


def test_context_lens_and_tables_are_normalised(monkeypatch):
    """The sparse API demands contiguous int32 [batch] context lens."""
    seen = {}

    def fake_fn(q, kv, w, ctx, bt, max_context_len, *, clean_logits, num_warps,
                group_size):
        seen["ctx"] = (ctx.dtype, ctx.dim(), ctx.is_contiguous(), ctx.tolist())
        seen["bt_contig"] = bt.is_contiguous()
        values = torch.zeros(q.shape[0], max_context_len, dtype=torch.float32)
        mask = torch.zeros(q.shape[0], (max_context_len + 15) // 16,
                           dtype=torch.int16)
        return [values, mask]

    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: fake_fn)
    # int64 column slice: wrong dtype, strided, 1-D
    ctx = torch.full((4, 2), 4096, dtype=torch.int64)[:, 0]
    bt = torch.zeros(4, 32, dtype=torch.int32)[:, ::2]  # non-contiguous rows
    M._sparse_mask_decode_logits(_q(rows=4), _kv(), torch.rand(4, 32), ctx, bt)

    dtype, dim, contig, values = seen["ctx"]
    assert dtype is torch.int32 and dim == 1 and contig
    assert values == [4096] * 4
    assert seen["bt_contig"]


def test_missing_deepgemm_keeps_dense_path(monkeypatch):
    _enable(monkeypatch, "always")

    def boom():
        raise ImportError("no sparse mask")

    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", boom)
    try:
        supported = M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")
    except ImportError:
        supported = False
    assert supported is False
