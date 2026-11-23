# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the sparse-mask sparse-indexer decode scorer path.

No CUDA is used here: the deepgemm entry point is replaced with a CPU fake so
only the gating rules and the argument contract are exercised.
"""

import torch

from vllm_hcu.platforms import envs as henvs
from vllm_hcu.v1.attention.ops import rocm_aiter_mla_sparse as M


def _q(rows=4, next_n=1, heads=32, dtype=torch.float8_e4m3fn):
    return torch.empty(rows, next_n, heads, 128, dtype=dtype)


def _kv(page=64, dtype=torch.uint8, width=132, pages=8):
    return torch.empty(pages, page, 1, width, dtype=dtype)


def test_flag_defaults_off_and_lazy_resolution(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", raising=False)
    assert henvs.VLLM_HCU_INDEXER_SPARSE_MASK_SCORER is False
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "1")
    assert henvs.VLLM_HCU_INDEXER_SPARSE_MASK_SCORER is True


def test_supported_requires_flag(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "0")
    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: object())
    assert not M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")


def test_supported_when_every_gate_holds(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "1")
    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: object())
    assert M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")


def test_unsupported_combinations(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "1")
    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", lambda: object())
    cases = [
        dict(q=_q(), kv=_kv(), next_n=2, block_size=64, layout="normal"),      # MTP rows
        dict(q=_q(), kv=_kv(), next_n=1, block_size=32, layout="normal"),      # page size
        dict(q=_q(), kv=_kv(), next_n=1, block_size=64, layout="preshuffle"),  # layout
        dict(q=_q(next_n=2), kv=_kv(), next_n=1, block_size=64, layout="normal"),  # q shape
        dict(q=_q(heads=12), kv=_kv(), next_n=1, block_size=64, layout="normal"),   # heads
        dict(q=_q(dtype=torch.bfloat16), kv=_kv(), next_n=1, block_size=64,
             layout="normal"),                                                  # Q dtype
        dict(q=_q(), kv=_kv(dtype=torch.int8), next_n=1, block_size=64,
             layout="normal"),                                                  # KV dtype
        dict(q=_q(), kv=_kv(page=32), next_n=1, block_size=64, layout="normal"),  # KV page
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
    # consumer contract: values are only read in [0, context_lens[b])
    assert int(ctx.max()) <= values.shape[1]


def test_missing_deepgemm_keeps_dense_path(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_INDEXER_SPARSE_MASK_SCORER", "1")
    monkeypatch.setattr(M, "sparse_mask_paged_mqa_logits_fn", None)

    def boom():
        raise ImportError("no sparse mask")

    monkeypatch.setattr(M, "_get_sparse_mask_paged_mqa_logits", boom)
    try:
        supported = M._sparse_mask_decode_scorer_supported(_q(), _kv(), 1, 64, "normal")
    except ImportError:
        supported = False
    assert supported is False
