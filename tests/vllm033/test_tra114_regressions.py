# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Targeted regressions for TRA-114 vllm-hcu fixes (F-001, F-003)."""
from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_vllm_das import fp4_indexer_lightop, qkv_split


def _is_gfx938():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":", 1)[0] == "gfx938"


def test_f001_fp4_query_never_caches_stale_bf16_across_piecewise_batches(monkeypatch):
    """Simulate PIECEWISE CUDA/HIP graph replay updating q/positions in-place across 2 batches."""
    rotate_calls = []

    def fake_rotate(q, positions, rope):
        rotate_calls.append((q.clone(), positions.clone()))
        # Depend cleanly on both q values and positions.
        return q + positions.to(q.dtype)[:, None, None]

    monkeypatch.setattr(fp4_indexer_lightop, "rotate_bf16", fake_rotate)

    q_buf = torch.ones((4, 32, 64), dtype=torch.float32)
    pos_buf = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    rope = torch.zeros((16, 64), dtype=torch.float32)
    packed = torch.zeros((4, 32, 32), dtype=torch.uint8)
    scales = torch.ones((4, 32), dtype=torch.float32)

    query = fp4_indexer_lightop.Fp4Query(packed, scales, lazy_bf16=(q_buf, pos_buf, rope))
    assert query._bf16 is None
    assert query._bf16_meta() == (torch.float32, (4, 32, 64), torch.device("cpu"))

    # Accessing .bf16 computes on read without permanently pinning self._bf16.
    first = query.bf16
    assert query._bf16 is None
    assert len(rotate_calls) == 1

    # Capture/execute simulation over two distinct batches reusing the exact same Fp4Query.
    captured_q_batches = []
    chunk = SimpleNamespace(
        skip_kv_gather=False,
        token_start=0,
        token_end=4,
        total_seq_lens=4,
        max_seqlen_k=4,
        cu_seqlen_ks=torch.zeros((4,), dtype=torch.int32),
        cu_seqlen_ke=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        token_to_seq=torch.zeros((4,), dtype=torch.int32),
        block_table=torch.zeros((1, 4), dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 4], dtype=torch.int32),
    )
    meta = SimpleNamespace(
        prefill=SimpleNamespace(chunks=[chunk]),
        num_decode_tokens=0,
        decode=None,
    )
    layer = SimpleNamespace(
        k_cache=SimpleNamespace(prefix="idx", kv_cache=torch.zeros((1, 1, 1, 68), dtype=torch.uint8)),
        max_model_len=16,
        fp4_max_logits_bytes=1 << 20,
        fp4_widen_short_prefill=False,
        candidate_blocks=None,
        candidate_write=False,
        candidate_block_size=128,
        topk_tokens=4,
        topk_indices_buffer=torch.empty((4, 4), dtype=torch.int32),
    )
    providers = fp4_indexer_lightop.Providers(
        gather=lambda flat, slots, pr: torch.zeros((4, 68), dtype=torch.uint8),
        prefill=lambda q_pair, gathered, w, ks, ke, causal, pw, *_a: (
            captured_q_batches.append(q_pair[0].clone()) or torch.zeros((4, 4), dtype=torch.float32)
        ),
        decode=None,
        native=object(),
    )
    from hcu_vllm_das import v41_indexer
    monkeypatch.setattr(v41_indexer, "_select", lambda *a, **kw: None)
    monkeypatch.setattr(fp4_indexer_lightop, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"idx": meta}))
    monkeypatch.setattr(fp4_indexer_lightop, "cache_view", lambda x: x.view(1, 1, 68))
    monkeypatch.setattr(fp4_indexer_lightop, "_validate", lambda *a: None)
    monkeypatch.setattr(fp4_indexer_lightop, "providers", lambda: providers)
    monkeypatch.setattr(fp4_indexer_lightop, "active_prefill_pages", lambda: None)
    monkeypatch.setattr(fp4_indexer_lightop, "physical_page_records", lambda c: 1)
    monkeypatch.setattr(fp4_indexer_lightop, "prefill_chunk_rows", lambda *_a, **_kw: 2)  # 2 row slices per execute

    hidden = torch.empty((4, 64))
    weights = torch.ones((4, 32), dtype=torch.float32)

    # Batch 1
    rotate_calls.clear()
    q_buf.fill_(1.0)
    pos_buf.copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int32))
    fp4_indexer_lightop.execute(layer, hidden, query, weights)
    # Multi-row Prefill execute computes rotation ONCE locally and never pins self._bf16.
    assert len(rotate_calls) == 1
    assert query._bf16 is None
    batch1_q = torch.cat(captured_q_batches, dim=0)

    # Batch 2 (simulating PIECEWISE replay updating in-place buffers on the same Fp4Query)
    captured_q_batches.clear()
    rotate_calls.clear()
    q_buf.fill_(5.0)
    pos_buf.copy_(torch.tensor([100, 200, 300, 400], dtype=torch.int32))
    fp4_indexer_lightop.execute(layer, hidden, query, weights)
    assert len(rotate_calls) == 1
    assert query._bf16 is None
    batch2_q = torch.cat(captured_q_batches, dim=0)

    torch.testing.assert_close(batch1_q[:, 0, 0], torch.tensor([11.0, 21.0, 31.0, 41.0]))
    torch.testing.assert_close(batch2_q[:, 0, 0], torch.tensor([105.0, 205.0, 305.0, 405.0]))
    assert not torch.equal(first, query.bf16)


def test_f003_qkv_split_contract_rejects_v1_and_aligns_preflight_admitted(monkeypatch):
    fake_native = ModuleType("fake_native_v1")
    fake_native.HCU_OPERATOR_CONTRACTS = {"dsv41_q_rope_and_padded_kv_insert": 1}
    monkeypatch.setattr(qkv_split, "import_module", lambda name: fake_native)
    monkeypatch.setattr(qkv_split.torch, "ops", SimpleNamespace(_C=SimpleNamespace(
        fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert=lambda *a: None
    )))
    # Old v1 contract must NOT admit bypass.
    assert not qkv_split._has_qkv_contract()

    fake_native_v2 = ModuleType("fake_native_v2")
    fake_native_v2.HCU_OPERATOR_CONTRACTS = {"dsv41_q_rope_and_padded_kv_insert": 2}
    monkeypatch.setattr(qkv_split, "import_module", lambda name: fake_native_v2)
    assert qkv_split._has_qkv_contract()

    # preflight_admitted() must match _NATIVE_BUILD_MATCHES / _qualified_devices gating.
    saved_matches = qkv_split._NATIVE_BUILD_MATCHES
    saved_qual = set(qkv_split._qualified_devices)
    saved_decl = set(qkv_split._declined_devices)
    try:
        qkv_split._qualified_devices.clear()
        qkv_split._declined_devices.clear()
        monkeypatch.setattr(qkv_split, "_NATIVE_BUILD_MATCHES", True)
        assert qkv_split.preflight_admitted()
        monkeypatch.setattr(qkv_split, "_NATIVE_BUILD_MATCHES", False)
        assert not qkv_split.preflight_admitted()
    finally:
        qkv_split._NATIVE_BUILD_MATCHES = saved_matches
        qkv_split._qualified_devices.clear()
        qkv_split._qualified_devices.update(saved_qual)
        qkv_split._declined_devices.clear()
        qkv_split._declined_devices.update(saved_decl)


def test_profile_observes_full_deferred_rotation_with_workspace_live(monkeypatch):
    import weakref

    q = torch.ones(4, 32, 128, dtype=torch.bfloat16)
    positions = torch.arange(4)
    rope = torch.cat((torch.ones(4, 32), torch.zeros(4, 32)), dim=1)
    query = fp4_indexer_lightop.Fp4Query(
        torch.zeros(4, 32, 64, dtype=torch.uint8), torch.zeros(4, 32, dtype=torch.int32),
        lazy_bf16=(q, positions, rope))
    layer = SimpleNamespace(
        fp4_staging_plan=None, fp4_decode_rows=4, max_model_len=16,
        max_total_seq_len=16, topk_tokens=4, fp4_max_logits_bytes=1024,
        fp4_page_records=64, fp4_decode_group_rows=None, fp4_widen_short_prefill=False,
        topk_indices_buffer=torch.empty(4, 4, dtype=torch.int32))
    monkeypatch.setattr(fp4_indexer_lightop, 'get_forward_context',
                        lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(fp4_indexer_lightop, 'workspace_bytes', lambda **kw: 33)
    monkeypatch.setattr(fp4_indexer_lightop, 'reserve_staging_plan', lambda *args: None)
    allocations, rotations = [], []
    original_empty = torch.empty
    original_rotate = fp4_indexer_lightop.rotate_bf16

    def empty(*args, **kwargs):
        out = original_empty(*args, **kwargs)
        if args[0] == (33,):
            allocations.append(weakref.ref(out))
        return out

    def rotate(*args):
        assert allocations and allocations[-1]() is not None
        out = original_rotate(*args)
        rotations.append((tuple(args[0].shape), weakref.ref(out)))
        return out

    monkeypatch.setattr(torch, 'empty', empty)
    monkeypatch.setattr(fp4_indexer_lightop, 'rotate_bf16', rotate)
    result = fp4_indexer_lightop.execute(layer, torch.zeros(4, 128), query, torch.ones(4, 32))
    assert result is layer.topk_indices_buffer
    assert len(rotations) == 1 and rotations[0][0] == (4, 32, 128)
    assert query._bf16 is None
    assert allocations[-1]() is None and rotations[0][1]() is None


@torch.inference_mode()
def test_profile_peak_covers_32768_row_lazy_rotation_on_hcu(monkeypatch):
    if not _is_gfx938():
        pytest.skip('gfx938 HIP allocator required')
    rows = 32768
    device = torch.device('cuda:0')
    q = torch.zeros(rows, 32, 128, device=device, dtype=torch.bfloat16)
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    rope = torch.cat((torch.ones(rows, 32, device=device),
                      torch.zeros(rows, 32, device=device)), dim=1)
    query = fp4_indexer_lightop.Fp4Query(
        torch.zeros(rows, 32, 64, device=device, dtype=torch.uint8),
        torch.zeros(rows, 32, device=device, dtype=torch.int32),
        lazy_bf16=(q, positions, rope))
    hidden = torch.empty(rows, 1, device=device, dtype=torch.bfloat16)
    weights = torch.ones(rows, 32, device=device)
    layer = SimpleNamespace(
        fp4_staging_plan=None, fp4_decode_rows=128, max_model_len=65536,
        max_total_seq_len=65536, topk_tokens=512, fp4_max_logits_bytes=32 * 1024**2,
        fp4_page_records=64, fp4_decode_group_rows=None, fp4_widen_short_prefill=False,
        topk_indices_buffer=torch.empty(rows, 512, device=device, dtype=torch.int32))
    monkeypatch.setattr(fp4_indexer_lightop, 'get_forward_context',
                        lambda: SimpleNamespace(attn_metadata=None))
    fp4_indexer_lightop._zero_starts(4096, device)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rotated = query.bf16
    torch.cuda.synchronize()
    rotation_peak = torch.cuda.max_memory_allocated() - baseline
    del rotated
    torch.cuda.reset_peak_memory_stats()
    fp4_indexer_lightop.execute(layer, hidden, query, weights)
    torch.cuda.synchronize()
    profile_peak = torch.cuda.max_memory_allocated() - baseline
    assert profile_peak >= rotation_peak
    assert profile_peak >= q.numel() * q.element_size()
    assert torch.cuda.memory_allocated() == baseline
    assert query._bf16 is None


def test_f003_qkv_split_inf_scale_255_parity_vs_core_on_hcu():
    if not _is_gfx938():
        pytest.skip("gfx938 ROCm GPU required")
    device = torch.device("cuda", torch.cuda.current_device())
    qkv_split._clear_preflight()
    assert qkv_split.qualify_qkv_split(device)
    assert qkv_split.preflight_admitted()

    rows, block_size, pages = 8, 32, 4
    q = torch.randn((rows, 64, 512), device=device, dtype=torch.bfloat16)
    kv = torch.zeros((rows, 512), device=device, dtype=torch.bfloat16)
    # Row 0: +inf with finite neighbor; Row 1: -inf; Row 2: nan; Row 3: max bf16; Row 4: all zeros.
    kv[0, 10] = float("inf")
    kv[0, 11] = 3.5
    kv[1, 10] = float("-inf")
    kv[1, 12] = -2.0
    kv[2, 10] = float("nan")
    kv[3, 10] = 3.389531e38
    kv[5:, :448] = torch.randn((3, 448), device=device, dtype=torch.bfloat16)

    angle = torch.randn((64, 32), device=device, dtype=torch.float32)
    cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    slots = torch.arange(rows, device=device, dtype=torch.int64)

    core_backing = torch.full((pages, block_size * 584), 17, dtype=torch.uint8, device=device)
    split_backing = core_backing.clone()
    core_cache = core_backing
    split_cache = split_backing.view(pages, block_size, 584)

    fused = qkv_split._native_op()
    q_core = fused(q, kv, core_cache, slots, positions, cos_sin, 64, 1e-6, block_size, False, False, True, False)
    q_split = qkv_split.split_qkv(q, kv, split_cache, slots, positions, cos_sin)

    assert torch.equal(q_core.view(torch.uint8), q_split.view(torch.uint8))
    assert torch.equal(core_backing, split_backing)
    # Explicitly verify scale byte == 255 for Inf rows and 247 for max_bf16.
    scale_base = block_size * 576
    assert split_backing[0, scale_base + 0 * 8].item() == 255
    assert split_backing[0, scale_base + 1 * 8].item() == 255
    assert split_backing[0, scale_base + 3 * 8].item() == 247
    # Neighboring finite dims in the Inf group flush cleanly to +-0.0 (inv_scale == 0.0f).
    assert (split_backing[0, 0 * 576 + 11].item() & 0x7F) == 0
    assert (split_backing[0, 1 * 576 + 12].item() & 0x7F) == 0
