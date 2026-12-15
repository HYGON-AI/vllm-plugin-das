# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Targeted regressions for TRA-114 vllm-hcu fixes (F-001, F-003)."""
from __future__ import annotations

from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

from hcu_vllm_das import fp4_indexer_lightop, qkv_split


def test_zero_starts_cpu_cache_miss_hit_and_growth_never_query_cuda(monkeypatch):
    monkeypatch.setattr(fp4_indexer_lightop, '_ZERO_STARTS_CACHE', {})
    capture_code = torch.cuda.is_current_stream_capturing.__code__
    capture_calls = []

    def observe(frame, event, arg):
        if event == 'call' and frame.f_code is capture_code:
            capture_calls.append(frame.f_code.co_name)

    # Observe the real CUDA API without replacing it. Some HIP builds return
    # False here even without a device; CPU-only Torch builds raise instead.
    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        device = torch.device('cpu')
        first = fp4_indexer_lightop._zero_starts(2, device)
        hit = fp4_indexer_lightop._zero_starts(1, device)
        grown = fp4_indexer_lightop._zero_starts(4097, device)
        grown_hit = fp4_indexer_lightop._zero_starts(3, device)
    finally:
        sys.setprofile(previous)
    assert capture_calls == []
    for tensor, rows in ((first, 2), (hit, 1), (grown, 4097), (grown_hit, 3)):
        assert tensor.shape == (rows,) and tensor.dtype == torch.int32
        assert tensor.device == device and torch.count_nonzero(tensor) == 0
    assert first.data_ptr() == hit.data_ptr()
    assert grown.data_ptr() == grown_hit.data_ptr() != first.data_ptr()
    pools = fp4_indexer_lightop._ZERO_STARTS_CACHE[device]
    assert [buf.numel() for buf in pools] == [4096, 8192]
    assert pools[0].data_ptr() == first.data_ptr()
    assert pools[1].data_ptr() == grown.data_ptr()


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


def test_compressor_default_and_fallback_cover_both_chains(monkeypatch):
    from hcu_vllm_das import adapter_api, fp4_indexer
    try:
        from vllm.utils import multi_stream_utils as streams
    except ImportError:
        from vllm.utils import torch_utils as streams

    attention = fp4_indexer.Fp4Attention
    x = torch.tensor([[2., 3.]], dtype=torch.bfloat16)
    w = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=x.dtype)
    calls = []

    def native(a, b, *, out_dtype):
        assert a is x and torch.equal(b, w.T) and out_dtype == torch.float32
        calls.append('native')
        return torch.tensor([[2., 3., 5.]])

    def split(a, b):
        assert a is x and b is w
        calls.append('split')
        return torch.tensor([[2., 3., 5.]])

    def serial(main, aux, *args, **kwargs):
        return main(), [fn() for fn in aux]

    class Compressor:
        fused_wkv_wgate = SimpleNamespace(weight=w)

        def __call__(self, scores, positions):
            self.scores = scores
            return scores

        def insert_cache(self, latent, positions, rope):
            assert latent is self.scores

    compressor = Compressor()
    layer = SimpleNamespace(
        compressor=compressor, aux_stream_list=[None, None], ln_events=[None] * 3,
        indexer=SimpleNamespace(weights_proj=lambda h: (h, None),
                                _produce_k=lambda *args: None,
                                forward_q=lambda *args: (None, None, None)),
        rotary_emb=None, indexer_rotary_emb=None, n_local_heads=1, head_dim=2,
        _compressor_kv_score_mm=attention._compressor_kv_score_mm,
        _fused_wqa_wkv_gemm=lambda h: h, _split_qkv_and_norm=lambda h: (h, None, h),
        _wq_b_proj=lambda h, scale: h, _fused_qnorm_rope_kv_insert=lambda *args: None,
    )
    monkeypatch.setattr(streams, 'execute_in_parallel', serial)
    monkeypatch.setattr(fp4_indexer, 'get_forward_context', lambda: SimpleNamespace(attn_metadata={}))
    monkeypatch.setattr(torch, 'mm', native)
    module = SimpleNamespace(SPLIT_K=8, supported=lambda *_: True, bf16_to_fp32_mm=split)

    def lookup(name):
        assert name == 'hcu_adapter.kernels.compressor_gemm_triton'
        calls.append('lookup')
        return module

    monkeypatch.setattr(adapter_api, 'optional_adapter_module', lookup)

    def check(*expected):
        calls.clear()
        _, scores, _ = attention._run_parallel_input_projections(layer, x)
        attention._forward_csa2_full(layer, x, None)
        assert calls == list(expected) * 2
        assert torch.equal(scores, compressor.scores)

    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    check('lookup', 'split')
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_qkv_rope')
    check('lookup', 'split')
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_qkv_rope, VLLM_COMPRESSOR_GEMM')
    check('native')
    monkeypatch.delenv('HCU_DISABLE_OPS')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    check('native')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    for unsupported in (False, None, NotImplemented):
        module.supported = lambda *_: unsupported
        check('lookup', 'native')
    module.supported = lambda *_: True
    for result in (None, NotImplemented):
        module.bf16_to_fp32_mm = lambda *_: result
        check('lookup', 'native')

    def oom(*args):
        raise torch.cuda.OutOfMemoryError('compressor')

    module.bf16_to_fp32_mm = oom
    with pytest.raises(torch.cuda.OutOfMemoryError, match='compressor'):
        attention._compressor_kv_score_mm(x, w)
    for module in (None, SimpleNamespace(SPLIT_K=8, supported=lambda *_: True),
                   SimpleNamespace(SPLIT_K=8, bf16_to_fp32_mm=split),
                   SimpleNamespace(supported=lambda *_: True, bf16_to_fp32_mm=split)):
        check('lookup', 'native')
