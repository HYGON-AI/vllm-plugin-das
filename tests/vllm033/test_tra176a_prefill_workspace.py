# SPDX-License-Identifier: Apache-2.0
"""CPU tests for TRA-176a_v3 KV gather reuse and allocation guards."""
from types import SimpleNamespace as NS
import weakref

import pytest
import torch

from hcu_vllm_das.dsa_prefill_pages import PrefillPages, prefill_pages_scope
from hcu_vllm_das.dsv41 import prefill_workspace as workspace


# Top-level placeholders resolved via native.__globals__ inside _native_reader().
def combine_topk_swa_indices(*args):
    raise AssertionError("unexpected selector call")


def get_prefill_chunk_plan(*args, **kwargs):
    raise AssertionError('unexpected direct get_prefill_chunk_plan call')


def dequantize_and_gather_k_cache(*args, **kwargs):
    raise AssertionError('unexpected unpatched dequantize_and_gather_k_cache call')


def rocm_sparse_attn_prefill(*args, **kwargs):
    raise AssertionError('unexpected unpatched rocm_sparse_attn_prefill call')


class _LogicalOut:
    """Tensor double reporting large logical byte count without allocating multi-GiB host RAM."""

    def __init__(self, real, nbytes):
        self._real = real
        self._nbytes = nbytes
        self.shape = real.shape
        self.dtype = real.dtype
        self.is_cuda = False
        self.device = real.device

    def __getitem__(self, item):
        return _LogicalOut(self._real[item], self._nbytes)

    def numel(self):
        return self._nbytes // self._real.element_size()

    def element_size(self):
        return self._real.element_size()

    def view(self, *args):
        return self._real.view(*args)

    def fill_(self, v):
        return self._real.fill_(v)


def _fake_rocm(calls):
    def fake_gather(out, k_cache, seq_lens, gather_lens, block_table, block_size,
                    offset, use_fnuz=False, max_gather_len=None):
        calls.append((out, tuple(out.shape), offset, max_gather_len))
        out.fill_(float(len(calls)))

    def fake_attn(*, q, kv, **kwargs):
        kwargs['output'].copy_(kv.view(-1, kv.shape[-1])[:q.shape[0]].unsqueeze(1)
                               if kwargs['output'].ndim == 3 else kv[0, :q.shape[0]])

    def fake_forward(self, q, positions, compressed, swa, output, metadata, swa_metadata,
                     mxfp8_out=None):
        chunks = swa_metadata.get_prefill_chunk_plan(
            seq_lens=swa_metadata.prefill_seq_lens_cpu,
            window_size=128,
            compress_ratio=self.compress_ratio,
        )
        for chunk_start, chunk_end, _, chunk_N in chunks:
            kv = self._kv_buf[:chunk_end - chunk_start, :chunk_N]
            if self.compress_ratio > 0:
                dequantize_and_gather_k_cache(
                    kv,
                    compressed,
                    seq_lens=swa_metadata.prefill_seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=metadata['bt'][chunk_start:chunk_end],
                    block_size=metadata['bs'] // self.compress_ratio,
                    offset=0,
                    use_fnuz=False,
                    max_gather_len=self._max_gather_len // self.compress_ratio,
                )
            dequantize_and_gather_k_cache(
                kv,
                swa,
                seq_lens=swa_metadata.prefill_seq_lens[chunk_start:chunk_end],
                gather_lens=metadata['gl'][chunk_start:chunk_end],
                block_table=metadata['bt'][chunk_start:chunk_end],
                block_size=metadata['bs'],
                offset=chunk_N,
                use_fnuz=False,
            )
            # The current native reader checks for the selector binding.
            _ = combine_topk_swa_indices
            rocm_sparse_attn_prefill(q=q, kv=kv.view(-1, 1, kv.shape[-1]), output=output)

    return NS(
        dequantize_and_gather_k_cache=fake_gather,
        rocm_sparse_attn_prefill=fake_attn,
        DeepseekV41ROCMAiterMLAAttention=NS(_forward_prefill=fake_forward),
    )


def test_tra176a_step7_default_1536mib_reuse_and_reject_oversize(monkeypatch):
    """Default 1536 MiB cap reuses 1.09 GiB ratio=2 rows and rejects >1536 MiB ratio=1 OOM-prone allocations."""
    calls = []
    monkeypatch.setattr(workspace, 'rocm', _fake_rocm(calls))
    monkeypatch.setattr(workspace, 'get_forward_context', lambda: NS(attn_metadata='ctx'))
    monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)
    workspace._native_reader.cache_clear()

    logical_bytes = {'value': 0}
    orig_empty_like = torch.empty_like
    empty_calls = []

    def _sized_empty_like(tensor, memory_format=torch.contiguous_format):
        empty_calls.append(logical_bytes['value'])
        real = orig_empty_like(tensor._real if isinstance(tensor, _LogicalOut) else tensor,
                              memory_format=memory_format)
        return _LogicalOut(real, logical_bytes['value'])

    monkeypatch.setattr(workspace.torch, 'empty_like', _sized_empty_like)

    bt = torch.arange(12, dtype=torch.int32).view(6, 2)
    swa = torch.empty(1)
    q = torch.ones(4, 1, 512, dtype=torch.bfloat16)
    output = torch.zeros_like(q)
    swa_meta = NS(
        num_prefill_tokens=4,
        num_decodes=0,
        prefill_seq_lens=torch.tensor([100] * 6, dtype=torch.int32),
        prefill_seq_lens_cpu=torch.tensor([100] * 6, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 1, 2, 3, 3, 4], dtype=torch.int32),
        get_prefill_chunk_plan=lambda **kw: [(0, 6, 4, 8)],
    )
    meta = {'bt': bt, 'bs': 64, 'gl': torch.tensor([2] * 6, dtype=torch.int32)}

    # Source 2 (layers 2..7, ratio=2, 1.09 GiB <= 1536 MiB): 1 compressed gather + 6 SWA gathers.
    logical_bytes['value'] = 1116 * 1024**2
    pages = PrefillPages({}, {'L2': (0, False), 'L20': (0, False)}, has_cached_prefix=True)
    pages.finish_transfer('L2')
    comp_l2 = torch.ones(4)
    kv_buf_r2 = _LogicalOut(torch.zeros(6, 8, 512, dtype=torch.bfloat16), logical_bytes['value'])
    with prefill_pages_scope(pages):
        for idx in range(6):
            layer = NS(
                compressed_cache_prefix='L2', _use_aiter_sparse_mla=False,
                is_kv_source=(idx == 0), compress_ratio=2,
                _kv_buf=kv_buf_r2, _max_gather_len=65536,
            )
            assert workspace.try_prepared_prefill(layer, q, None, comp_l2, swa, output, meta, swa_meta, None)

        compressed_r2 = [c for c in calls if c[2] == 0]
        assert len(compressed_r2) == 1
        assert len([c for c in calls if c[2] != 0]) == 6
        assert pages.prepared_kv_source.used == 1116 * 1024**2
        assert empty_calls == [1116 * 1024**2]

        # Switch to Source 20 (layers 20..25, ratio=1, 1.65 GiB > 1536 MiB default cap):
        # Rejected by default without calling torch.empty_like!
        calls.clear()
        empty_calls.clear()
        logical_bytes['value'] = 1690 * 1024**2
        pages.finish_transfer('L20')
        comp_l20 = torch.ones(4)
        kv_buf_r1 = _LogicalOut(torch.zeros(5, 8, 512, dtype=torch.bfloat16), logical_bytes['value'])
        swa_meta_r1 = NS(
            num_prefill_tokens=4,
            num_decodes=0,
            prefill_seq_lens=torch.tensor([100] * 5, dtype=torch.int32),
            prefill_seq_lens_cpu=torch.tensor([100] * 5, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 2, 2, 3, 4], dtype=torch.int32),
            get_prefill_chunk_plan=lambda **kw: [(0, 5, 4, 8)],
        )
        for idx in range(6):
            layer = NS(
                compressed_cache_prefix='L20', _use_aiter_sparse_mla=False,
                is_kv_source=(idx == 0), compress_ratio=1,
                _kv_buf=kv_buf_r1, _max_gather_len=131072,
            )
            assert workspace.try_prepared_prefill(layer, q, None, comp_l20, swa, output, meta, swa_meta_r1, None)

        assert empty_calls == []
        assert pages.prepared_kv_source.used == 0
        assert len([c for c in calls if c[2] == 0]) == 6

        # Explicit override HCU_DSV41_PREFILL_KV_BUDGET_MB=2048 enables caching 1.65 GiB too.
        calls.clear()
        empty_calls.clear()
        monkeypatch.setenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', '2048')
        pages.finish_transfer('L20')
        for idx in range(6):
            layer = NS(
                compressed_cache_prefix='L20', _use_aiter_sparse_mla=False,
                is_kv_source=(idx == 0), compress_ratio=1,
                _kv_buf=kv_buf_r1, _max_gather_len=131072,
            )
            assert workspace.try_prepared_prefill(layer, q, None, comp_l20, swa, output, meta, swa_meta_r1, None)
        assert empty_calls == [1690 * 1024**2]
        assert pages.prepared_kv_source.used == 1690 * 1024**2
        assert len([c for c in calls if c[2] == 0]) == 1
    workspace._native_reader.cache_clear()


def test_tra176a_budget_env_disable_empty_invalid_and_small_cap(monkeypatch):
    """Verify HCU_DSV41_PREFILL_KV_BUDGET_MB handles 0, caps, empty, and invalid values."""
    calls = []
    monkeypatch.setattr(workspace, 'rocm', _fake_rocm(calls))
    source = workspace._Source('L2', torch.empty(1), 'ctx')
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    cache = torch.empty(1)
    seq = torch.tensor([4], dtype=torch.int32)
    # 1 * 2048 * 512 * 2B = 2 MiB
    out = torch.zeros(1, 2048, 512, dtype=torch.bfloat16)

    def run_once(ratio=2):
        state = workspace._ChunkReads(source, (4,), ratio)
        state.chunks = [(0, 1, 1, 4)]
        tok = workspace._scope.set(state)
        try:
            workspace._gather(out, cache, seq, None, bt, 64, 0, False, 4)
        finally:
            workspace._scope.reset(tok)

    # 1) '0' disables caching cleanly on every call.
    monkeypatch.setenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', '0')
    run_once()
    run_once()
    assert len(calls) == 2 and all(call[0] is out for call in calls)
    assert source.used == 0 and source.buffers == {}

    # 2) '1' (1 MiB) or '512' with appropriate sizes: '1' rejects 2 MiB buffer cleanly.
    calls.clear()
    monkeypatch.setenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', '1')
    run_once()
    assert len(calls) == 1 and source.used == 0

    # 3) '' and invalid non-integer values fall back safely to default 1536 MiB.
    calls.clear()
    monkeypatch.setenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', '')
    run_once()
    assert len(calls) == 1 and source.used == 2 * 1024**2
    run_once()
    assert len(calls) == 1

    calls.clear()
    source2 = workspace._Source('L2', torch.empty(1), 'ctx')
    monkeypatch.setenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', 'not-a-number')
    state = workspace._ChunkReads(source2, (4,), 2)
    state.chunks = [(0, 1, 1, 4)]
    tok = workspace._scope.set(state)
    try:
        workspace._gather(out, cache, seq, None, bt, 64, 0, False, 4)
    finally:
        workspace._scope.reset(tok)
    assert len(calls) == 1 and source2.used == 2 * 1024**2


def test_tra176a_cuda_headroom_guard_blocks_fragmented_large_and_preserves_small(monkeypatch):
    """Only small allocations may count allocator slack toward their margin."""
    calls = []
    monkeypatch.setattr(workspace, 'rocm', _fake_rocm(calls))
    monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)

    real_buf = torch.zeros(1, 4, 512, dtype=torch.bfloat16)
    empty_calls = []
    monkeypatch.setattr(workspace.torch, 'empty_like', lambda *a, **kw: (empty_calls.append(1) or real_buf))
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    cache = torch.empty(1)
    seq = torch.tensor([4], dtype=torch.int32)

    def run_cuda(out_bytes, free_mb, cached_mb):
        calls.clear()
        empty_calls.clear()
        source = workspace._Source('L2', torch.empty(1), 'ctx')
        fake_out = _LogicalOut(torch.zeros(1, 4, 512, dtype=torch.bfloat16), out_bytes)
        fake_out.is_cuda = True
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev=None: (free_mb * 1024**2, 64 * 1024**3))
        monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev=None: (70000 + cached_mb) * 1024**2)
        monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda dev=None: 70000 * 1024**2)
        state = workspace._ChunkReads(source, (4,), 2)
        state.chunks = [(0, 1, 1, 4)]
        tok = workspace._scope.set(state)
        try:
            workspace._gather(fake_out, cache, seq, None, bt, 64, 0, False, 4)
        finally:
            workspace._scope.reset(tok)
        return source, fake_out

    s1, o1 = run_cuda(1116 * 1024**2, free_mb=900, cached_mb=4096)
    assert empty_calls == [] and s1.used == 0 and calls[0][0] is o1

    s2, o2 = run_cuda(1116 * 1024**2, free_mb=1024, cached_mb=1576)
    assert empty_calls == [] and s2.used == 0 and calls[0][0] is o2

    s3, o3 = run_cuda(1116 * 1024**2, free_mb=1024, cached_mb=1628)
    assert empty_calls == [] and s3.used == 0 and calls[0][0] is o3

    admitted, _ = run_cuda(1116 * 1024**2, free_mb=2652, cached_mb=0)
    assert empty_calls == [1] and admitted.used == 1116 * 1024**2 and calls[0][0] is real_buf

    # 4) <=768 MiB (e.g. 512 MiB) preserves stock behavior: caches even when free=500 < 1024 MiB if free+cached-768 >= 512.
    s4, _ = run_cuda(512 * 1024**2, free_mb=500, cached_mb=780)
    assert empty_calls == [1] and s4.used == 512 * 1024**2 and calls[0][0] is real_buf

    # 5) <=768 MiB (512 MiB) rejected if free+cached-768 < 512.
    s5, o5 = run_cuda(512 * 1024**2, free_mb=400, cached_mb=800)
    assert empty_calls == [] and s5.used == 0 and calls[0][0] is o5


def test_tra176a_oom_fallback_leaves_source_clean(monkeypatch):
    """torch.OutOfMemoryError during workspace empty_like falls back safely to out."""
    calls = []
    monkeypatch.setattr(workspace, 'rocm', _fake_rocm(calls))
    monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)

    def _raise_oom(*args, **kwargs):
        raise torch.OutOfMemoryError('simulated OOM')

    monkeypatch.setattr(workspace.torch, 'empty_like', _raise_oom)
    source = workspace._Source('L2', torch.empty(1), 'ctx')
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    out = torch.zeros(1, 16, 512, dtype=torch.bfloat16)
    state = workspace._ChunkReads(source, (4,), 2)
    state.chunks = [(0, 1, 1, 4)]
    tok = workspace._scope.set(state)
    try:
        workspace._gather(out, torch.empty(1), torch.tensor([4], dtype=torch.int32), None, bt, 64, 0, False, 4)
    finally:
        workspace._scope.reset(tok)
    assert len(calls) == 1 and calls[0][0] is out
    assert state.buffer is None
    assert source.used == 0 and source.buffers == {}


def test_tra176a_multisource_switch_and_scope_exit_release_buffers(monkeypatch):
    """Check buffer ownership on source replacement and final pages release."""
    monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)
    calls = []
    monkeypatch.setattr(workspace, 'rocm', _fake_rocm(calls))
    monkeypatch.setattr(workspace, 'get_forward_context', lambda: NS(attn_metadata='ctx'))
    workspace._native_reader.cache_clear()

    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    swa = torch.empty(1)
    q = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    output = torch.zeros_like(q)
    kv_buf = torch.zeros(1, 8, 512, dtype=torch.bfloat16)
    swa_meta = NS(
        num_prefill_tokens=2,
        num_decodes=0,
        prefill_seq_lens=torch.tensor([8], dtype=torch.int32),
        prefill_seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        get_prefill_chunk_plan=lambda **kw: [(0, 1, 2, 8)],
    )
    meta = {'bt': bt, 'bs': 64, 'gl': torch.tensor([2], dtype=torch.int32)}

    pages = PrefillPages({}, {'L2': (0, False), 'L8': (1, False)}, has_cached_prefix=True)
    with prefill_pages_scope(pages):
        pages.finish_transfer('L2')
        l2 = NS(compressed_cache_prefix='L2', _use_aiter_sparse_mla=False, is_kv_source=True,
                compress_ratio=2, _kv_buf=kv_buf, _max_gather_len=8)
        assert workspace.try_prepared_prefill(l2, q, None, torch.ones(2), swa, output, meta, swa_meta, None)
        calls.clear()
        assert len(pages.prepared_kv_source.buffers) == 1
        buf_l2_ref = weakref.ref(next(iter(pages.prepared_kv_source.buffers.values()))[0])
        assert buf_l2_ref() is not None

        # Switching to L8 drops L2's buffer immediately before L8 returns.
        pages.finish_transfer('L8')
        l8 = NS(compressed_cache_prefix='L8', _use_aiter_sparse_mla=False, is_kv_source=True,
                compress_ratio=2, _kv_buf=kv_buf, _max_gather_len=8)
        assert workspace.try_prepared_prefill(l8, q, None, torch.ones(2), swa, output, meta, swa_meta, None)
        assert buf_l2_ref() is None
        calls.clear()
        assert len(pages.prepared_kv_source.buffers) == 1
        buf_l8_ref = weakref.ref(next(iter(pages.prepared_kv_source.buffers.values()))[0])
        assert buf_l8_ref() is not None

    del pages
    assert buf_l8_ref() is None
    workspace._native_reader.cache_clear()


def test_allocation_rejection_is_scoped_to_one_source_and_layout(monkeypatch):
    """Do not repeatedly try an OOM or count fragmented slack for a large buffer."""
    monkeypatch.delenv('HCU_DSV41_PREFILL_KV_BUDGET_MB', raising=False)
    source = workspace._Source('L2', torch.empty(1), 'ctx')
    other = workspace._Source('L2', torch.empty(1), 'ctx')
    old = _LogicalOut(torch.zeros(1), 1116 * 1024**2)
    old.is_cuda = True
    free = [2651]
    attempts = []

    def allocate(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise torch.OutOfMemoryError('fragmented')
        return 'ok'

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free[0] * 1024**2, 64 * 1024**3))
    monkeypatch.setattr(torch, 'empty_like', allocate)
    alloc = workspace._alloc_source_buffer
    assert alloc(source, old, 'a') == (None, 0)
    free[0] += 1
    assert alloc(source, old, 'a') == (None, 0) and not attempts
    assert alloc(source, old, 'b') == (None, 0) and len(attempts) == 1
    assert alloc(source, old, 'b') == (None, 0) and len(attempts) == 1
    assert alloc(source, old, 'c') == ('ok', 1116 * 1024**2)
    assert alloc(other, old, 'a') == ('ok', 1116 * 1024**2)
