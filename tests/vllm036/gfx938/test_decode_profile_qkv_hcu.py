# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""gfx938 allocator profiling and native Q/KV numerical regressions."""
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import fp4_indexer_lightop, qkv_split

pytestmark = pytest.mark.hcu


def _require_gfx938():
    assert torch.version.hip is not None and torch.cuda.is_available(), 'requires HCU'
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    assert arch.split(':', 1)[0] == 'gfx938', f'requires gfx938, got {arch}'


def test_zero_starts_cache_preserves_real_capture_allocation_and_replay(monkeypatch):
    _require_gfx938()
    device = torch.device('cuda', torch.cuda.current_device())
    cache = {}
    monkeypatch.setattr(fp4_indexer_lightop, '_ZERO_STARTS_CACHE', cache)

    def capture(rows):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            assert torch.cuda.is_current_stream_capturing()
            starts = fp4_indexer_lightop._zero_starts(rows, device)
            result = starts.clone()
        return graph, starts, result

    cold_graph, cold, cold_result = capture(2)
    assert cache == {} and cold.shape == (2,)
    warm = fp4_indexer_lightop._zero_starts(2, device)
    pool, = cache[device]
    assert pool.shape == (4096,)
    hit_graph, hit, hit_result = capture(1)
    assert hit.data_ptr() == warm.data_ptr() == pool.data_ptr()
    growth_graph, grown, growth_result = capture(4097)
    assert grown.shape == (4097,) and grown.data_ptr() != pool.data_ptr()
    assert len(cache[device]) == 1 and cache[device][0] is pool
    for graph, starts, result in ((cold_graph, cold, cold_result),
                                  (hit_graph, hit, hit_result),
                                  (growth_graph, grown, growth_result)):
        for _ in range(2):
            if starts is not hit:
                starts.fill_(11)
            result.fill_(7)
            graph.replay()
            torch.cuda.synchronize()
            assert result.dtype == torch.int32 and torch.count_nonzero(result) == 0
    eager_growth = fp4_indexer_lightop._zero_starts(4097, device)
    assert [buf.numel() for buf in cache[device]] == [4096, 8192]
    assert cache[device][0] is pool
    assert eager_growth.shape == (4097,)
    assert eager_growth.data_ptr() != pool.data_ptr()


@torch.inference_mode()
def test_zero_starts_graph_input_survives_eager_growth_without_python_views(monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef

    _require_gfx938()
    device = torch.device('cuda', torch.cuda.current_device())
    monkeypatch.setattr(fp4_indexer_lightop, '_ZERO_STARTS_CACHE', {})

    def capture(rows):
        warm = fp4_indexer_lightop._zero_starts(rows, device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            starts = fp4_indexer_lightop._zero_starts(rows, device)
            result = starts.clone()
        assert warm.data_ptr() == starts.data_ptr()
        # execute() hands a temporary slice to the selector. Do not let the
        # test itself keep a view or the backing tensor alive after capture.
        return graph, result, StorageWeakRef(starts.untyped_storage())

    graphs = [capture(4), capture(4097)]
    fp4_indexer_lightop._zero_starts(8193, device)
    for graph, result, storage in graphs:
        assert not storage.expired(), 'Graph input storage expired after eager growth'
        for _ in range(2):
            result.fill_(7)
            graph.replay()
            assert torch.count_nonzero(result) == 0


@torch.inference_mode()
def test_profile_peak_covers_32768_row_lazy_rotation_on_hcu(monkeypatch):
    _require_gfx938()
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
    _require_gfx938()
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

    args = [q, kv, split_cache, slots, positions, cos_sin]
    assert qkv_split.supported(*args)
    for i, tensor in enumerate(args):
        negative = args.copy()
        negative[i] = torch._neg_view(tensor)
        assert not qkv_split.supported(*negative)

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


def test_qkv_preflight_propagates_oom_without_declining_device(monkeypatch):
    _require_gfx938()
    device = torch.device('cuda', torch.cuda.current_device())

    def out_of_memory():
        raise torch.cuda.OutOfMemoryError('Q/KV preflight')

    monkeypatch.setattr(qkv_split, '_NATIVE_BUILD_MATCHES', False)
    monkeypatch.setattr(qkv_split, '_qualified_devices', set())
    monkeypatch.setattr(qkv_split, '_declined_devices', set())
    monkeypatch.setattr(qkv_split, '_native_op', out_of_memory)
    with pytest.raises(torch.cuda.OutOfMemoryError, match='Q/KV preflight'):
        qkv_split.qualify_qkv_split(device)
    assert device not in qkv_split._declined_devices
    assert device not in qkv_split._qualified_devices
