# SPDX-License-Identifier: Apache-2.0
"""Real HIP resolver, pinned host gather and Qwen4 physical FP8 attention."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytestmark = pytest.mark.hcu


@torch.inference_mode()
def test_qwen4_hisparse_e5m2_host_misses_and_replay():
    from hcu_adapter.kernels.hisparse import ensure_hisparse_ops
    from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader

    ensure_hisparse_ops()
    ops = torch.ops._C_cache_ops
    torch.manual_seed(143)
    device = "cuda"
    page, width, rows, topk = 64, 1024, 4, 2051
    host = torch.empty(40 * page, width, dtype=torch.uint8, pin_memory=True)
    host.copy_(torch.randn(host.shape).to(torch.float8_e5m2).view(torch.uint8))
    # Leave a gap between pages to exercise the real block stride.
    hot = torch.zeros((172, page + 1, width), dtype=torch.uint8, device=device)[:, :page]
    hot[1].copy_(host[page:2 * page])
    view = SimpleNamespace(attention_cache=hot, block_size=page)
    reader = QsaPhysicalReader(view, rows, 2, "fp8_e5m2")

    def gpu(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    ids = gpu([0] * rows)
    state = gpu([0])
    source = gpu([list(range(1, 40))])
    resident = gpu([[1] + [0] * 38])
    table = gpu([list(range(2, 170))])
    mapped = torch.full((1, 10752), -1, dtype=torch.int32, device=device)
    lru = torch.arange(10752, device=device, dtype=torch.int16).unsqueeze(0)
    logical = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    physical, slots, src, dst = (torch.empty_like(logical) for _ in range(4))
    copies, counts = torch.empty_like(ids), torch.empty_like(ids)
    q = torch.randn(rows, 16, 256, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    scale = torch.tensor(1.0, device=device)

    def run():
        ops.hisparse_resolve_residency(
            host, hot, table, logical, slots, mapped, lru, state, 10752, rows * topk,
            None, None, physical, page, ids, source, page, None, counts, src, dst,
            copies, resident, page, 0,
        )
        ops.hisparse_gather_compact(host, hot, src, dst, copies)
        reader.read(q, physical, out, scale, scale)

    logical[:, :2] = gpu([0, 64])
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for start in (128, 512):
        positions = [0, *range(start, start + 127)]
        logical[:, :128] = gpu(positions)
        q.normal_()
        graph.replay()
        torch.cuda.synchronize()
        assert copies.sum().item() == 127
        assert counts.tolist() == [128] * rows
        values = host[[page + p for p in positions]].view(torch.float8_e5m2)
        k, v = values.reshape(128, 2, 512).double().chunk(2, -1)
        k = k.repeat_interleave(8, 1).transpose(0, 1)
        v = v.repeat_interleave(8, 1).transpose(0, 1)
        scores = q.cpu().double().transpose(0, 1) @ k.transpose(1, 2) / 16
        expected = (scores.softmax(-1) @ v).transpose(0, 1)
        torch.testing.assert_close(out.cpu().double(), expected, atol=0.01, rtol=0.01)

@torch.inference_mode()
def test_qwen4_hisparse_core_handle():
    from hcu_adapter.kernels.hisparse import ensure_hisparse_ops
    from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader
    from vllm.v1.hisparse.runtime import (
        HiSparseCacheHandle, HiSparseRuntime, ResolvedHiSparseConfig,
    )

    ensure_hisparse_ops()
    page, width, topk = 64, 1024, 2051
    runtime = HiSparseRuntime(
        ResolvedHiSparseConfig(topk, 4096, topk), 1, width, torch.uint8, "cuda",
    )
    handle = HiSparseCacheHandle(runtime)

    def gpu(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    host = torch.zeros((4 * page, width), dtype=torch.uint8, pin_memory=True)
    host[2 * page].view(torch.float8_e5m2).fill_(1.0)
    hot = torch.zeros(66 * page * width, device="cuda", dtype=torch.uint8)
    binding = dict(byte_offset=0, block_stride=page * width, num_blocks=66, block_size=page)
    runtime.bind_source_cache(host)
    runtime.bind_hot_cache(hot, block_table=gpu([list(range(2, 66))]), **binding)
    runtime.request_state_indices = gpu([0])
    handle.bind_cache(hot, block_table=gpu([[1, 0, 0]]), slot_mapping=gpu([page]), **binding)
    handle.source_block_table = gpu([[1, 2, 3]])
    metadata = SimpleNamespace(
        num_actual_tokens=1, num_decode_tokens=1, num_reqs=1, max_query_len=1,
        req_id_per_token=gpu([0]), block_size=page, query_start_loc=gpu([0, 1]),
    )
    handle.prepare_group_for_batch(metadata)
    reader = QsaPhysicalReader(runtime.hot, 1, 2, "fp8_e5m2")
    query = torch.zeros((1, 16, 256), device="cuda", dtype=torch.bfloat16)
    logical = gpu([[0, page] + [-1] * (topk - 2)])
    original = logical.clone()
    out = torch.empty_like(query)
    scale = torch.tensor(1., device="cuda")
    reader.decode(handle, query, logical, metadata, out, scale, scale)
    torch.testing.assert_close(logical, original)
    torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
    assert runtime.index_group.shared_topk.swap_counts.item() == 1


@torch.inference_mode()
def test_qwen4_host_cache_replay_rewrite_and_padding():
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    dev = torch.device("cuda", torch.cuda.current_device())
    hot = QsaHostCache(2, 8256, 4, dev)
    cache = torch.zeros((5, 2, 1120, 512), device=dev, dtype=torch.uint8)
    slots = torch.tensor([1120, 2240, -1], device=dev)
    ids = torch.tensor([0, 1, 0], dtype=torch.int32, device=dev)
    table = torch.tensor([[1], [2]], dtype=torch.int32, device=dev)
    indices = torch.full((3, 2051), -1, device=dev, dtype=torch.int32)
    indices[:, 0] = 0
    q = torch.ones((3, 16, 256), device=dev, dtype=torch.bfloat16)
    scale = torch.tensor(1.0, device=dev)
    out = torch.empty_like(q)

    def forward():
        hot.publish(cache, slots)
        hot.decode(q, indices, ids, table, out, scale, scale)

    forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    for value in (2, 4):
        cache[1, :, 0].view(torch.float8_e5m2).fill_(value)
        cache[2, :, 0].view(torch.float8_e5m2).fill_(value + 1)
        graph.replay()
        torch.cuda.synchronize()
        assert hot.host[1120].view(torch.float8_e5m2).float().eq(value).all()
        assert out[0].eq(value).all()
        assert out[1].eq(value + 1).all()
        assert hot.stats[0].item() > 0
    # The next writes leave both selected physical rows untouched.
    slots[:2].add_(1)
    before = hot.stats[0].item()
    graph.replay()
    torch.cuda.synchronize()
    assert hot.stats[0].item() == before
    assert out[0].eq(4).all() and out[1].eq(5).all()

    # Simulate discarded weight-pool allocations without re-capturing.
    for tensor in (hot.hot, hot.table, hot.state, hot.lru, hot.mapped,
                   hot.reader.table, hot.reader.requests):
        tensor.zero_()
    for tensor in (hot.write_clock, hot.written, hot.checked):
        tensor.fill_(12345)
    hot.restore_after_wake()
    assert not any(t.any().item() for t in (hot.write_clock, hot.written, hot.checked))
    graph.replay()
    torch.cuda.synchronize()
    assert out[0].eq(4).all() and out[1].eq(5).all()

    # V2 drops the profiling graph and its small cache before binding the
    # production cache. An unrelated live cache cannot supersede this one.
    real_cache = torch.zeros((7, 2, 1120, 512), device=dev, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="live cache"):
        hot.bind(real_cache)
    del graph
    cache = None
    hot.bind(real_cache)
    assert hot.mapped.eq(-1).all()
    assert hot.stats.eq(0).all()
    assert hot.host.shape[0] == 7 * 1120 + 1


@torch.inference_mode()
def test_qwen4_host_descriptor_prefill_overwrite_and_graph():
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page = 1120
    host = QsaHostCache(2, 8256, 4, device, resident_size=2 * page)
    spec = FullAttentionSpec(block_size=page, num_kv_heads=2, head_size=256,
                             dtype=torch.uint8)
    reduced = host.offload_spec(spec)
    assert reduced.block_size == spec.block_size
    assert reduced.page_size_bytes == spec.page_size_bytes // page
    descriptor = torch.full((6, 2, 1, 512), 17, device=device, dtype=torch.uint8)
    host.bind(descriptor)
    meta = SimpleNamespace(
        max_seq_len=page + 1,
        block_table=torch.tensor([[5, 3, 0], [1, 0, 0]], device=device, dtype=torch.int32),
        seq_lens=torch.tensor([page + 1, 1], device=device, dtype=torch.int32),
    )
    slots = torch.tensor([5 * page + page - 1, 3 * page, page, -1], device=device)
    key = torch.randn((4, 2, 256), device=device, dtype=torch.bfloat16)
    value = torch.randn_like(key)
    scale = torch.tensor(1., device=device)
    baseline = torch.zeros((6, page, 2, 512), device=device, dtype=torch.uint8)

    def run():
        reshape_and_cache_e5m2(key, value, *host.mapped_views(), slots, scale, scale)
        host.invalidate(slots)
        host.prefill(meta)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(2):
        key.normal_()
        value.normal_()
        graph.replay()
        reshape_and_cache_e5m2(key, value, *baseline.chunk(2, -1), slots, scale, scale)
        torch.cuda.synchronize()
        expected = baseline.view(-1, 1024)[slots[:3]]
        resident_rows = torch.tensor([page - 1, page, 2 * page], device=device)
        assert torch.equal(host.stage[resident_rows], expected)
        assert torch.equal(host.host[slots[:3].cpu()], expected.cpu())
        assert descriptor.eq(17).all()
        pages = host.resident_table(meta.block_table)
        # Hot page 17 spans logical rows 1088-1151 across two 1120-token blocks.
        assert pages[0, 17].item() > 0
        assert pages[1, 0].item() > 0
        host.invalidate(slots[1:2])
        pages = host.resident_table(meta.block_table)
        assert pages[0, 16].item() > 0 and pages[0, 17].item() == 0
        assert host.resident_table(meta.block_table.flip(0))[0, 0].item() == 0
        meta.block_table[1, 0] = 2
        slots[2] = 2 * page

    logical = torch.full((2, 2051), -1, device=device, dtype=torch.int32)
    logical[0, 0] = page - 1
    logical[1, 0] = 0
    ids = torch.arange(2, device=device, dtype=torch.int32)
    query = torch.zeros((2, 16, 256), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(query)
    # Refresh both sides of page 17 before invalidating only request 1.
    host.prefill(meta)
    host.invalidate(torch.tensor([2 * page + 1, 2 * page + 2], device=device))
    host.decode(query, logical, ids, meta.block_table, out, scale, scale)
    assert host.stats[0].item() == 1
    values = expected[[0, 2]].view(torch.float8_e5m2).reshape(2, 2, 512)
    reference = values[:, :, 256:].bfloat16().repeat_interleave(8, 1)
    torch.testing.assert_close(out, reference, rtol=0, atol=0)

    # Beyond the window use the mapped source and the original block table.
    meta.max_seq_len = 2 * page + 1
    k, v, table = host.prefill(meta)
    assert k.data_ptr() == host.alias.data_ptr()
    assert v.shape == (6, page, 2, 256)
    assert table is meta.block_table


@torch.inference_mode()
def test_decode_receipt_needs_only_one_followup_prefill(monkeypatch):
    from hcu_vllm_das.attention import qwen4_host_cache as cache

    host = cache.QsaHostCache(1, 2112, 1, torch.device("cuda", torch.cuda.current_device()))
    profiling = torch.empty((2, 2, 1120, 512), dtype=torch.uint8, device="cuda")
    host.bind(profiling)
    host.begin_serving("qsa.39")
    serving = torch.empty_like(profiling)
    del profiling
    host.bind(serving)  # Rebinding resets counters but preserves the serving layer.
    logged = Event()
    log = Mock(side_effect=lambda *args: logged.set())
    monkeypatch.setattr(cache.logger, "info", log)
    host.report_once()  # Initial prefill, no misses yet.
    torch.cuda.synchronize()
    log.assert_not_called()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        host.stats[0].add_(3)
        host.stats[1].add_(7)
        host.report_once()  # Never schedule D2H during capture.
    graph.replay()
    host.report_once()
    assert logged.wait(timeout=5), "no receipt after the last prefill"
    assert log.call_args.args[1:] == (3, 7, "qsa.39")
    host.report_once()
    log.assert_called_once()


@torch.inference_mode()
def test_qwen4_prefill_borrows_idle_resident_pages_without_stale_hits():
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page = 1120
    host = QsaHostCache(4, 2112, 1, device, resident_size=2 * page)
    host.logical_page = page
    descriptor = torch.empty((7, 2, 1, 512), device=device, dtype=torch.uint8)
    host.bind(descriptor)
    for i, block in enumerate(host.host[:-1].view(7, page, 1024)):
        block.fill_(i)

    def batch(blocks, length):
        return SimpleNamespace(
            block_table=torch.tensor(blocks, dtype=torch.int32, device=device),
            max_seq_len=length,
            seq_lens=torch.full((len(blocks),), length, dtype=torch.int32, device=device),
        )

    short = batch([[1, 2], [3, 4]], 2 * page)
    long = batch([[1, 2, 5, 6], [4, 3, -1, -1]], 4 * page)
    long.seq_lens[1] = 2 * page
    host.prefill(short)
    k, v, table = host.prefill(long)
    assert k.data_ptr() == host.stage.data_ptr()
    assert table.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert k[4].eq(4).all() and v[5].eq(3).all()
    assert k[2].eq(5).all() and v[3].eq(6).all()
    # The second short request's pages were overwritten by the long one.
    assert not host.resident_table(short.block_table)[1].any()
    host.prefill(short)
    assert host.stage[2 * page].eq(3).all()
    assert host.resident_table(short.block_table)[1].gt(0).all()

    host.prefill(long)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        k, _, _ = host.prefill(long)
    host.host[5 * page].fill_(19)
    host.invalidate(torch.tensor([5 * page], device=device))
    graph.replay()
    assert k[2, 0].eq(19).all()
    assert k[5].eq(3).all()


@pytest.mark.parametrize(
    "requests, columns",
    [
        pytest.param(1, 4, id="source-table-too-narrow"),
        pytest.param(2, 5, id="resident-pool-too-small"),
    ],
)
@torch.inference_mode()
def test_qwen4_prefill_falls_back_to_mapped_kv(requests, columns):
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page = 1120
    host = QsaHostCache(4, 2112, 1, device, resident_size=2 * page)
    host.logical_page = page
    descriptor = torch.empty((11, 2, 1, 512), device=device, dtype=torch.uint8)
    host.bind(descriptor)
    assert host.tags.numel() == 8

    # Five pages per request. Only the second case exceeds the eight-page pool.
    length = 4 * page + 1
    table = torch.arange(1, requests * columns + 1, device=device, dtype=torch.int32)
    meta = SimpleNamespace(
        block_table=table.view(requests, columns),
        max_seq_len=length,
        seq_lens=torch.full((requests,), length, dtype=torch.int32, device=device),
    )
    k, v, original = host.prefill(meta)
    mapped_k, mapped_v = host.mapped_views()
    assert k.data_ptr() == mapped_k.data_ptr()
    assert v.data_ptr() == mapped_v.data_ptr()
    assert original is meta.block_table


@torch.inference_mode()
def test_prefix_hit_reads_only_selected_rows_without_touching_stage(monkeypatch):
    from flash_attn import sparse_gqa_paged_attn_fp8_func as read
    from hcu_vllm_das.attention import qwen4_stage
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page, rows = 2176, 8
    host = QsaHostCache(4, 8256, 4, device, resident_size=2 * page)
    host.logical_page = page
    descriptor = torch.empty((10, 2, 1, 512), device=device, dtype=torch.uint8)
    host.bind(descriptor)
    full = torch.randn(10, page, 2, 512, device=device).to(torch.float8_e5m2).view(torch.uint8)
    host.host[:-1].copy_(full.reshape(-1, 1024))
    table = torch.arange(8, 0, -1, device=device, dtype=torch.int32)[None]
    length = 7 * page + rows
    meta = SimpleNamespace(max_seq_len=length, max_query_len=rows, block_table=table,
                           seq_lens=torch.tensor([length], device=device, dtype=torch.int32))
    tags = host.tags.clone()
    with monkeypatch.context() as patch:
        patch.setattr(qwen4_stage, "stage_rows", lambda *args: pytest.fail("unexpected KV copy"))
        k, v, source = host.prefill(meta)
    assert k.data_ptr() == host.mapped_views()[0].data_ptr()
    assert source is table and torch.equal(tags, host.tags)
    q = torch.randn(rows, 16, 256, device=device, dtype=torch.bfloat16)
    ids = torch.zeros(rows, dtype=torch.int32, device=device)
    indices = torch.randint(length, (rows, 2051), device=device, dtype=torch.int32)
    indices[:, 0], indices[:, 1] = 0, length - 1
    scale = torch.tensor(1.0, device=device)
    args = {"k_scale": scale, "v_scale": scale, "kv_cache_dtype": "fp8_e5m2"}
    expected, actual = torch.empty_like(q), torch.empty_like(q)
    read(q, *full.chunk(2, -1), indices, table, ids, out=expected, **args)
    read(q, k, v, indices, source, ids, out=actual, **args)
    assert torch.equal(actual, expected)
    # Nine rows can touch more than the eight pages: retain normal staging.
    meta.max_query_len = 9
    assert host.prefill(meta)[0].data_ptr() == host.stage.data_ptr()


@torch.inference_mode()
def test_short_prefill_stages_eight_pages_despite_long_decode():
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page = 2176
    host = QsaHostCache(4, 8256, 4, device, resident_size=2 * page)
    host.logical_page = page
    host.bind(torch.empty((9, 2, 1, 512), device=device, dtype=torch.uint8))
    host.host.zero_()
    host.host[8 * page].fill_(37)
    table = torch.zeros((2, 91), dtype=torch.int32, device=device)
    table[1, :8] = torch.arange(1, 9, device=device)
    meta = SimpleNamespace(
        max_seq_len=196608, block_table=table,
        seq_lens=torch.tensor([196608, 16384], dtype=torch.int32, device=device),
    )
    k, v, remap = host.prefill(meta, 1, seq_bound=16384)
    assert k.data_ptr() == host.stage.data_ptr()
    assert remap.shape == (1, 8)
    assert (k[7, 0] == 37).all() and (v[7, 0] == 37).all()


@torch.inference_mode()
def test_hisparse_overflow_refreshes_layers_without_polluting_decode(monkeypatch):
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm.v1.worker import workspace

    device = torch.device("cuda", torch.cuda.current_device())
    page = 2176
    spec = FullAttentionSpec(block_size=page, num_kv_heads=2, head_size=256,
                             dtype=torch.uint8)
    manager = workspace.WorkspaceManager(device)
    monkeypatch.setattr(workspace, "_manager", manager)
    descriptor = torch.empty((5, 2, 1, 512), device=device, dtype=torch.uint8)
    hosts = [QsaHostCache(2, 8256, 4, device, resident_size=page) for _ in range(2)]
    for i, host in enumerate(hosts):
        host.offload_spec(spec, 3 * page)
        host.bind(descriptor)
        for j, block in enumerate(host.host[:-1].view(5, page, 1024)):
            block.fill_(10 * i + j)
        host.stage.fill_(79)
        host.tags.fill_(-1)
    manager.lock()
    a, b = hosts
    assert a.overflow is b.overflow is not None
    meta = SimpleNamespace(
        max_seq_len=4 * page,
        seq_lens=torch.tensor([4 * page, 2 * page + 1], device=device),
        block_table=torch.tensor([[0, 1, 2, 3], [4, 1, 3, 0]], device=device,
                                 dtype=torch.int32),
    )
    for host, offset in [(a, 0), (b, 10), (a, 0)]:
        k, v, table = host.prefill(meta, 1, seq_bound=2 * page + 1)
        assert k.data_ptr() == host.overflow.rows.data_ptr()
        assert table.tolist() == [[0, 1, 2]]
        for col, block in enumerate((4, 1, 3)):
            assert k[col].eq(offset + block).all() and v[col].eq(offset + block).all()
        assert host.stage.eq(79).all() and host.tags.eq(-1).all()

    # Neither a too-wide prompt nor a different stream may borrow this storage.
    mapped = a.mapped_views()[0].data_ptr()
    assert a.prefill(meta, 0, 1)[0].data_ptr() == mapped
    assert a.prefill(meta)[0].data_ptr() == mapped
    with torch.cuda.stream(torch.cuda.Stream()):
        assert a.prefill(meta, 1, seq_bound=3 * page)[0].data_ptr() == mapped
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        k, _, _ = a.prefill(meta, 1, seq_bound=3 * page)
        copied = k[4, 0].clone()
    assert k.data_ptr() == mapped
    graph.replay()
    assert copied.eq(4).all()


@torch.inference_mode()
def test_hisparse_long_prefills_share_stage_without_cross_request_reads():
    from flash_attn import sparse_gqa_paged_attn_fp8_func as read
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    torch.manual_seed(133)
    device = torch.device("cuda", torch.cuda.current_device())
    page = 2176
    host = QsaHostCache(2, 8256, 4, device, resident_size=page)
    host.logical_page = page
    descriptor = torch.empty((5, 2, 1, 512), device=device, dtype=torch.uint8)
    host.bind(descriptor)
    full = torch.randn(5, page, 2, 512, device=device).to(torch.float8_e5m2).view(torch.uint8)
    host.host[:-1].copy_(full.reshape(-1, 1024))
    meta = SimpleNamespace(
        max_seq_len=2 * page,
        seq_lens=torch.tensor([2 * page, page + 512], dtype=torch.int32, device=device),
        block_table=torch.tensor([[2, 4], [3, 1]], dtype=torch.int32, device=device),
    )
    scale = torch.tensor(1.0, device=device)
    q = torch.randn(1024, 16, 256, device=device, dtype=torch.bfloat16)
    indices = torch.randint(page + 512, (1024, 2051), device=device, dtype=torch.int32)
    ids = torch.arange(2, device=device, dtype=torch.int32).repeat_interleave(512)
    args = dict(k_scale=scale, v_scale=scale, kv_cache_dtype="fp8_e5m2")
    expected = torch.empty_like(q)
    read(q, *full.chunk(2, -1), indices, meta.block_table, ids, out=expected, **args)
    actual = torch.empty_like(q)
    for i, rows in enumerate((slice(0, 512), slice(512, 1024))):
        k, v, table = host.prefill(meta, i, i + 1)
        assert k.data_ptr() == host.stage.data_ptr()
        read(q[rows], k, v, indices[rows], table, ids[rows] - i, out=actual[rows], **args)
    assert torch.equal(actual, expected)


@pytest.fixture
def qsa_provider(monkeypatch):
    from hcu_vllm_das.attention import qwen4_qsa as provider

    attention = provider.qsa.Qwen4ExpQSAAttention
    impl = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    for owner, name in (
        (attention, "__init__"), (attention, "get_kv_cache_spec"),
        (provider.QSAIndexer, "_fused_prepare"), (provider.QSAIndexer, "_select"),
        (impl, "forward_qsa"), (impl, "do_kv_cache_update"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    monkeypatch.setattr(provider.qwen4_graph_dispatch, "install", lambda *_: None)
    provider.install()
    return provider


@pytest.mark.parametrize("offload", [True, False])
@torch.inference_mode()
def test_fused_prepare_matches_device_kv_on_replay(qsa_provider, offload, monkeypatch):
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_QSA_FUSED_PREPARE", "flash_attn")
    monkeypatch.delenv("VLLM_HCU_QSA_PREPARE_DIR", raising=False)
    # Probe the installed wheel without changing the process-wide cached choice.
    prepare = qsa_provider._load_e5m2_fused_prepare.__wrapped__()
    if prepare is None:
        pytest.skip("FlashAttention wheel lacks the optional native QSA prepare")
    select, _ = qsa_provider._load_vendor_qsa()
    torch.manual_seed(14613)
    device = torch.device("cuda", torch.cuda.current_device())
    n, page = 4096, 2176

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device)

    def norm(size):
        return SimpleNamespace(weight=rand(size), variance_epsilon=1e-6)

    host = QsaHostCache(2, 8256, 4, device, resident_size=page if offload else 0)
    full = torch.zeros(3, 2, page, 512, dtype=torch.uint8, device=device)
    cache = torch.full_like(full[:, :, :1], 17) if offload else torch.zeros_like(full)
    if offload:
        host.logical_page = page
    host.bind(cache)
    host.host.zero_()
    pos = torch.arange(n, device=device)
    axes = pos.repeat(3, 1)
    slots = page + pos
    theta = torch.randn(n, 32, device=device)
    rope = torch.cat((theta.cos(), theta.sin()), 1).bfloat16()
    raw = SimpleNamespace(
        num_actual_tokens=n, logical_positions=pos.int(),
        slot_mapping=torch.where(pos >= n - 8, 8 + pos % 8, -1),
        block_table=torch.tensor([[1]], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, n], device=device, dtype=torch.int32),
    )
    groups = pos[:n // 4]
    comp = SimpleNamespace(
        slot_mapping=torch.where((pos + 1) % 4 == 0, pos // 4, -1),
        k_work_metadata=torch.stack((torch.zeros_like(groups), groups), 1).int(),
    )
    projected, keys = rand(n, 640).split([512, 128], 1)
    qkv = rand(n, 9216)
    scale = torch.ones(1, device=device)
    shared = dict(head_dim=256, kv_cache_dtype="fp8_e5m2", q_norm=norm(256),
                  k_norm=norm(256), _k_scale=scale, _v_scale=scale)
    native = SimpleNamespace(impl=SimpleNamespace(), kv_cache=full, **shared)
    backed = SimpleNamespace(impl=SimpleNamespace(_hcu_hisparse=host), kv_cache=cache, **shared)
    common = dict(
        index_n_heads=4, index_head_dim=128, compress_ratio=4,
        rotary_emb=SimpleNamespace(cos_sin_cache=rope, mrope_section=(11, 11, 10)),
        q_layernorm=norm(128), k_layernorm=norm(128),
        _hcu_e5m2_fused_prepare=prepare,
    )

    def indexer():
        return SimpleNamespace(
            **common,
            raw_key_cache=SimpleNamespace(
                kv_cache=torch.zeros(2, 8, 1, 140, dtype=torch.bfloat16, device=device),
                cache_rope_positions=True,
            ),
            compressed_key_cache=SimpleNamespace(
                kv_cache=torch.zeros(3, page // 4, 1, 128, dtype=torch.bfloat16, device=device),
            ),
        )

    ref, actual = indexer(), indexer()
    comp_table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    req_ids = torch.zeros(n, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([n], device=device, dtype=torch.int32)

    def topk(outputs):
        index_q, _, _, compressed, _ = outputs
        selected = select(index_q, compressed, comp_table, req_ids, pos, seq_lens,
                          token_topk=2048, compress_ratio=4, deterministic=True)
        assert selected.shape == (n, 2051)
        assert (selected[-1] >= 0).sum().item() == 2048
        return selected.sort(dim=-1).values

    def run(idx, layer):
        q, (main, gate) = qsa_provider.QSAIndexer._fused_prepare(
            idx, projected, keys, axes, raw, comp, layer, qkv, slots, None,
        )
        return q, main, gate, idx.compressed_key_cache.kv_cache, idx.raw_key_cache.kv_cache

    def check(outputs):
        expected = run(ref, native)
        torch.cuda.synchronize()
        for a, b in zip(outputs, expected, strict=True):
            assert torch.equal(a, b)
        assert torch.equal(topk(outputs), topk(expected))
        assert torch.equal(host.host[:-1].view(3, page, 2, 512), full.transpose(1, 2).cpu())
        if offload:
            assert cache.eq(17).all()
        else:
            assert torch.equal(cache, full)

    check(run(actual, backed))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run(actual, backed)
    for _ in range(2):
        projected.normal_()
        keys.normal_()
        qkv.normal_()
        graph.replay()
        check(outputs)


@pytest.mark.parametrize("lengths", [(4, 512), (4, 4, 512, 1024), (4, 8, 512), (4, 4, 4, 4, 512)])
@torch.inference_mode()
def test_mixed_reader_separates_staging_from_batch_rounding(qsa_provider, lengths):
    from itertools import accumulate

    from flash_attn import sparse_gqa_paged_attn_fp8_func as read
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    torch.manual_seed(14613)
    device = torch.device("cuda", torch.cuda.current_device())
    page, n = 2176, sum(lengths)
    first = next(i for i, count in enumerate(lengths) if count > 4)
    offsets = tuple(accumulate(lengths, initial=0))
    contexts = [196608] * first + [16384] * (len(lengths) - first)
    width = (max(contexts) + page - 1) // page
    table = torch.zeros(len(lengths), width, device=device, dtype=torch.int32)
    ids = torch.empty(n, device=device, dtype=torch.int32)
    indices = torch.empty(n, 2051, device=device, dtype=torch.int32)
    blocks = 1  # Physical page zero is reserved.
    for req, (count, length) in enumerate(zip(lengths, contexts, strict=True)):
        pages = (length + page - 1) // page
        table[req, :pages] = torch.arange(blocks, blocks + pages, device=device)
        blocks += pages
        rows = slice(offsets[req], offsets[req + 1])
        ids[rows] = req
        # Causal indices spanning the whole prefix, with no duplicate keys.
        end = torch.arange(length - count + 1, length + 1, device=device)
        indices[rows] = end[:, None] * torch.arange(2051, device=device) // 2051
    full = torch.empty(blocks, page, 2, 512, dtype=torch.uint8, device=device)
    for chunk in full.split(8):
        chunk.copy_(torch.randn_like(chunk, dtype=torch.bfloat16).to(torch.float8_e5m2)
                    .view(torch.uint8))
    host = QsaHostCache(32, 8256, 4, device, resident_size=4352)
    host.logical_page = page
    descriptor = torch.full((blocks, 2, 1, 512), 17, device=device, dtype=torch.uint8)
    host.bind(descriptor)
    host.host[:-1].copy_(full.view(-1, 1024))
    host.invalidate(torch.arange(page, page + n, device=device))
    raw = SimpleNamespace(
        num_actual_tokens=n, _hcu_hisparse_split=(first, offsets[first:]),
        _hcu_prefill_bounds=tuple(contexts[first:]),
    )
    meta = SimpleNamespace(
        max_seq_len=max(contexts), max_query_len=max(lengths), num_actual_tokens=n,
        block_table=table, seq_lens=torch.tensor(contexts, device=device, dtype=torch.int32),
    )
    scale = torch.ones(1, device=device)
    layer = SimpleNamespace(
        _k_scale=scale, _v_scale=scale, topk_indices_buffer=indices,
        indexer=SimpleNamespace(_metadata=lambda: (raw, raw)),
    )
    impl = SimpleNamespace(
        _hcu_qsa_reader=read, _hcu_hisparse=host, head_size=256, kv_cache_dtype="fp8_e5m2",
        alibi_slopes=None, sinks=None, sliding_window=(-1, -1),
    )
    q = torch.randn(n, 16, 256, device=device, dtype=torch.bfloat16)
    k, v = full.chunk(2, -1)
    args = dict(k_scale=scale, v_scale=scale, kv_cache_dtype="fp8_e5m2")
    split, whole, actual = (torch.empty_like(q) for _ in range(3))
    read(q, k, v, indices, table, ids, out=whole, **args)
    cut = offsets[first]
    read(q[:cut], k, v, indices[:cut], table, ids[:cut], out=split[:cut], **args)
    for req in range(first, len(lengths)):
        rows = slice(offsets[req], offsets[req + 1])
        read(q[rows], k, v, indices[rows], table[req:req + 1], ids[rows] - req,
             out=split[rows], **args)
    gathered = None
    for _ in range(2):
        qsa_provider.qsa.Qwen4ExpQSAFlashAttentionImpl.forward_qsa(
            impl, layer, q, None, None, descriptor, meta, actual, ids,
        )
        # Identical calls must match exactly, including a second read from the LRU.
        assert torch.equal(actual, split)
        if gathered is None:
            gathered = host.stats[0].item()
            assert gathered > 0
        else:
            assert host.stats[0].item() == gathered
        assert descriptor.eq(17).all()
    # A different batch shape can select a different reduction tree.
    for req, count in enumerate(lengths):
        rows = slice(offsets[req], offsets[req + 1])
        if count >= 512:
            assert torch.equal(split[rows], whole[rows])
        else:
            torch.testing.assert_close(split[rows], whole[rows], rtol=0, atol=2**-9)


@torch.inference_mode()
def test_lazy_expiry_recycled_slots_and_idle_states_replay():
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache
    from hcu_vllm_das.attention.qwen4_stage import expire_active

    dev = torch.device("cuda", torch.cuda.current_device())
    host = QsaHostCache(4, 8256, 4, dev, resident_size=128)
    host.logical_page = 64
    desc = torch.empty((6, 2, 1, 512), device=dev, dtype=torch.uint8)
    host.bind(desc)
    ids = torch.tensor([2, -1, 2, 0], device=dev, dtype=torch.int32)
    slots = torch.tensor([67, -1, 67, 129], device=dev)

    def run():
        host.invalidate(slots)
        expire_active(host.mapped, host.written, host.checked, host.write_clock, ids)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Another request rewrites a speculative row shared by four states.
    host.mapped[:, 0] = 67
    host.mapped[:, 1] = 68
    host.mapped[:, -1] = 129
    graph.replay()
    assert host.mapped[:, 0].tolist() == [-1, 67, -1, 67]
    assert host.mapped[:, -1].tolist() == [-1, 129, -1, 129]
    assert host.mapped[:, 1].eq(68).all()
    # Repopulating after a miss must not treat the old write as a new write.
    host.mapped[2, 0] = 67
    slots.fill_(70)
    ids.fill_(2)
    graph.replay()
    assert host.mapped[2, 0].item() == 67
    ids.fill_(1)
    graph.replay()
    assert host.mapped[1, 0].item() == host.mapped[1, -1].item() == -1
    assert host.mapped[1, 1].item() == 68
    # Recycle the same physical slot once more during replay.
    ids.fill_(2)
    slots.fill_(67)
    graph.replay()
    assert host.mapped[2, 0].item() == -1
