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
    from hcu_adapter.kernels import hisparse
    from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader, select_hisparse_ops

    torch.manual_seed(143)
    device = "cuda"
    page, width, rows, topk = 64, 1024, 4, 2051
    resolve, gather = select_hisparse_ops(device, 10752, topk, rows)
    core = torch.ops._C_cache_ops
    if resolve is getattr(hisparse, "_private_resolve", None):
        companion = getattr(torch.ops.hcu_hisparse, "hisparse_gather_compact", None)
        expected = companion if callable(companion) else core.hisparse_gather_compact
        resolver_name = "hcu_hisparse"
    else:
        assert resolve is core.hisparse_resolve_residency
        expected = core.hisparse_gather_compact
        resolver_name = "_C_cache_ops"
    assert gather is expected
    print(f"HiSparse resolver={resolver_name} gather={gather}")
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
        resolve(
            host, hot, table, logical, slots, mapped, lru, state, 10752, rows * topk,
            attention_indices=physical, attention_block_stride=page, request_ids=ids,
            host_block_table=source, host_block_size=page, valid_counts=counts,
            swap_host_physical_rows=src, swap_device_physical_rows=dst, swap_counts=copies,
            device_block_table=resident, device_block_size=page,
        )
        gather(host, hot, src, dst, copies)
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

@pytest.mark.parametrize("padding", [None, 0, 1, 32])
@torch.inference_mode()
def test_qwen4_hisparse_core_handle(padding):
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
    stride = (page + (padding or 0)) * width
    hot = torch.zeros(66 * stride, device="cuda", dtype=torch.uint8)
    binding = dict(byte_offset=0, block_stride=stride, num_blocks=66, block_size=page)
    runtime.bind_host_cache(host)
    runtime.bind_hot_cache(hot, block_table=gpu([list(range(2, 66))]), **binding)
    runtime.request_state_indices = gpu([0])
    handle.bind_cache(hot, block_table=gpu([[1, 0, 0]]), slot_mapping=gpu([page]), **binding)
    handle.host_block_table = gpu([[1, 2, 3]])
    metadata = SimpleNamespace(
        num_actual_tokens=1, num_decode_tokens=1, num_reqs=1, max_query_len=1,
        req_id_per_token=gpu([0]), block_size=page, query_start_loc=gpu([0, 1]),
    )
    handle.prepare_group_for_batch(metadata)
    query = torch.zeros((1, 16, 256), device="cuda", dtype=torch.bfloat16)
    logical = gpu([[0, page] + [-1] * (topk - 2)])
    original = logical.clone()
    out = torch.empty_like(query)
    scale = torch.tensor(1., device="cuda")
    if padding is None:
        reader = QsaPhysicalReader(runtime.hot, 1, 2, "fp8_e5m2")
        reader.decode(handle, query, logical, metadata, out, scale, scale)
    else:
        from flash_attn import sparse_gqa_paged_attn_fp8_func
        from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

        from hcu_vllm_das.attention.qwen4_core_hisparse import attend

        group = HiSparseMLAIndexGroup(
            logical_topk_indices=torch.empty_like(logical),
            physical_topk_indices=torch.empty_like(logical),
            valid_topk_counts=torch.empty_like(logical[:, 0]),
            side_stream=torch.Stream(device="cuda"),
            logical_topk_ready=torch.Event(), physical_topk_ready=torch.Event(),
            has_indexer=False, caches=[handle],
        )
        layer = SimpleNamespace(
            index_group=group, hisparse_cache=handle, topk_indices_buffer=logical,
            num_kv_heads=2, head_dim=256, kv_cache_dtype="fp8_e5m2",
            impl=SimpleNamespace(_hcu_qsa_reader=sparse_gqa_paged_attn_fp8_func),
            _k_scale=scale, _v_scale=scale,
        )
        attend(layer, query, metadata, out, metadata.req_id_per_token)
    torch.testing.assert_close(logical, original)
    torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
    assert runtime.index_group.shared_topk.swap_counts.item() == 1
    if padding is not None:
        host[3 * page].view(torch.float8_e5m2).fill_(2.0)
        graph = torch.cuda.CUDAGraph()
        runtime.begin_forward()
        with torch.cuda.graph(graph):
            attend(layer, query, metadata, out, metadata.req_id_per_token)
        logical[:, 1] = 2 * page
        for copies in (1, 0):
            graph.replay()
            torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
            assert runtime.index_group.shared_topk.swap_counts.item() == copies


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

    # V2 drops the profiling graph and its small cache before binding the
    # production cache. An unrelated live cache cannot supersede this one.
    real_cache = torch.zeros((7, 2, 1120, 512), device=dev, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="live cache"):
        hot.bind(real_cache)
    del graph, cache
    hot.bind(real_cache)
    assert hot.mapped.eq(-1).all()
    assert hot.stats.eq(0).all()
    assert hot.host.shape[0] == 7 * 1120 + 1


@pytest.mark.parametrize("slots", [2, 3, 4], ids=["pure-overflow", "mixed-overflow", "mixed-stage"])
@torch.inference_mode()
def test_long_prefills_reuse_resident_pages_without_cross_request_reads(slots):
    from flash_attn import sparse_gqa_paged_attn_fp8_func as read
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    torch.manual_seed(133)
    device = torch.device("cuda", torch.cuda.current_device())
    page = 2176
    host = QsaHostCache(slots, 8256, 4, device, resident_size=page)
    host.logical_page = page
    descriptor = torch.empty((5, 2, 1, 512), device=device, dtype=torch.uint8)
    host.bind(descriptor)
    full = torch.randn(5, page, 2, 512, device=device).to(torch.float8_e5m2).view(torch.uint8)
    host.host[:-1].copy_(full.reshape(-1, 1024))
    prefix = int(slots > 2)
    start = 4 * prefix
    pages = [[2, 4], [3, 1]]
    main = SimpleNamespace(
        num_actual_tokens=start + 1024,
        block_table=torch.tensor([[1, 0]] * prefix + pages, dtype=torch.int32, device=device),
    )
    raw = SimpleNamespace(
        max_seq_len=2 * page,
        seq_lens=torch.tensor([4] * prefix + [2 * page, page + 512], dtype=torch.int32,
                              device=device),
    )
    if prefix:
        raw._hcu_prefill_suffix = (1, start, 3, 2 * page)
    scale = torch.tensor(1.0, device=device)
    # The MMAC reader sees twelve padded query heads per KV head.
    q = torch.randn(1024, 24, 256, device=device, dtype=torch.bfloat16)
    indices = torch.randint(page + 512, (1024, 2051), device=device, dtype=torch.int32)
    ids = torch.arange(2, device=device, dtype=torch.int32).repeat_interleave(512) + prefix
    args = dict(k_scale=scale, v_scale=scale, kv_cache_dtype="fp8_e5m2")
    expected = torch.empty_like(q)
    read(q, *full.chunk(2, -1), indices, main.block_table, ids, out=expected, **args)
    actual = torch.empty_like(q)
    # Keep both prompts in a single launch. A per-request split changes
    # the 24-head reduction even when the copied FP8 bytes are identical.
    k, v, table = host.prefill(main, indexer=raw)
    assert k.data_ptr() == host.alias.data_ptr()
    staged = host.prefill_suffix(main, raw, start)
    if slots == 4:
        first, (k, v, table) = staged
        assert first == 1
        ids = ids - first
        assert k.data_ptr() == host.stage.data_ptr()
        assert torch.equal(host.stage.view(4, page, 2, 512), full[[2, 4, 3, 1]])
    else:
        assert staged is None
    read(q, k, v, indices, table, ids, out=actual, **args)
    assert torch.equal(actual, expected)


@torch.inference_mode()
def test_qwen4_host_descriptor_prefill_overwrite_and_graph():
    from vllm.v1.kv_cache_interface import AttentionSpec

    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache

    device = torch.device("cuda", torch.cuda.current_device())
    page = 1120
    host = QsaHostCache(2, 8256, 4, device, resident_size=2 * page)
    spec = AttentionSpec(block_size=page, tokens_per_state=1, num_kv_heads=2, head_size=256,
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
def test_core_hisparse_mtp3_full_union_changes_padding_on_replay():
    from vllm.config.attention import HiSparseConfig
    from vllm.v1.hisparse import runtime as core

    from hcu_vllm_das.attention.hisparse_group import build_index_group

    device = torch.device("cuda", torch.cuda.current_device())
    topk, rows, page, width = 2051, 4, 64, 512
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=rows - 1, max_num_new_slots_for_drafting=0,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=rows),
    )

    def build(config, device):
        handle = core.create_hisparse_cache_handle(
            config, topk, is_index_group_leader=True, row_width=width,
            kv_dtype=torch.uint8, device=device,
        )
        return SimpleNamespace(cache=lambda _: handle)

    group = build_index_group(build, cfg, topk, device=device)
    handle = group.cache(0)
    runtime = handle.runtime
    assert runtime.max_union_rows == rows * topk
    pages = (runtime.hot_buffer_stride + page - 1) // page
    host = torch.empty((pages + 1) * page, width, dtype=torch.uint8, pin_memory=True)
    host.random_()
    hot = torch.zeros_like(host, device=device)
    mapping = torch.arange(1, pages + 1, dtype=torch.int32, device=device).view(1, -1)
    runtime.bind_host_cache(host)
    binding = dict(byte_offset=0, block_stride=width * page, num_blocks=pages + 1,
                   block_size=page)
    runtime.bind_hot_cache(hot.flatten(), block_table=mapping, **binding)
    runtime.request_state_indices = torch.zeros(1, dtype=torch.int32, device=device)
    reqs = torch.zeros(rows, dtype=torch.int32, device=device)
    handle.bind_cache(hot.flatten(), block_table=torch.zeros_like(mapping),
                      slot_mapping=reqs, **binding)
    logical = torch.arange(rows * topk, dtype=torch.int32, device=device).view(rows, topk)
    valid = torch.tensor([rows], dtype=torch.int32, device=device)

    def step():
        runtime.begin_forward()
        return handle.resolve_residency(
            reqs, mapping, logical, block_size=page, num_valid_rows=valid,
            return_valid_counts=True,
        )

    physical, counts = step()
    copies = runtime.index_group.shared_topk.swap_counts
    assert copies.sum().item() == rows * topk
    assert counts.tolist() == [topk] * rows
    torch.testing.assert_close(hot[physical.long()].cpu(), host[page:page + rows * topk].view(
        rows, topk, width))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        physical, counts = step()
    valid.fill_(rows - 1)
    logical.add_(1)
    graph.replay()
    assert copies.sum().item() == 0
    assert counts.tolist() == [topk] * (rows - 1) + [0]
    assert torch.all(physical[-1] == -1)
    valid.fill_(rows)
    graph.replay()
    assert copies.sum().item() == 1
    assert counts.tolist() == [topk] * rows
    torch.testing.assert_close(hot[physical.long()].cpu(), host[page + 1:page + 1 + rows * topk].view(
        rows, topk, width))
