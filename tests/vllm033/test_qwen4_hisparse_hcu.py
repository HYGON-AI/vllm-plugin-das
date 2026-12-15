# SPDX-License-Identifier: Apache-2.0
"""Real HIP resolver, pinned host gather and Qwen4 physical FP8 attention."""

from types import SimpleNamespace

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
