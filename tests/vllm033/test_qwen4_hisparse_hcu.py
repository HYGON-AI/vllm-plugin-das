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
    hot = torch.zeros((68, page + 1, width), dtype=torch.uint8, device=device)[:, :page]
    hot[1].copy_(host[page:2 * page])
    view = SimpleNamespace(attention_cache=hot, block_size=page)
    reader = QsaPhysicalReader(view, rows, 2, "fp8_e5m2")

    def gpu(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    ids = gpu([0] * rows)
    state = gpu([0])
    source = gpu([list(range(1, 40))])
    resident = gpu([[1] + [0] * 38])
    table = gpu([list(range(2, 66))])
    mapped = torch.full((1, 4096), -1, dtype=torch.int32, device=device)
    lru = torch.arange(4096, device=device, dtype=torch.int16).unsqueeze(0)
    logical = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    physical, slots, src, dst = (torch.empty_like(logical) for _ in range(4))
    copies, counts = torch.empty_like(ids), torch.empty_like(ids)
    q = torch.randn(rows, 16, 256, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    scale = torch.tensor(1.0, device=device)

    def run():
        ops.hisparse_resolve_residency(
            host, hot, table, logical, slots, mapped, lru, state, 4096, 4096,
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
