# SPDX-License-Identifier: Apache-2.0
"""Native decode lengths preserve row bounds without a standalone clamp."""
import json
import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.mark.parametrize("next_n", [1])
@pytest.mark.parametrize("layout", ["request", "row", "matrix", "strided"])
def test_native_lengths_match_legacy_without_clamp(next_n, layout):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("HCU required")
    from vllm_hcu.v1.attention.ops import rocm_aiter_mla_sparse as M
    att = M._get_lightop_attention()
    device = "cuda"
    base = torch.tensor([1311, 1537, 2048, 2301, 3072, 3584, 4000, 4096],
                        device=device, dtype=torch.int32)
    rows = base.numel() * next_n
    if layout == "request":
        lengths = base
    else:
        lengths = base[:, None] - next_n + 1 + torch.arange(next_n, device=device)
        if layout != "matrix":
            lengths = lengths.reshape(-1)
        if layout == "strided":
            storage = torch.empty(lengths.numel() * 2, device=device, dtype=torch.int64)
            storage[::2] = lengths
            lengths = storage[::2]
    # Unique, nonnegative logits match the scorer's value domain. Descending
    # scores make the expected selected set independent of native output order.
    logits = torch.arange(4096, 0, -1, device=device, dtype=torch.float32)
    logits = logits.expand(rows, -1).contiguous() / 4096
    reference = torch.full((rows, 1024), -1, device=device, dtype=torch.int32)
    actual = torch.full_like(reference, -1)
    row_ends = M._decode_row_ends_from_seq_lens(lengths, next_n, rows)
    att.top_k_per_row_decode(logits, 1, row_ends.to(torch.int32), reference,
                            rows, logits.stride(0), logits.stride(1), 1024)
    M._lightop_topk_indices_decode(logits, lengths, next_n, actual, 1024)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.sort().values, reference.sort().values,
                               rtol=0, atol=0)
    # Check against mathematical row bounds, not just the previous wrapper.
    for row, end in enumerate(row_ends.tolist()):
        end = min(max(end, 0), 4096)
        expected = torch.full((1024,), -1, dtype=torch.int32)
        expected[:min(end, 1024)] = torch.arange(min(end, 1024), dtype=torch.int32)
        torch.testing.assert_close(actual[row].sort().values.cpu(), expected.sort().values,
                                   rtol=0, atol=0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        M._lightop_topk_indices_decode(logits, lengths, next_n, actual, 1024)
    assert not any("aten::clamp" in e.key for e in prof.key_averages())
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        M._lightop_topk_indices_decode(logits, lengths, next_n, actual, 1024)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.sort().values, reference.sort().values,
                               rtol=0, atol=0)


@pytest.mark.parametrize("batch", [1, 4, 16])
def test_sparse_scorer_128k_to_topk_capture_and_replay(batch, tmp_path):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("HCU required")
    from vllm_hcu.v1.attention.ops import rocm_aiter_mla_sparse as M
    torch.manual_seed(1128)
    device = "cuda"
    heads, pages, block, width = 32, 128, 64, 600000
    q = (torch.randn(batch, 1, heads, 128, device=device) * .2).to(torch.float8_e4m3fn)
    kv = torch.empty(pages, block, 1, 132, device=device, dtype=torch.uint8)
    kv[..., :128] = (torch.randn(pages, block, 1, 128, device=device) * .2).to(
        torch.float8_e4m3fn).view(torch.uint8)
    kv[..., 128:] = torch.ones(pages, block, 1, 1, device=device,
                              dtype=torch.float32).view(torch.uint8)
    weights = torch.rand(batch, heads, device=device)
    lengths = torch.full((batch,), 131072, device=device, dtype=torch.int32)
    table = (torch.arange(width // block, device=device, dtype=torch.int32)
             .remainder(pages).repeat(batch, 1))
    actual = torch.full((batch, 1024), -1, device=device, dtype=torch.int32)
    reference = torch.full_like(actual, -1)
    att = M._get_lightop_attention()

    def pipeline():
        values = M._sparse_mask_decode_logits(q, kv, weights, lengths, table)
        M._lightop_topk_indices_decode(values, lengths, 1, actual, 1024)
        return values

    values = pipeline()
    ends = M._decode_row_ends_from_seq_lens(lengths, 1, batch)
    att.top_k_per_row_decode(values, 1, ends, reference, batch,
                            values.stride(0), values.stride(1), 1024)
    torch.cuda.synchronize()
    assert torch.all(actual >= 0) and torch.all(actual < 131072)
    # Repeated physical KV pages create tied scores. Compare selected scores
    # instead of assuming deterministic ordering or tie-breaking in native top-k.
    torch.testing.assert_close(
        values.gather(1, actual.long()).sort().values,
        values.gather(1, reference.long()).sort().values, rtol=0, atol=0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
            captured = pipeline()
    assert not any("aten::clamp" in e.key for e in prof.key_averages())
    for length in [131072, 65536]:
        lengths.fill_(length)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.all(actual >= 0) and torch.all(actual < length)
        ends = M._decode_row_ends_from_seq_lens(lengths, 1, batch)
        att.top_k_per_row_decode(captured, 1, ends, reference, batch,
                                captured.stride(0), captured.stride(1), 1024)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            captured.gather(1, actual.long()).sort().values,
            captured.gather(1, reference.long()).sort().values, rtol=0, atol=0)

    if batch == 4:
        lengths.fill_(131072)
        report = {}
        for mode in ("legacy", "fixed"):
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA]) as prof:
                values = M._sparse_mask_decode_logits(q, kv, weights, lengths, table)
                if mode == "legacy":
                    ends = M._decode_row_ends_from_seq_lens(lengths, 1, batch)
                    att.top_k_per_row_decode(values, 1, ends, reference, batch,
                                            values.stride(0), values.stride(1), 1024)
                else:
                    M._lightop_topk_indices_decode(values, lengths, 1, actual, 1024)
                torch.cuda.synchronize()
            trace = tmp_path / (mode + ".json")
            prof.export_chrome_trace(str(trace))
            events = json.loads(trace.read_text())["traceEvents"]
            kernels = [e["name"] for e in events if e.get("cat") == "kernel"]
            # Positive collection checks prevent an empty GPU trace from being
            # mistaken for successful clamp removal.
            assert any("paged_mqa_logits_grouped_native_fp8_kernel" in n for n in kernels)
            assert any("topKPerRowDecode" in n for n in kernels)
            report[mode] = dict(kernels=len(kernels), clamp=sum("launch_clamp_scalar" in n for n in kernels), trace=str(trace))
        assert report["legacy"]["clamp"] == 1
        assert report["fixed"]["clamp"] == 0
        (tmp_path / "clamp_comparison.json").write_text(json.dumps(report, indent=2))
        print("GPU_TRACE_EVIDENCE", json.dumps(report), flush=True)
