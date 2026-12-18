# SPDX-License-Identifier: Apache-2.0
"""Exact QSA expansion and graph/cold-compile regression tests (GPU required)."""
import importlib.util
import os
from pathlib import Path
import time

import pytest
import torch

SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/"
          "hcu_vllm_das/qwen4/low_latency_qsa_deterministic.py")
spec = importlib.util.spec_from_file_location("qsa_deterministic_capture_test", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def make_case(columns, nreq=54, pattern="ties", rows=9, salt=0):
    generator = torch.Generator().manual_seed(20261214 + columns + salt)
    scores = torch.randint(-4, 5, (rows, columns), generator=generator).float()
    if pattern == "all_equal":
        scores.fill_(1)
    elif pattern == "unique":
        scores = torch.rand((rows, columns), generator=generator)
    elif pattern == "infinities":
        scores[:, ::3] = -float("inf")
        scores[:, ::7] = float("inf")
    visible = torch.tensor([0, min(1, columns), min(511, columns),
                            min(512, columns), min(513, columns),
                            min(1025, columns), columns, columns, columns],
                           dtype=torch.int32)[:rows]
    if salt:
        visible = visible.roll(salt % rows)
    positions = visible.to(torch.int64) * 4 + (torch.arange(rows) + salt) % 4 - 1
    lengths = torch.full((nreq,), columns * 4 + 3, dtype=torch.int32)
    # Exercise a valid request whose sequence is shorter than selected indices.
    lengths[0] = max(1, columns * 2)
    requests = ((torch.arange(rows) + salt) % nreq).to(torch.int32)
    if rows >= 2:
        requests[-2:] = torch.tensor([-1, nreq])
    blocks = torch.zeros((rows, 512), dtype=torch.int32)
    expected = torch.full((rows, 2051), -1, dtype=torch.int32)
    for row in range(rows):
        count = int(visible[row])
        k = min(count, 512)
        if k:
            native = torch.topk(scores[row, :count], k, sorted=False).indices
            # Native order and native choice among equal scores are irrelevant.
            blocks[row, :k] = native.flip(0).to(torch.int32)
            stable = torch.argsort(scores[row, :count], descending=True, stable=True)[:k]
            chosen = stable.sort().values
            tokens = (chosen[:, None] * 4 + torch.arange(4)).reshape(-1)
            req = int(requests[row])
            length = int(lengths[req]) if 0 <= req < nreq else 0
            expected[row, :k * 4] = torch.where(tokens < length, tokens, -1).to(torch.int32)
        req = int(requests[row])
        length = int(lengths[req]) if 0 <= req < nreq else 0
        pos = int(positions[row])
        tail_start = ((pos + 1) // 4) * 4
        tail = torch.arange(tail_start, pos + 1)[:3]
        expected[row, k * 4:k * 4 + len(tail)] = torch.where(
            (tail >= 0) & (tail < length), tail, -1).to(torch.int32)
    inputs = [t.cuda() for t in (scores, visible, blocks, positions, lengths, requests)]
    return inputs, expected.cuda()


@pytest.mark.parametrize("columns", [1, 511, 512, 513, 16384, 32768,
                                      32769, 65000, 65536, 262144])
@pytest.mark.parametrize("pattern", ["ties", "all_equal", "unique", "infinities"])
def test_exact_reference(columns, pattern, monkeypatch):
    monkeypatch.setenv("HCU_QWEN4_QSA_PACKED_SCAN", "0")
    inputs, expected = make_case(columns, pattern=pattern)
    start = time.monotonic()
    actual = module.repair_expand(*inputs)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(f"EXACT columns={columns} pattern={pattern} wall_s={time.monotonic()-start:.3f}", flush=True)


@pytest.mark.parametrize("columns", [513, 32768])
def test_packed_reference(columns, monkeypatch):
    monkeypatch.setenv("HCU_QWEN4_QSA_PACKED_SCAN", "1")
    inputs, expected = make_case(columns)
    torch.testing.assert_close(module.repair_expand(*inputs), expected, rtol=0, atol=0)


def kernel_counts():
    return {name: sum(len(value[0]) for value in getattr(module, name).device_caches.values())
            for name in ["_repair_expand_kernel", "_packed_repair_expand_kernel",
                         "_repair_tile_counts_kernel", "_repair_tile_emit_kernel"]}


@pytest.mark.parametrize("columns,packed", [(513, "0"), (513, "1"), (65536, "0"), (262144, "0")])
def test_request_count_does_not_recompile(columns, packed, monkeypatch):
    monkeypatch.setenv("HCU_QWEN4_QSA_PACKED_SCAN", packed)
    baseline = None
    for nreq in [1, 2, 52, 54, 128]:
        inputs, expected = make_case(columns, nreq=nreq)
        actual = module.repair_expand(*inputs)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        counts = kernel_counts()
        if baseline is None:
            baseline = counts
        assert counts == baseline, (nreq, baseline, counts)
        print(f"NO_RECOMPILE columns={columns} packed={packed} nreq={nreq} caches={counts}", flush=True)


@pytest.mark.parametrize("columns,packed", [(513, "0"), (513, "1"), (65536, "0"), (262144, "0")])
def test_graph_replay_changed_metadata(columns, packed, monkeypatch):
    monkeypatch.setenv("HCU_QWEN4_QSA_PACKED_SCAN", packed)
    inputs, expected = make_case(columns)
    out = torch.empty_like(expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            module.repair_expand(*inputs, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        module.repair_expand(*inputs, out=out)
    # Update every input at its captured address, including request metadata.
    replacement, reference = make_case(columns, salt=17, pattern="unique")
    for target, value in zip(inputs, replacement):
        target.copy_(value)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference, rtol=0, atol=0)
    print(f"GRAPH_REPLAY columns={columns} packed={packed} exact=true", flush=True)


@pytest.mark.parametrize("columns", [513, 65536, 262144])
def test_strided_output_and_row_offsets(columns, monkeypatch):
    monkeypatch.setenv("HCU_QWEN4_QSA_PACKED_SCAN", "0")
    inputs, expected = make_case(columns, salt=5)
    backing = torch.full((len(expected) + 2, 2060), -777, device="cuda", dtype=torch.int32)
    out = backing[1:-1, 1:2052]
    module.repair_expand(*inputs, out=out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert (backing[0] == -777).all() and (backing[-1] == -777).all()
    assert (backing[1:-1, 0] == -777).all() and (backing[1:-1, 2052:] == -777).all()
