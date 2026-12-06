# SPDX-License-Identifier: Apache-2.0
"""Native selector parity and changed-length Graph replay on HCU gfx936."""

import os

import pytest
import torch

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(
    os.getenv("VLLM033_HCU_TEST") != "1", reason="requires a prepared HCU node",
)]


def _inputs():
    assert torch.version.hip and torch.cuda.is_available()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx936"
    generator = torch.Generator(device="cuda").manual_seed(42)
    query = torch.randn((6, 4, 128), generator=generator, device="cuda",
                        dtype=torch.bfloat16)
    cache = torch.randn((32, 64, 1, 128), generator=generator, device="cuda",
                        dtype=torch.bfloat16)
    pages = torch.randperm(32, generator=generator, device="cuda").to(torch.int32)
    pages = pages.reshape(2, 16)
    requests = torch.tensor([0, 0, 1, 1, 0, -1], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0, 32, 2602, 4094, 4094, -1], device="cuda")
    lengths = torch.tensor([4095, 4095], device="cuda", dtype=torch.int32)
    return query, cache, pages, requests, positions, lengths


def _same_tokens(actual, expected):
    # TopK order is unspecified; compare the entire selected multiset,
    # including causal tails and the number of padding entries.
    torch.testing.assert_close(actual.sort(dim=-1).values,
                               expected.sort(dim=-1).values, rtol=0, atol=0)


@pytest.mark.parametrize("strided", [False, True])
def test_native_selector_matches_core_across_requests_and_causal_tails(strided):
    from hcu_vllm_das.attention.qwen4_qsa import _load_vendor_selector
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens

    inputs = _inputs()
    expected = qsa_select_paged_tokens(*inputs, 2048, 4)
    storage = torch.empty((6, 4102 if strided else 2051), device="cuda",
                          dtype=torch.int32)
    out = storage[:, ::2] if strided else storage
    # The vendor ABI requires dense output. Production copies its result
    # into a caller's strided buffer; CPU wiring tests exercise that branch.
    result = _load_vendor_selector()(*inputs, 2048, 4, max_seq_len=None,
                                      out=None if strided else out)
    if strided:
        out.copy_(result)
    _same_tokens(out, expected)


def test_selector_graph_replays_with_longer_requests():
    from hcu_vllm_das.attention.qwen4_qsa import _load_vendor_selector
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens

    query, cache, pages, requests, positions, lengths = _inputs()
    positions.fill_(32)
    lengths.fill_(33)
    inputs = query, cache, pages, requests, positions, lengths
    select = _load_vendor_selector()
    out = torch.empty((6, 2051), device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            select(*inputs, 2048, 4, max_seq_len=None, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        select(*inputs, 2048, 4, max_seq_len=None, out=out)
    positions.copy_(torch.tensor([2602, 4094, 2602, 4094, 33, -1], device="cuda"))
    lengths.fill_(4095)
    expected = qsa_select_paged_tokens(*inputs, 2048, 4)
    graph.replay()
    torch.cuda.synchronize()
    _same_tokens(out, expected)


def test_core_selection_has_stable_native_reader_order_and_graph_replay():
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from hcu_vllm_das.attention.qwen4_qsa import _order_core_indices
    from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens

    inputs = list(_inputs())
    # Exclude the padded request; keep both requests and causal-tail padding.
    for index in (0, 3, 4):
        inputs[index] = inputs[index][:5]
    indices = qsa_select_paged_tokens(*inputs, 2048, 4)
    # The reader permits row strides but requires contiguous index columns.
    out = torch.empty((5, 2059), device="cuda", dtype=torch.int32)[:, :2051]
    ordered = _order_core_indices(indices, out)
    assert ordered is out
    _same_tokens(ordered, indices)
    assert not ((ordered[:, :-1] < 0) & (ordered[:, 1:] >= 0)).any()
    query = torch.randn((5, 4, 256), device="cuda", dtype=torch.bfloat16)
    keys = torch.randn((32, 256, 1, 256), device="cuda").to(torch.float8_e5m2)
    values = torch.randn_like(keys.float()).to(torch.float8_e5m2)
    scale = torch.ones(1, device="cuda")

    def read(selected):
        return sparse_gqa_paged_attn_fp8_func(
            query, keys, values, selected, inputs[2], inputs[3],
            k_scale=scale, v_scale=scale, kv_cache_dtype="fp8_e5m2",
        )

    expected = read(ordered)
    assert torch.isfinite(expected).all()
    for _ in range(5):
        current = qsa_select_paged_tokens(*inputs, 2048, 4)
        _same_tokens(current, indices)
        _order_core_indices(current, out)
        torch.testing.assert_close(read(out), expected, rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            read(_order_core_indices(indices, out))
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = read(_order_core_indices(indices, out))
    indices.copy_(indices.flip(-1))
    query.mul_(0.9)
    scale.fill_(0.75)
    eager = read(_order_core_indices(indices, out))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
