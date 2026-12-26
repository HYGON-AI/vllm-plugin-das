# SPDX-License-Identifier: Apache-2.0
"""Installed Host decoder Top-6/native parity and changed-input HIP Graph."""
import pytest
import torch

from tests.fixtures.v41_router_fusion import (
    _assert_topk_binding, _owned_host_layer, _TopKDispatchTrace, routing,
)

pytestmark = pytest.mark.hcu


@torch.inference_mode()
def test_packaged_host_decoder_bias_roundtrip_against_native(routing, monkeypatch):
    if (not torch.cuda.is_available() or torch.version.hip is None
            or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938'):
        pytest.skip('requires gfx938 and installed native router')
    from hcu_adapter.kernels import fused_topk_bias_384_triton as provider

    assert provider.TOPK_384_K6_CONTRACT_VERSION == 3, \
        'Top-6 numerical coverage requires the installed v3 provider'
    layer, _, _ = _owned_host_layer(routing, monkeypatch, use_installed=True)
    router = layer.ffn.experts.router
    _assert_topk_binding(routing, router, provider)
    # Replace the fixture's CPU native double with a counted real native leaf.
    # The provider wrappers also delegate to the installed implementations.
    trace = _TopKDispatchTrace(routing, provider, monkeypatch,
                              native=routing.native_fused)
    router.renormalize = True
    router.e_score_correction_bias = torch.zeros(384, device='cuda')
    router.e_score_correction_bias[:6] = 1.
    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, :5] = -16.
    logits[:, 5] = -14.
    hidden = torch.zeros(2, 4, device='cuda')

    def select(gating_output=logits):
        return router.select_experts(hidden, gating_output, torch.int32)

    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    with trace.expect(native=1, supported=0):
        expected_w, expected_ids = select()
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    with trace.expect(fused=1):
        weights, ids = select()
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(weights, expected_w, atol=1e-5, rtol=1e-5)

    # Real provider refusals must reach the saved native leaf. These contrasts
    # keep the dispatch assertions sensitive to admission as well as numerics.
    for rejected_logits in (logits.bfloat16(), logits.half(), torch._neg_view(logits)):
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
        with trace.expect(native=1, supported=0):
            rejected_w, rejected_ids = select(rejected_logits)
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
        with trace.expect(native=1, supported=1):
            fallback_w, fallback_ids = select(rejected_logits)
        assert torch.equal(fallback_ids, rejected_ids)
        torch.testing.assert_close(fallback_w, rejected_w, atol=0, rtol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with trace.expect(fused=1):
        with torch.cuda.stream(stream):
            select()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with trace.expect(fused=1):
        with torch.cuda.graph(graph, stream=stream):
            captured_w, captured_ids = select()
    # Replay executes captured kernels and does not re-enter Python dispatch.
    graph.replay()
    assert torch.equal(captured_ids, expected_ids)
    torch.testing.assert_close(captured_w, expected_w, atol=1e-5, rtol=1e-5)
    for offset in (0, 100, 378):
        logits.fill_(-24.)
        logits[:, offset:offset + 6] = -14.
        router.e_score_correction_bias.zero_()
        router.e_score_correction_bias[offset:offset + 6] = 1.
        graph.replay()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
        with trace.expect(native=1, supported=0):
            expected_w, expected_ids = select()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
        assert torch.equal(captured_ids, expected_ids)
        torch.testing.assert_close(captured_w, expected_w, atol=1e-5, rtol=1e-5)

    # Adjacent FP32 logits can round to the same sqrtsoftplus score on HIP.
    # The v2 kernel chose expert 6 instead of 5 in the first row.
    router.e_score_correction_bias.zero_()
    logits.fill_(-24.)
    logits[:, :5] = 6.
    logits[:, 5:7] = torch.tensor(
        [[-1.1223828792572021, -1.1223827600479126],
         [-1.1223827600479126, -1.1223828792572021]], device=logits.device)
    graph.replay()
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    with trace.expect(native=1, supported=0):
        expected_w, expected_ids = select()
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    with trace.expect(fused=1):
        weights, ids = select()
    for actual_w, actual_ids in ((weights, ids), (captured_w, captured_ids)):
        assert torch.equal(actual_ids, expected_ids)
        torch.testing.assert_close(actual_w, expected_w, atol=0, rtol=0)
