# SPDX-License-Identifier: Apache-2.0
"""Installed Host decoder Top-6/native parity and changed-input HIP Graph."""
import pytest
import torch

from tests.fixtures.v41_router_fusion import _owned_host_layer, routing

pytestmark = pytest.mark.hcu


@torch.inference_mode()
def test_packaged_host_decoder_bias_roundtrip_against_native(routing, monkeypatch):
    if (not torch.cuda.is_available() or torch.version.hip is None
            or torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx938'):
        pytest.skip('requires gfx938 and installed native router')
    from hcu_adapter.kernels import fused_topk_bias_384_triton as provider

    monkeypatch.setattr(routing.binding, 'optional_adapter_module',
                        lambda name: provider if 'fused_topk' in name else None)
    # Restore the real native routing leaf used for the rollback comparison.
    monkeypatch.setattr(routing.core, 'fused_topk_bias', routing.native_fused)
    layer, _, _ = _owned_host_layer(routing, monkeypatch)
    router = layer.ffn.experts.router
    router.renormalize = True
    router.e_score_correction_bias = torch.zeros(384, device='cuda')
    router.e_score_correction_bias[:6] = 1.
    logits = torch.full((2, 384), -24., device='cuda')
    logits[:, :5] = -16.
    logits[:, 5] = -14.
    hidden = torch.zeros(2, 4, device='cuda')

    def select():
        return router.select_experts(hidden, logits, torch.int32)

    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
    expected_w, expected_ids = select()
    monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
    weights, ids = select()
    assert torch.equal(ids, expected_ids)
    torch.testing.assert_close(weights, expected_w, atol=1e-5, rtol=1e-5)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        select()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_w, captured_ids = select()
    for offset in (0, 100, 378):
        logits.fill_(-24.)
        logits[:, offset:offset + 6] = -14.
        router.e_score_correction_bias.zero_()
        router.e_score_correction_bias[offset:offset + 6] = 1.
        graph.replay()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '0')
        expected_w, expected_ids = select()
        monkeypatch.setenv('HCU_VLLM_TOPK_384_K6', '1')
        assert torch.equal(captured_ids, expected_ids)
        torch.testing.assert_close(captured_w, expected_w, atol=1e-5, rtol=1e-5)


