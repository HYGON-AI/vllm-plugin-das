# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from test_hy4_fused_routing import config, owned, tree

pytestmark = [pytest.mark.hcu, pytest.mark.gfx938]


@pytest.mark.parametrize('rows', [48, 66])
@torch.inference_mode()
def test_attached_router_preserves_changed_graph_padding(monkeypatch, rows):
    if not torch.cuda.is_available():
        pytest.skip('HCU GPU required')
    from vllm.forward_context import ForwardContext, override_forward_context
    torch.cuda.set_device(0)
    torch.manual_seed(121107 + rows)
    policy = owned()
    for key in ('VLLM_HCU_USE_CUSTOM_OPS', 'HCU_VLLM_HY4_FUSED_ROUTING',
                'VLLM_MOE_SKIP_PADDING'):
        monkeypatch.setenv(key, '1')
    root, layer, router = tree()
    root.cuda()
    router.e_score_correction_bias = layer.expert_bias
    monkeypatch.setattr(policy, 'enabled', lambda cfg: True)
    policy.attach(root, config())
    hidden = torch.randn(rows, 6144, device='cuda', dtype=torch.bfloat16)
    logits = torch.randn(rows, 256, device='cuda')
    padding = torch.arange(rows, device='cuda') >= rows - 6
    context = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={},
                             is_padding=padding)

    def route():
        return router.select_experts(hidden, logits, torch.int64)

    def check(weights, ids):
        # Core invalidates expert IDs; dispatch ignores weights for those IDs.
        assert bool((ids[padding] == -1).all())
        scores = logits[~padding].sigmoid()
        valid_ids = ids[~padding]
        expected_ids = (scores + layer.expert_bias).topk(8, dim=-1).indices
        assert torch.equal(valid_ids.sort(-1).values, expected_ids.sort(-1).values)
        expected_weights = scores.gather(-1, valid_ids)
        expected_weights = expected_weights / expected_weights.sum(-1, keepdim=True) * 2.827
        torch.testing.assert_close(weights[~padding], expected_weights, rtol=1e-5, atol=1e-6)

    with override_forward_context(context):
        for _ in range(3):
            check(*route())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            weights, ids = route()
        for remainder in range(3):
            logits.normal_()
            layer.expert_bias.normal_()
            padding.copy_(torch.arange(rows, device='cuda') % 3 == remainder)
            graph.replay()
            check(weights, ids)
