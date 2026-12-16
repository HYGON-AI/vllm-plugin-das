"""Complete fallback dispatch/Graph checks, not an independent math oracle."""

import os
from types import SimpleNamespace

import pytest


pytestmark = pytest.mark.hcu


def _vendor_reference(prepared, *, hidden_states, w1, w2, topk_weights, topk_ids,
                      expert_map, w1_scale, w2_scale):
    """Call BoltOps directly with the EP8 contract and private replay inputs."""
    return prepared.function(
        hidden_states=hidden_states.clone(), w1=w1, w2=w2,
        topk_weights=topk_weights.clone(), topk_ids=topk_ids.clone(),
        activation='silu', apply_router_weight_on_input=False,
        use_fp8_w8a8=False, use_int8_w8a8=True, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=True,
        global_num_experts=256, expert_map=expert_map.clone(),
        w1_scale=w1_scale, w2_scale=w2_scale, w1_zp=None, w2_zp=None,
        a1_scale=None, a2_scale=None, block_shape=None,
        **prepared.options,
    )


@pytest.mark.parametrize('tokens', [1, 8, 16, 128, 1024])
def test_whole_call_matches_vendor_and_changed_input_graph(tokens):
    if os.environ.get('HCU_VLLM033_AITER_INT8_LIVE') != '1':
        pytest.skip('set HCU_VLLM033_AITER_INT8_LIVE=1 for device execution')
    import torch
    from hcu_vllm_das.moe import fused_moe_aiter as dispatch
    from hcu_vllm_das.moe.minimax_int8_boltops import prepare

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    assert architecture == 'gfx936', architecture
    torch.manual_seed(811)
    weight_up = torch.randint(-12, 13, (32, 3072, 3072), dtype=torch.int8).cuda()
    weight_down = torch.randint(-12, 13, (32, 3072, 1536), dtype=torch.int8).cuda()
    scale_up = (.0005 + torch.rand(32, 3072, 1) * .0015).cuda()
    scale_down = (.0005 + torch.rand(32, 3072, 1) * .0015).cuda()
    hidden = (torch.randn(tokens, 3072) * .2).bfloat16().cuda()
    ids = (96 + torch.arange(tokens * 8, dtype=torch.int32).reshape(tokens, 8) % 32).cuda()
    ids[:, ::2] = 0
    weights = torch.arange(1, 9, dtype=torch.float32).repeat(tokens, 1).cuda()
    weights /= weights.sum(-1, keepdim=True)
    mapping = torch.full((256,), -1, device='cuda', dtype=torch.int32)
    mapping[96:128] = torch.arange(32, device='cuda', dtype=torch.int32)
    quantization = SimpleNamespace(w1_scale=scale_up, w2_scale=scale_down)
    prepared = prepare()

    def forward():
        return dispatch._triton_fallback(hidden_states=hidden, w1=weight_up,
            w2=weight_down, topk_weights=weights, topk_ids=ids, activation='silu',
            global_num_experts=256, expert_map=mapping, quant_config=quantization,
            implementation=prepared)

    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward()
    original_mapping = mapping.clone()
    for wave in range(3):
        hidden.copy_((torch.randn_like(hidden.float()) * .2).bfloat16())
        if wave == 2:
            ids.zero_()
        else:
            ids.copy_((96 + torch.arange(tokens * 8, device='cuda', dtype=torch.int32)
                       .reshape(tokens, 8).add(wave * 7) % 32))
            ids[:, ::2] = 0
        original_input = hidden.clone()
        eager = _vendor_reference(
            prepared, hidden_states=hidden, w1=weight_up, w2=weight_down,
            topk_weights=weights, topk_ids=ids, expert_map=mapping,
            w1_scale=scale_up, w2_scale=scale_down,
        )
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output, eager, rtol=0, atol=0)
        assert torch.equal(hidden, original_input) and torch.equal(mapping, original_mapping)
        if wave == 2:
            assert not torch.count_nonzero(output)
        else:
            assert torch.count_nonzero(output)
