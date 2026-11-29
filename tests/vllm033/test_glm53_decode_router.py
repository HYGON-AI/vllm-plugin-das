# SPDX-License-Identifier: Apache-2.0
"""Check GLM-5.3 FP32 router projection and its native fallbacks."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.glm53_decode_router import EXPERTS, HIDDEN, MAX_ROWS, _bind_gate


@pytest.mark.parametrize("rows", range(1, MAX_ROWS + 1))
def test_glm53_decode_router_matches_native_in_graph(rows):
    if not torch.cuda.is_available():
        pytest.skip("GLM-5.3 decode router requires gfx938")
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx938":
        pytest.skip("GLM-5.3 decode router requires gfx938")

    device = torch.device("cuda", 0)
    rng = torch.Generator(device=device).manual_seed(530353 + rows)
    x = torch.randn((MAX_ROWS + 1, HIDDEN), generator=rng, device=device,
                    dtype=torch.bfloat16)
    weight = (torch.randn((EXPERTS, HIDDEN), generator=rng, device=device) / 64).bfloat16()
    bias = torch.randn(EXPERTS, generator=rng, device=device) / 40
    seen = []

    def original(hidden):
        seen.append(hidden.shape[0])
        return torch.mm(hidden, weight.T, out_dtype=torch.float32), None

    gate = SimpleNamespace(weight=weight, bias=None, out_dtype=torch.float32,
                           forward=original, allow_cublas_router_gemm=True,
                           _return=lambda logits: (logits, None))
    assert _bind_gate(gate)
    bound_forward = gate.forward
    assert _bind_gate(gate)
    assert gate.forward is bound_forward
    for _ in range(2):
        gate.forward(x[:rows])
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual, output_bias = gate.forward(x[:rows])
    for multiplier in (1, -1):
        x.mul_(multiplier)
        graph.replay()
        expected = torch.mm(x[:rows], weight.T, out_dtype=torch.float32)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-3)
        assert torch.equal((actual.sigmoid() + bias).topk(8).indices,
                           (expected.sigmoid() + bias).topk(8).indices)
    assert output_bias is None
    assert not seen

    gate.forward(x)
    gate.weight = weight.clone()
    gate.forward(x[:rows])
    assert seen == [MAX_ROWS + 1, rows]


def test_skinny_head_binding_is_idempotent_and_preserves_fallback():
    from unittest.mock import Mock

    from hcu_vllm_das.glm53_decode_lm_head import _bind_processor

    original = Mock()
    processor = SimpleNamespace(_apply_head=original)
    _bind_processor(processor)
    bound = processor._apply_head
    _bind_processor(processor)
    assert processor._apply_head is bound
    head, hidden = SimpleNamespace(), torch.ones(1, 4)
    assert bound(head, hidden) is original.return_value
    original.assert_called_once_with(head, hidden, None)
