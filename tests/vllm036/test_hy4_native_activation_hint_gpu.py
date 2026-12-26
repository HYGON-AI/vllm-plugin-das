# SPDX-License-Identifier: Apache-2.0
"""Native quantization remains exact under changed Graph inputs and row counts."""
import pytest
import torch

from hcu_vllm_das.hy4_ll_experts import native_activation_ops
from hcu_vllm_das.moe.ct_w4a8_runtime import get_ops

pytestmark = [pytest.mark.hcu, pytest.mark.gfx938]


@pytest.mark.parametrize('amplitude', [1., 5.])
@pytest.mark.parametrize('limit', [10., 5.])
@torch.inference_mode()
def test_native_activation_hint_graph_matches_vendor(amplitude, limit):
    if not torch.cuda.is_available():
        pytest.skip('HCU GPU required')
    torch.cuda.set_device(0)
    torch.manual_seed(121104)
    value = torch.randn(16, 1152, 4096, device='cuda', dtype=torch.bfloat16)
    value.mul_(amplitude)
    counts = torch.tensor([0, 1, 16, 32, 48, 64, 80, 128,
                           12, 24, 96, 144, 40, 64, 200, 300],
                          device='cuda', dtype=torch.int32)
    native = get_ops()
    private = native_activation_ops(native)

    def run():
        return private.clamp_quant_ep(value, limit=limit, mask_m=counts, expect_m=1152)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        quant, scale = run()

    for hot_count in (300, 1152, 1):
        counts[-1] = hot_count
        value.copy_(torch.randn_like(value) * amplitude)
        quant.fill_(127)
        scale.fill_(float('nan'))
        graph.replay()
        reference, reference_scale = native.clamp_quant_ep(
            value, limit=limit, mask_m=counts, expect_m=1152)
        scale_rows = scale.reshape(16, 1152, -1)
        reference_rows = reference_scale.reshape(16, 1152, -1)
        for expert, count in enumerate(counts.tolist()):
            assert torch.equal(quant[expert, :count], reference[expert, :count])
            assert torch.equal(scale_rows[expert, :count], reference_rows[expert, :count])
            assert bool(torch.isfinite(scale_rows[expert, :count]).all())
