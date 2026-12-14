# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from hcu_vllm_das.moe.ct_w4a8_runtime import get_ops
from hcu_vllm_das.moe.hy4_native_activation import quantize


@pytest.mark.parametrize('capacity,amplitude,stride', [(1024, 1., 1), (1152, 5., 2)])
@torch.inference_mode()
def test_native_bytes_scales_changed_graph_counts(capacity, amplitude, stride):
    if not torch.cuda.is_available():
        pytest.skip('HCU GPU required')
    torch.cuda.set_device(0)
    torch.manual_seed(121105)
    value = torch.randn(16, capacity, 4096, device='cuda', dtype=torch.bfloat16)
    value.mul_(amplitude)
    counts = torch.zeros(16 * stride, device='cuda', dtype=torch.int32)[::stride]
    counts.copy_(torch.tensor([0, 1, 16, 32, 48, 64, 80, 128,
                              12, 24, 96, 144, 40, 64, 200, 300], device='cuda'))
    for _ in range(3):
        quantize(value, counts, limit=10.)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, scales = quantize(value, counts, limit=10.)
    for hot_count in (300, capacity, 1):
        counts[-1] = hot_count
        value.copy_(torch.randn_like(value) * amplitude)
        output.fill_(127)
        scales.fill_(float('nan'))
        graph.replay()
        reference, reference_scales = get_ops().clamp_quant_ep(
            value, limit=10., mask_m=counts.contiguous(), expect_m=capacity)
        for expert, count in enumerate(counts.tolist()):
            assert torch.equal(output[expert, :count], reference[expert, :count])
            assert torch.equal(scales[expert, :count], reference_scales[expert, :count])
            assert bool(torch.isfinite(scales[expert, :count]).all())
