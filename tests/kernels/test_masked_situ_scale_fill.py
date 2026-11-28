# SPDX-License-Identifier: Apache-2.0
"""Padding scales must not affect the masked GEMM or graph replay."""

from __future__ import annotations

import pytest
import torch

from vllm_hcu.model_executor.layers.fused_moe.experts.masked_situ_quant import (
    masked_situ_mul_quant,
)

pytestmark = pytest.mark.hcu


def _device():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("a live HCU/ROCm device is required")
    return torch.device("cuda", 0)


@pytest.mark.parametrize("expected_m", [16, 32, 64])
@pytest.mark.parametrize("hidden", [768, 3072])
def test_padding_poison_and_changed_counts_graph(monkeypatch, expected_m, hidden):
    """Use real LightOP and W4A8 GEMM, including growing/shrinking masks."""
    from deepgemm import (
        m_grouped_w4a8_gemm_nt_masked_hipc as gemm,
        pack_w4a8_moe_hipc_weight,
        view_w4a8_moe_hipc_weight_n32_layout,
    )
    from lightop.activation import fuse_situ_mul_quant_ep

    device = _device()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_K3_MOE_SKIP_SCALE_FILL", "1")
    torch.manual_seed(528)
    experts, capacity, output_width = 3, 64, 3584
    x = torch.randn((experts, capacity, 2 * hidden), device=device,
                    dtype=torch.bfloat16)
    counts = torch.tensor([0, 1, 37], device=device, dtype=torch.int32)
    logical = torch.randint(-8, 8, (experts, output_width, hidden),
                            device=device, dtype=torch.int8)
    nibbles = (logical.to(torch.int16) & 15).reshape(
        experts, output_width, hidden // 2, 2)
    packed = ((nibbles[..., 0] << 4) | nibbles[..., 1]).to(torch.int8)
    scales = torch.rand((experts, output_width, 1), device=device) * .01 + .01
    pack_w4a8_moe_hipc_weight(packed)
    weights = (view_w4a8_moe_hipc_weight_n32_layout(packed), scales)
    out = torch.empty((experts, capacity, output_width), device=device,
                      dtype=torch.bfloat16)

    def run():
        q, scale = masked_situ_mul_quant(x, counts, 1.25, 2., expected_m)
        gemm((q, scale), weights, out, counts, expected_m)
        return q, scale

    for _ in range(2):
        run()
    with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
        actual_q, actual_scale = run()

    for live_counts in ([0, 1, 37], [64, 0, 1], [1, 53, 0], [0, 0, 0]):
        counts.copy_(torch.tensor(live_counts, device=device, dtype=torch.int32))
        x.mul_(.7).add_(.03)
        # Poison all padding in the captured storage. Valid rows must be
        # overwritten on replay even when an expert's count grows.
        actual_scale.fill_(float("nan"))
        actual_q.fill_(-117)
        out.fill_(float("nan"))
        graph.replay()
        reference_q, reference_scale = fuse_situ_mul_quant_ep(
            x, counts, 1.25, 2., expect_m=expected_m)
        reference = torch.empty_like(out)
        gemm((reference_q, reference_scale), weights, reference, counts, expected_m)
        torch.cuda.synchronize()
        for e, count in enumerate(live_counts):
            assert torch.equal(actual_q[e, :count], reference_q[e, :count])
            assert torch.equal(actual_scale[e, :count], reference_scale[e, :count])
            assert torch.isfinite(out[e, :count]).all()
            assert torch.equal(out[e, :count], reference[e, :count])
            assert torch.isnan(actual_scale[e, count:]).all()


def test_optimized_quant_has_no_scale_fill_launch(monkeypatch):
    """Count the real aten::full operation rather than infer launch savings."""
    device = _device()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    x = torch.randn((3, 64, 1536), device=device, dtype=torch.bfloat16)
    counts = torch.tensor([0, 3, 37], device=device, dtype=torch.int32)
    from lightop.activation import fuse_situ_mul_quant_ep

    fuse_situ_mul_quant_ep(x, counts, 1.25, 2., expect_m=16)
    masked_situ_mul_quant(x, counts, 1.25, 2., 16)
    for flag, expected_fills in (("0", 1), ("1", 0), (None, 0)):
        if flag is None:
            monkeypatch.delenv("VLLM_HCU_K3_MOE_SKIP_SCALE_FILL", raising=False)
        else:
            monkeypatch.setenv("VLLM_HCU_K3_MOE_SKIP_SCALE_FILL", flag)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            masked_situ_mul_quant(x, counts, 1.25, 2., 16)
        fills = sum(e.count for e in prof.key_averages() if e.key == "aten::full")
        assert fills == expected_fills
