# SPDX-License-Identifier: Apache-2.0
"""Shared VERIFY projections must agree with the unfused path at BF16 boundaries."""

from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das.parallel import minimax31_w8a8_fused as fused

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.gfx938,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.fixture
def device():
    dev = torch.device("cuda", torch.cuda.current_device())
    if not fused.supports_w8a8_fusion(dev):
        pytest.skip("shared VERIFY requires gfx938")
    return dev


def test_rescale_down_bf16_tie(device):
    # Grouping the FP32 scales rounds the same dot to 0.96875.
    acc = torch.full((6144, 128), 45659, device=device, dtype=torch.int32)
    tokens = torch.full((128, 1), 1 / 127, device=device, dtype=torch.float32)
    channels = torch.full((6144, 1), 0.0027, device=device, dtype=torch.float32)
    actual = fused._rescale_down_output(acc, tokens, channels)
    assert actual.is_contiguous() and actual.dtype == torch.bfloat16
    assert torch.all(actual == 0.97265625)


@pytest.mark.parametrize("rows", [64, 80, 96, 128, 144])
@torch.inference_mode()
def test_shared_verify_matches_reference_on_graph_replay(device, rows):
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm,
    )
    from vllm.models.minimax_m3.amd.ops.swiglu_oai import swiglu_oai_split

    rng = torch.Generator(device=device).manual_seed(8002)
    kernel = fused.VerifyTransposeInt8Kernel.__new__(fused.VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj")

    def projection(width):
        return SimpleNamespace(
            weight=torch.randint(
                -127, 128, (6144, width), dtype=torch.int8, device=device, generator=rng
            ).t(),
            weight_scale=torch.rand((6144, 1), device=device, generator=rng) * 0.0005,
            scheme=SimpleNamespace(kernel=kernel),
            tp_size=1,
            bias=None,
            gather_output=False,
            input_is_parallel=True,
        )

    mlp = SimpleNamespace(
        gate_up_proj=projection(6144),
        down_proj=projection(3072),
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    x = torch.randn((rows, 6144), device=device, generator=rng, dtype=torch.bfloat16)
    assert fused.shared_w8a8_kernels(mlp, x[:-1]) is None
    assert fused.shared_w8a8_kernels(mlp, x[:48]) is None
    assert kernel.supports_input(mlp.gate_up_proj, x) == (rows == 128)
    up, down = fused.shared_w8a8_kernels(mlp, x)

    def reference(layer, inputs):
        from vllm import _custom_ops as ops

        q, scales, _ = ops.scaled_int8_quant(inputs, None, None, symmetric=True)
        return triton_scaled_mm(
            q,
            layer.weight,
            scale_a=scales,
            scale_b=layer.weight_scale,
            out_dtype=x.dtype,
        ).contiguous()

    def check(y, count):
        gate = reference(mlp.gate_up_proj, x[:count])
        act = swiglu_oai_split(gate, alpha=1.702, beta=1.0, limit=7.0)
        expected = reference(mlp.down_proj, act)
        assert y.shape == x.shape and y.is_contiguous() and y.dtype == x.dtype
        torch.testing.assert_close(y[:count], expected, rtol=0, atol=0)

    def run():
        gate = fused.project_shared_gate_up(mlp, x, up)
        return fused.project_shared_down(mlp, gate, down)

    check(run(), rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    x.normal_(generator=rng)
    x[0].zero_()
    graph.replay()
    check(out, min(rows, 80))
