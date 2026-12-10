"""Native DeepSeek TP8-local FP8 MoE geometry, independent FP32 QDQ and Graph."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as functional

from hcu_vllm_das.moe import aiter_fp8 as api

pytestmark = pytest.mark.hcu
TOKENS = (1, 4, 16, 64, 128, 256, 512, 1024, 8192)


def quantize_dequantize(values):
    values = values.float()
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
    return (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale


@pytest.fixture(scope="module")
def weights():
    assert torch.version.hip and torch.cuda.is_available()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    free, total = torch.cuda.mem_get_info()
    assert free > total * 0.9, "The standalone test requires an unoccupied device"
    torch.manual_seed(20261210)
    raw = (
        torch.randn(256, 512, 7168, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        torch.randn(256, 7168, 256, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        torch.full((256, 512, 1), 7168 ** -0.5, device="cuda"),
        torch.full((256, 7168, 1), 256 ** -0.5, device="cuda"),
    )
    problem = api.Problem(1, 256, 512, 7168, 7168, 8, torch.bfloat16,
                          architecture="gfx938")
    selected = api.get_config(problem, use_shuffle=True, solution_type=None)
    prepared = api.prepare_weights(*raw, selected)
    return raw, prepared, problem


def inputs(tokens):
    hidden = torch.randn(tokens, 7168, device="cuda", dtype=torch.bfloat16)
    indices = torch.rand(tokens, 256, device="cuda").topk(8, dim=-1).indices.int()
    routing = torch.randn(tokens, 8, device="cuda").softmax(dim=-1)
    return hidden, routing, indices


def reference(hidden, routing, indices, raw):
    quantized_input = quantize_dequantize(hidden)
    result = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in indices.unique().tolist():
        rows, slots = torch.where(indices == expert)
        projected = quantized_input[rows] @ raw[0][expert].float().t()
        projected = (projected * raw[2][expert].flatten()).bfloat16().float()
        gate, up = projected.chunk(2, dim=-1)
        activated = quantize_dequantize((functional.silu(gate) * up).bfloat16())
        down = activated @ raw[1][expert].float().t()
        down = down * raw[3][expert].flatten()
        result.index_add_(0, rows, down * routing[rows, slots, None])
    return result.bfloat16()


def assert_numerics(actual, expected):
    assert torch.isfinite(actual).all() and actual.abs().max() > 0
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative < 0.02, f"relative L2={relative.item()} exceeds the fixed 0.02 gate"


@pytest.mark.parametrize("tokens", TOKENS)
def test_native_asm_matches_independent_fp32_reference(weights, tokens):
    raw, prepared, problem = weights
    selected = api.get_config(replace(problem, tokens=tokens), use_shuffle=True,
                              solution_type=None)
    hidden, routing, indices = inputs(tokens)
    output = api.run(hidden, routing, indices, prepared, selected)
    assert_numerics(output, reference(hidden, routing, indices, raw))


@pytest.mark.parametrize("tokens", (4, 64, 256))
def test_native_asm_graph_replays_changed_input_and_routing(weights, tokens):
    raw, prepared, problem = weights
    selected = api.get_config(replace(problem, tokens=tokens), use_shuffle=True,
                              solution_type=None)
    hidden, routing, indices = inputs(tokens)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for repeat in range(3):
            api.run(hidden, routing, indices, prepared, selected)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = api.run(hidden, routing, indices, prepared, selected)
    for wave in range(3):
        new_hidden, new_routing, new_indices = inputs(tokens)
        hidden.copy_(new_hidden)
        routing.copy_(new_routing)
        indices.copy_(new_indices)
        eager = api.run(hidden, routing, indices, prepared, selected)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        assert_numerics(captured, reference(hidden, routing, indices, raw))
