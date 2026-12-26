"""Native DeepSeek TP8-local FP8 MoE geometry, independent FP32 QDQ and Graph."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as functional

from hcu_vllm_das.moe import aiter_fp8 as api

pytestmark = pytest.mark.hcu
TOKENS = (1, 4, 16, 64, 128, 256, 512, 1024, 8192)


def quantize_fp8(values):
    """Return codes and scales for independent FP32 code-domain GEMMs."""
    values = values.float()
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 448
    return (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float(), scale


@pytest.fixture(scope="module")
def weights():
    assert torch.version.hip and torch.cuda.is_available()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    free, total = torch.cuda.mem_get_info()
    assert free > total * 0.9, "The standalone test requires an unoccupied device"
    torch.manual_seed(20261210)
    expert_factors = torch.linspace(
        0.75, 1.25, 256, device="cuda", dtype=torch.float32,
    ).reshape(256, 1, 1)
    scales = tuple(
        expert_factors
        * torch.linspace(
            0.75, 1.25, channels, device="cuda", dtype=torch.float32,
        ).reshape(1, channels, 1)
        * fan_in ** -0.5
        for channels, fan_in in ((512, 7168), (7168, 256))
    )
    for scale in scales:
        assert torch.isfinite(scale).all() and (scale > 0).all()
        assert (scale[:, 1:] != scale[:, :-1]).all()
        assert (scale[1:] != scale[:-1]).all()
    raw = (
        torch.randn(256, 512, 7168, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        torch.randn(256, 7168, 256, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn),
        *scales,
    )
    problem = api.Problem(1, 256, 512, 7168, 7168, 8, torch.bfloat16,
                          architecture="gfx938")
    selected = api.get_config(problem, use_shuffle=True, solution_type=None)
    expected_scales = tuple(scale.clone() for scale in scales)
    prepared = api.prepare_weights(*raw, selected)
    for original, actual, expected in zip(scales, (prepared.s1, prepared.s2), expected_scales):
        torch.testing.assert_close(original, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return raw, prepared, problem


def inputs(tokens):
    hidden = torch.randn(tokens, 7168, device="cuda", dtype=torch.bfloat16)
    indices = torch.rand(tokens, 256, device="cuda").topk(8, dim=-1).indices.int()
    routing = torch.randn(tokens, 8, device="cuda").softmax(dim=-1)
    return hidden, routing, indices


def reference(hidden, routing, indices, raw):
    quantized_input, input_scale = quantize_fp8(hidden)
    result = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in indices.unique().tolist():
        rows, slots = torch.where(indices == expert)
        projected = quantized_input[rows] @ raw[0][expert].float().t()
        projected = (
            projected * input_scale[rows] * raw[2][expert].flatten()
        ).bfloat16().float()
        gate, up = projected.chunk(2, dim=-1)
        activated, activation_scale = quantize_fp8((functional.silu(gate) * up).bfloat16())
        down = activated @ raw[1][expert].float().t()
        down = down * activation_scale * raw[3][expert].flatten()
        result.index_add_(0, rows, down * routing[rows, slots, None])
    return result.bfloat16()


def assert_numerics(actual, expected):
    assert torch.isfinite(actual).all() and actual.abs().max() > 0
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative < 0.02, f"relative L2={relative.item()} exceeds the fixed 0.02 gate"


@pytest.mark.parametrize("scale_index", [2, 3])
@pytest.mark.parametrize("axis", [0, 1])
def test_reference_detects_broadcast_expert_or_channel_scales(weights, scale_index, axis):
    raw, prepared, problem = weights
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        hidden, routing, indices = inputs(4)
    expected = reference(hidden, routing, indices, raw)
    incorrect = list(raw)
    scale = raw[scale_index]
    incorrect[scale_index] = scale.narrow(axis, 0, 1).expand_as(scale)
    broadcast = reference(hidden, routing, indices, incorrect)
    assert torch.isfinite(broadcast).all()
    assert not torch.allclose(broadcast.float(), expected.float(), rtol=0.02, atol=0.02)
    relative = (broadcast.float() - expected.float()).norm() / expected.float().norm()
    assert relative > 0.02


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
