"""Native channel FP8 MoE, independent FP32 QDQ and graph replay."""

from dataclasses import replace
from types import SimpleNamespace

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
def idle_gfx938():
    assert torch.version.hip and torch.cuda.is_available()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    free, total = torch.cuda.mem_get_info()
    assert free > total * 0.9, "The standalone test requires an unoccupied device"


@pytest.fixture(scope="module")
def weights(idle_gfx938):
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


def reference(hidden, routing, indices, raw, *, round_silu=False):
    quantized_input, input_scale = quantize_fp8(hidden)
    result = torch.zeros_like(hidden, dtype=torch.float32)
    for expert in indices.unique().tolist():
        rows, slots = torch.where(indices == expert)
        projected = quantized_input[rows] @ raw[0][expert].float().t()
        projected = (
            projected * input_scale[rows] * raw[2][expert].flatten()
        ).bfloat16().float()
        gate, up = projected.chunk(2, dim=-1)
        gate = functional.silu(gate)
        # MOE_C rounds both the SiLU output and the product to BF16.
        # ASM keeps the gate in FP32 until after the multiply.
        if round_silu:
            gate = gate.bfloat16().float()
        activated, activation_scale = quantize_fp8((gate * up).bfloat16())
        down = activated @ raw[1][expert].float().t()
        down = down * activation_scale * raw[3][expert].flatten()
        result.index_add_(0, rows, down * routing[rows, slots, None])
    return result.bfloat16()


def assert_numerics(actual, expected):
    assert torch.isfinite(actual).all() and actual.abs().max() > 0
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)
    relative = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert relative < 0.02, f"relative L2={relative.item()} exceeds the fixed 0.02 gate"


def _ep_weights():
    torch.manual_seed(193)
    experts, hidden, intermediate = 256, 2048, 512
    return tuple(
        torch.randn(experts, n, m, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        for n, m in ((2 * intermediate, hidden), (hidden, intermediate))
    ) + tuple(
        torch.empty(experts, n, 1, device="cuda", dtype=torch.float32).uniform_(0.8, 1.2)
        * fan_in ** -0.5
        for n, fan_in in ((2 * intermediate, hidden), (hidden, intermediate))
    )


def _ep_shard(raw, rank, world, topk):
    from hcu_vllm_das.quantization import ct_aiter_fp8 as ct

    experts, width, hidden = raw[0].shape
    local, remainder = divmod(experts, world)
    assert not remainder and 0 <= rank < world
    problem = api.Problem(1, local, width, hidden, hidden, topk, torch.bfloat16,
                          architecture="gfx938")
    p = SimpleNamespace(use_ep=True, ep_rank=rank)
    moe = SimpleNamespace(moe_parallel_config=p, num_experts=experts, num_local_experts=local)
    mapping = torch.full((experts,), -1, device="cuda", dtype=torch.int32)
    sl = slice(rank * local, (rank + 1) * local)
    mapping[sl] = torch.arange(local, dtype=torch.int32, device="cuda")
    ct._validate_expert_map(moe, mapping, raw[0].device)
    expert = object.__new__(ct.CTChannelFp8Experts)
    expert.moe_config, expert.problem = moe, problem
    weights = tuple(w[sl].clone() for w in raw)
    expert.prepared = api.prepare_weights(*weights, ct._plan(problem, 1)).copy_into(weights)
    expert.quant_config = SimpleNamespace(w1_scale=expert.prepared.s1, w2_scale=expert.prepared.s2)
    return expert, mapping


def _check_ep_replay(raw, shards, routes, merge):
    """Same local execution for simulated shards and one shard per real rank."""
    from hcu_vllm_das.quantization import ct_aiter_fp8 as ct

    ids = routes[0].clone()
    problem = shards[0][0].problem
    x = torch.randn(len(ids), problem.k, device="cuda", dtype=torch.bfloat16)
    scores = torch.randn(ids.shape, device="cuda", dtype=torch.float32).softmax(-1)
    outputs = [torch.empty_like(x) for _ in shards]

    def run():
        for (expert, mapping), output in zip(shards, outputs):
            expert.apply(output, x, expert.prepared.w1, expert.prepared.w2, scores, ids,
                         ct.MoEActivation.SILU, len(raw[0]), mapping, None, None, None, None,
                         None, False)

    solution = ct._plan(problem, len(ids)).vendor_config.solution_type
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for updated in routes[1:]:
        assert not torch.equal(ids, updated)
        ids.copy_(updated)
        x.normal_()
        scores.copy_(torch.randn_like(scores).softmax(-1))
        graph.replay()
        torch.cuda.synchronize()
        captured = [partial.clone() for partial in outputs]
        run()
        for (expert, _), partial, eager in zip(shards, captured, outputs):
            rank = expert.moe_config.moe_parallel_config.ep_rank
            remote = (ids // problem.experts != rank).all(-1)
            assert not torch.count_nonzero(partial[remote])
            torch.testing.assert_close(partial, eager, rtol=0, atol=0)
        actual = merge(captured)
        torch.testing.assert_close(actual, merge(outputs), rtol=0, atol=0)
        # Invalid global IDs contribute nothing, including before INT64 narrowing.
        invalid = (ids < 0) | (ids >= len(raw[0]))
        expected = reference(x, scores.masked_fill(invalid, 0), ids.masked_fill(invalid, 0),
                             raw, round_silu=solution == "moe_c")
        assert_numerics(actual, expected)


def test_channel_fp8_ep_partition_and_replay(idle_gfx938):
    """Sum two expert shards and compare to independent unsharded FP32 QDQ."""
    raw = _ep_weights()
    ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 127],
                        [128, 129, 130, 131, 132, 133, 134, 255],
                        [0, 128, 1, 129, 3, 131, 127, 255],
                        [128, 0, 130, 2, 132, 4, 133, 5]],
                       device="cuda", dtype=torch.int64)
    shards = [_ep_shard(raw, rank, 2, ids.shape[1]) for rank in range(2)]
    _check_ep_replay(raw, shards, (ids, ids.roll(1, 0), ids.roll(2, 0)), sum)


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


@torch.no_grad()
def test_channel_fp8_clamp_graph(idle_gfx938):
    """Saturate both projections. Random inputs rarely reach the clamp."""
    experts, width, intermediate, topk = 256, 6144, 256, 8
    limit = 10.0
    dtype = torch.bfloat16
    problem = api.Problem(1, experts, 2 * intermediate, width, width, topk, dtype,
                          gemm1_limit=limit, architecture="gfx938")
    # Pick two coordinates from each token, then broadcast the first product.
    w1 = torch.zeros(experts, 2 * intermediate, width, device="cuda", dtype=dtype)
    w1[:, :intermediate, 0] = 1
    w1[:, intermediate:, 1] = 1
    w2 = torch.zeros(experts, width, intermediate, device="cuda", dtype=dtype)
    w2[:, :, 0] = 1
    prepared = api.prepare_weights(
        w1.to(torch.float8_e4m3fn), w2.to(torch.float8_e4m3fn),
        torch.ones(experts, 2 * intermediate, 1, device="cuda"),
        torch.ones(experts, width, 1, device="cuda"), api.shared_config(problem),
    )
    del w1, w2
    for m in (1, 17, 64):
        selected = api.shared_config(replace(problem, tokens=m))
        hidden = torch.zeros(m, width, device="cuda", dtype=dtype)
        hidden[:, :2] = 16
        routing = torch.full((m, topk), 1 / topk, device="cuda")
        ids = torch.arange(topk, dtype=torch.int32, device="cuda").expand(m, topk).contiguous()
        for _ in range(3):
            api.run(hidden, routing, ids, prepared, selected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = api.run(hidden, routing, ids, prepared, selected)
        for gate, up in ((16, 16), (16, -16), (-16, 16), (8, 16), (16, 8)):
            hidden[:, 0], hidden[:, 1] = gate, up
            ids.add_(2)
            eager = api.run(hidden, routing, ids, prepared, selected)
            graph.replay()
            torch.testing.assert_close(output, eager, rtol=0, atol=0)
            expected = functional.silu(hidden[:, :1].float().clamp(max=limit))
            expected *= hidden[:, 1:2].float().clamp(-limit, limit)
            torch.testing.assert_close(output.float(), expected.expand_as(output),
                                       rtol=0.02, atol=0.0005)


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


@torch.inference_mode()
def test_ordinary_ct_aiter_local_forward_and_changed_graph(weights):
    """One TP-local shard on one gfx938. No model loader or inter-rank reduction."""
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    from hcu_adapter.bridges.vllm_model_load import POST_MODEL_LOAD_WORKER

    hcu_runtime_plugin()
    from hcu_vllm_das.quantization.ct_aiter_fp8 import CTChannelFp8Method
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.kernel import KernelConfig
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, MoEActivation, RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.v1.worker import workspace

    raw, _, problem = weights
    quant = get_quantization_config("compressed-tensors").from_config(dict(
        quant_method="compressed-tensors", format="float-quantized", config_groups={
            "group": dict(targets=["Linear"], weights=dict(num_bits=8, type="float", strategy="channel",
                                                          symmetric=True, dynamic=False),
                          input_activations=dict(num_bits=8, type="float", strategy="token",
                                                 symmetric=True, dynamic=True))}))
    config = VllmConfig(kernel_config=KernelConfig(moe_backend="aiter"))
    config.parallel_config.worker_cls = POST_MODEL_LOAD_WORKER
    config.parallel_config.distributed_executor_backend = "uni"
    if not workspace.is_workspace_manager_initialized():
        workspace.init_workspace_manager(torch.device("cuda", torch.cuda.current_device()))
    with set_current_vllm_config(config):
        p = FusedMoEParallelConfig.make_no_parallel()
        p.tp_size, p.tp_rank = 8, 1
        moe = FusedMoEConfig(
            num_experts=256, num_local_experts=256, num_logical_experts=256, experts_per_token=8,
            hidden_dim=7168, intermediate_size=2048, activation=MoEActivation.SILU, device="cuda",
            routing_method=RoutingMethodType.Default, moe_parallel_config=p,
            in_dtype=torch.bfloat16, moe_backend="aiter", max_num_tokens=256,
        )
        maps = ExpertMapManager(7168, 8, 256, 0, None, p, "linear", False)
        with torch.device("cuda"):
            layer = RoutedExperts("model.layers.0.mlp.experts", torch.bfloat16, moe, quant, maps)
        method = layer.quant_method
        assert type(method) is CTChannelFp8Method
        assert method.problem.weight_key == problem.weight_key
        for name, tensor in zip(("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"), raw):
            getattr(layer, name).copy_(tensor)
        method.process_weights_after_loading(layer)
        method.process_weights_after_loading(layer)
        hidden, routing, indices = inputs(16)
        for _ in range(3):
            layer.forward_modular(hidden, routing, indices)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer.forward_modular(hidden, routing, indices)
        for _ in range(2):
            for dst, src in zip((hidden, routing, indices), inputs(16)):
                dst.copy_(src)
            eager = layer.forward_modular(hidden, routing, indices)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, eager, rtol=0, atol=0)
            assert_numerics(captured, reference(hidden, routing, indices, raw))
