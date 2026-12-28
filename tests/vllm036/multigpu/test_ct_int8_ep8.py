# SPDX-License-Identifier: Apache-2.0
"""Real DeepEP HT and LL on a single node, without model weights or a server."""
from dataclasses import replace
from datetime import timedelta
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


WORLD, LOCAL, HIDDEN, INTERMEDIATE, CAPACITY = 8, 8, 6144, 2048, 64


def _layer(rank, device, ll, buffer):
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.config import CUDAGraphMode, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
    )
    from hcu_vllm_das.quantization.channel_w4a8 import _deep_ep_int8, _int8_method

    kind = "deepep_low_latency" if ll else "deepep_high_throughput"
    dp, pcp = (WORLD, 1) if ll else (1, WORLD)
    parallel = replace(
        FusedMoEParallelConfig.make_no_parallel(), use_ep=True, all2all_backend=kind,
        ep_rank=rank, ep_size=WORLD, dp_size=dp, dp_rank=rank % dp,
        pcp_size=pcp, pcp_rank=rank % pcp,
    )
    moe = FusedMoEConfig(
        num_experts=LOCAL * WORLD, num_logical_experts=LOCAL * WORLD,
        experts_per_token=WORLD, num_local_experts=LOCAL, hidden_dim=HIDDEN,
        intermediate_size=INTERMEDIATE, activation=MoEActivation.SILU, device=device,
        routing_method=RoutingMethodType.DeepSeekV3, moe_parallel_config=parallel,
        in_dtype=torch.bfloat16, max_num_tokens=CAPACITY, skip_final_all_reduce=True,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization="hcu_channel_w4a8", enforce_eager=False),
        quant_config=None, speculative_config=None, additional_config={},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=dp,
            prefill_context_parallel_size=pcp, decode_context_parallel_size=1,
            enable_elastic_ep=False, enable_eplb=False, all2all_backend=kind,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=CAPACITY),
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=[1, 8, 16, 32, 64], use_breakable_cudagraph=True,
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE if ll else CUDAGraphMode.PIECEWISE,
        ),
        lora_config=None,
    )
    scheme = dict(
        format="int-quantized",
        weights=QuantizationArgs(num_bits=8, type="int", strategy="channel", symmetric=True),
        input_activations=QuantizationArgs(num_bits=8, type="int", strategy="token",
                                          dynamic=True, symmetric=True),
    )
    assert _deep_ep_int8(scheme, moe)
    with set_current_vllm_config(config):
        method = _int8_method(scheme, moe, "model.layers.1.mlp.experts")
    layer = torch.nn.Module()
    layer.activation = moe.activation
    layer.global_num_experts = LOCAL * WORLD
    layer.apply_router_weight_on_input = False
    layer._expert_routing_tables = lambda: None
    layer.expert_map = torch.full((LOCAL * WORLD,), -1, device=device, dtype=torch.int32)
    layer.expert_map[rank * LOCAL:(rank + 1) * LOCAL] = torch.arange(LOCAL, device=device)
    with torch.device(device):
        method.create_weights(layer, LOCAL, HIDDEN, INTERMEDIATE, torch.bfloat16)

    # Shared matrices and distinct down scales identify the destination rank
    # and local expert without copying all global experts to the reference.
    rng = torch.Generator(device=device).manual_seed(3)
    gu = torch.randint(-80, 81, (2 * INTERMEDIATE, HIDDEN), generator=rng,
                       device=device, dtype=torch.int8)
    down = torch.randint(-80, 81, (HIDDEN, INTERMEDIATE), generator=rng,
                         device=device, dtype=torch.int8)
    layer.w13_weight.copy_(gu)
    layer.w2_weight.copy_(down)
    layer.w13_weight_scale.fill_(.001)
    scales = (rank * LOCAL + torch.arange(1, LOCAL + 1, device=device)) / (WORLD * LOCAL)
    layer.w2_weight_scale.copy_(.001 * scales[:, None, None])

    # Only replace the engine's group lookup. Core chooses the kernel, the
    # actual DeepEP buffer dispatches the tokens and combines expert outputs.
    def get_handle(args):
        if ll:
            assert args["num_ep_ranks"] == WORLD and args["num_global_experts"] == WORLD * LOCAL
            assert args["max_num_tokens_per_dp_rank"] == CAPACITY
        else:
            assert not args
        return buffer

    manager = SimpleNamespace(get_handle=get_handle, world_size=WORLD, rank=rank, dp_world_size=dp)
    lookup = "vllm.model_executor.layers.fused_moe.all2all_utils.get_ep_all2all_manager"
    with set_current_vllm_config(config), patch(lookup, return_value=manager):
        method.process_weights_after_loading(layer)
    assert method.moe_kernel.output_is_reduced() and not moe.skip_final_all_reduce
    assert method.topk_indices_dtype == torch.int64
    return method, layer, gu, down


def _run(rank, device, ll, buffer):
    method, layer, gu, down = _layer(rank, device, ll, buffer)
    rng = torch.Generator(device=device).manual_seed(55 + rank)
    x = torch.randn(11, HIDDEN, device=device, dtype=torch.bfloat16, generator=rng)
    ids = (torch.arange(WORLD, device=device)[None, :] * LOCAL
           + torch.arange(len(x), device=device)[:, None] % (LOCAL // 2))
    ids = ids.to(method.topk_indices_dtype)
    weights = torch.randn(len(x), WORLD, device=device, generator=rng).softmax(-1)

    def forward(values=x):
        return method.apply(layer, values, weights, ids, None, None)

    def error(output):
        value = x.float()
        scale = value.abs().amax(-1, keepdim=True) / 127
        gateup = ((value / scale).round() @ gu.float().T) * scale * .001
        gate, up = gateup.bfloat16().float().chunk(2, dim=-1)
        hidden = torch.nn.functional.silu(gate) * up
        scale = hidden.abs().amax(-1, keepdim=True) / 127
        ref = ((hidden / scale).round() @ down.float().T) * scale * .001
        ref *= (weights * (ids + 1)).sum(-1, keepdim=True) / (WORLD * LOCAL)
        return ((output.float() - ref).norm() / ref.norm()).item()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dist.barrier()
        first = error(forward())
        dist.barrier()
        if ll:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = forward()
        else:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

            # Do not let a missing HT capture policy block all ranks waiting
            # for receive counts from work that has only been recorded.
            assert method._pcp_ht_break
            graph = BreakableCUDAGraphCapture()
            with graph:
                # Exercise both segments. Replay must read the updated input
                # and must copy the dynamic result to a stable output address.
                output = forward(x.clone()).clone()
            assert graph.num_eager_breaks == 1 and graph.num_graphs == 2
        x.neg_()
        ids.add_(LOCAL // 2)
        weights.copy_(weights.flip(1))
        dist.barrier()
        graph.replay()
        changed = error(output)
        torch.cuda.synchronize()
    dist.barrier()
    return first, changed


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(8)
def test_ct_int8_ep8():
    import deep_ep
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    rank, size, local, count = (int(os.getenv(k, "-1")) for k in
                                ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"))
    if size != WORLD or count != size or local != rank or not 0 <= rank < size:
        pytest.skip("use the dedicated ct-int8-ep8 tier")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    assert torch.cuda.device_count() == WORLD
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    try:
        for ll in (True, False):
            init_workspace_manager(device)
            rdma = (deep_ep.Buffer.get_low_latency_rdma_size_hint(
                CAPACITY, HIDDEN, WORLD, LOCAL * WORLD) if ll else 0)
            buffer = deep_ep.Buffer(
                group=dist.group.WORLD, num_nvl_bytes=512 * 1024**2, num_rdma_bytes=rdma,
                low_latency_mode=ll, num_qps_per_rank=LOCAL if ll else 1, explicitly_destroy=True,
            )
            try:
                errors = _run(rank, device, ll, buffer)
            finally:
                buffer.destroy()
                reset_workspace_manager()
            results = [None] * WORLD
            dist.all_gather_object(results, errors)
            assert all(0 <= err < .04 for pair in results for err in pair), (ll, results)
    finally:
        dist.destroy_process_group()
