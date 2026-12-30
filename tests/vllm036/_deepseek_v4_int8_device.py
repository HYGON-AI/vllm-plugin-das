"""Channel INT8 shards with analytically clamped outputs and changing EP routes."""

import json
import os
import signal
import subprocess
import sys

import pytest

TAG = 'HCU_DEEPSEEK_V4_INT8_RESULT='


def run_component(expected_arch, variant='clamp'):
    if os.environ.get('HCU_VLLM036_AITER_INT8_LIVE') != '1':
        pytest.skip(f'set HCU_VLLM036_AITER_INT8_LIVE=1 on idle {expected_arch} devices')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                       HCU_DEEPSEEK_V4_EXPECTED_ARCH=expected_arch)
    process = subprocess.Popen(
        [sys.executable, '-P', '-B', __file__, '--component', variant],
        env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    )
    try:
        stdout, _ = process.communicate(timeout=900)
    finally:
        if process.returncode is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    assert process.returncode == 0, stdout
    records = [json.loads(line[len(TAG):]) for line in stdout.splitlines()
               if line.startswith(TAG)]
    assert len(records) == 1, stdout
    assert records[0]['cases'] == 6 and records[0]['changed_replays'] == 18, stdout
    assert records[0]['observed_native_calls'] >= 6, stdout
    assert records[0]['variant'] == variant, stdout
    if variant == 'nonuniform':
        assert records[0]['negative_controls'] == 4, stdout


def _quantize_int8(values):
    scale = values.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 127
    return (values.float() / scale).round().clamp(-127, 127), scale


def _nonuniform_reference(hidden, ids, routing, coefficients, scale1, scale2,
                          expert_map, clamp=True):
    import torch
    from torch.nn import functional

    quantized, input_scale = _quantize_int8(hidden)
    restored = quantized[:, :2] * input_scale
    result = torch.zeros_like(hidden, dtype=torch.float32)
    local_ids = expert_map[ids.long()]
    for expert in local_ids.unique().tolist():
        if expert < 0:
            continue
        rows, slots = torch.where(local_ids == expert)
        gate = (restored[rows, :1] * scale1[expert, :2048, 0]).bfloat16().float()
        up = (restored[rows, 1:] * scale1[expert, 2048:, 0]).bfloat16().float()
        if clamp:
            gate = gate.clamp(max=10)
            up = up.clamp(-10, 10)
        activated = (functional.silu(gate) * up).bfloat16()
        codes, activation_scale = _quantize_int8(activated)
        channel_weights = 2.0 ** (torch.arange(8, device=hidden.device) % 4)
        down = (codes[:, :8] * channel_weights).sum(-1, keepdim=True) * coefficients[expert].float()
        down = down * activation_scale * scale2[expert, :, 0]
        result.index_add_(0, rows, down * routing[rows, slots, None])
    return result.bfloat16()


def _expert_coefficients(device, local):
    """Encode all local-ID bits across output channels, using exact powers of two."""
    import torch

    experts = torch.arange(local, device=device)[:, None]
    bits = torch.arange(4096, device=device) % (local - 1).bit_length()
    return torch.where((experts >> bits) & 1 == 1, 8, 1).to(torch.int8)


def _clamp_reference(ids, weights, coefficients, expert_map, signs, limit):
    import torch

    local = expert_map[ids.long()]
    contributions = coefficients[local.clamp_min(0).long()].float()
    contributions = torch.where(local[..., None] >= 0, contributions, 0)
    value = 32.0 if limit is None else min(32.0, limit)
    gate = torch.tensor(value, device=ids.device, dtype=torch.float32)
    product = (torch.nn.functional.silu(gate) * value).bfloat16().float()
    return ((contributions * weights[..., None]).sum(1) * (product / 64) * signs[:, None]).bfloat16()


def _assert_numerics(actual, expected, variant, ids, expert_map):
    import torch

    nonlocal_rows = (expert_map[ids.long()] < 0).all(dim=1)
    assert torch.count_nonzero(actual[nonlocal_rows]) == 0
    tolerance = 0.02 if variant == 'nonuniform' else 0
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    if variant == 'nonuniform':
        expected_norm = expected.float().norm()
        if expected_norm == 0:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            return
        relative = (actual.float() - expected.float()).norm() / expected_norm
        assert relative < 0.02, f'relative L2={relative.item()} exceeds 0.02'


def _component(variant):
    import torch
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle import int8 as oracle
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as ct,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == os.environ['HCU_DEEPSEEK_V4_EXPECTED_ARCH']
    hcu_runtime_plugin()
    device = torch.device('cuda', 0)
    limit = 7.5 if variant == 'limit' else None if variant == 'plain' else 10
    if variant in ('limit', 'plain'):
        ep, total, topk = 4, 96, 4
        routing = RoutingMethodType.Default
    elif variant in ('ep4', 'ep8'):
        ep, total, topk = int(variant[-1]), 288, 8
        routing = RoutingMethodType.DeepSeekV3
    else:
        ep, total, topk = 8, 256, 6
        routing = RoutingMethodType.DeepseekV4
    local = total // ep
    w1 = torch.zeros((local, 4096, 4096), device=device, dtype=torch.int8)
    w1[:, :2048, 0] = 1
    w1[:, 2048:, 1] = 1
    w2 = torch.zeros((local, 4096, 2048), device=device, dtype=torch.int8)
    coefficients = _expert_coefficients(device, local)
    w2[:, :, 0] = coefficients
    scale1 = torch.ones((local, 4096, 1), device=device)
    scale2 = torch.full((local, 4096, 1), 1 / 64, device=device)
    if variant == 'nonuniform':
        expert_axis = torch.arange(local, device=device)[:, None]
        channel_axis = torch.arange(4096, device=device)[None, :]
        scale1.copy_((2.0 ** ((expert_axis + channel_axis) % 4) / 16).unsqueeze(-1))
        scale2.copy_((2.0 ** ((expert_axis + channel_axis) % 4) / 64).unsqueeze(-1))
        channel_weights = (2 ** (torch.arange(8, device=device) % 4)).to(torch.int8)
        w2[:, :, :8] = coefficients[..., None] * channel_weights
    frozen_scales = (scale1.clone(), scale2.clone())
    observed = 0
    replays = 0
    cases = 0
    negative_controls = 0

    def observe(frame, event, argument):
        nonlocal observed
        if (event == 'call' and frame.f_code.co_name == 'aiter_moe'
                and frame.f_globals.get('__name__') == 'aiter.moe'):
            assert frame.f_locals['gemm1_limit'] == limit
            assert frame.f_locals['gemm1_alpha'] is None
            if limit is not None:
                assert frame.f_locals['moe_config'].solution_type == 'triton'
            observed += 1
        elif (limit is None and event == 'call' and frame.f_code.co_name == 'execute'
              and frame.f_globals.get('__name__') == 'hcu_vllm_das.moe.int8_asm'):
            observed += 1

    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        init_workspace_manager(0)
        for rank in (0, ep - 1):
            parallel = FusedMoEParallelConfig(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=ep,
                tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=rank, sp_size=1,
                use_ep=True, all2all_backend='allgather_reducescatter',
                enable_eplb=False,
            )
            config = FusedMoEConfig(
                num_experts=total, num_logical_experts=total, num_local_experts=local,
                experts_per_token=topk, hidden_dim=4096, intermediate_size=2048,
                activation=MoEActivation.SILU, in_dtype=torch.bfloat16,
                device='cuda', routing_method=routing,
                moe_backend='aiter', moe_parallel_config=parallel,
                swiglu_limit=10 if variant == 'limit' else limit,
            )
            backend, experts_cls = ct.select_int8_moe_backend(config)
            assert backend.value == 'aiter' and experts_cls.__name__ == 'HcuAiterInt8Experts'
            quant = oracle.make_int8_moe_quant_config(
                backend, scale1, scale2, per_act_token_quant=True,
            )
            if variant == 'limit':
                # Core gives a quantization override priority over the model.
                quant.gemm1_clamp_limit = limit
            kernel = oracle.make_int8_moe_kernel(backend, quant, config, experts_cls)
            expert = kernel.fused_experts
            expert_map = torch.full((total,), -1, device=device, dtype=torch.int32)
            expert_map[rank * local:(rank + 1) * local] = torch.arange(
                local, device=device, dtype=torch.int32,
            )
            for rows in (1, 16, 64):
                hidden = torch.zeros((rows, 4096), device=device, dtype=torch.bfloat16)
                ids = torch.empty((rows, topk), device=device, dtype=torch.int32)
                weights = torch.empty((rows, topk), device=device)
                output = torch.empty_like(hidden)
                empty = torch.empty(0, device=device)

                def update(epoch):
                    signs = 1 - 2 * ((torch.arange(rows, device=device) + epoch) % 2)
                    hidden[:, 0] = 32
                    hidden[:, 1] = signs * 32
                    if variant == 'nonuniform':
                        hidden[:, 0] = torch.where(
                            (torch.arange(rows, device=device) + epoch) % 3 == 0, -32, 32,
                        )
                    local_ids = (torch.arange(rows * topk, device=device).reshape(rows, topk)
                                 + epoch * 7) % local
                    ids.copy_(local_ids + rank * local)
                    ids[:, -1] = ((rank + 1) % ep) * local
                    if epoch == 2:
                        ids[::2] = ((rank + 1) % ep) * local
                    route_weights = torch.tensor(
                        [.5, .25, .125, .0625, .03125, .03125] if topk == 6 else [1 / topk] * topk,
                        device=device,
                    ).roll(epoch)
                    weights.copy_(route_weights.expand(rows, topk))
                    if variant == 'nonuniform':
                        return _nonuniform_reference(
                            hidden, ids, weights, coefficients, scale1, scale2, expert_map,
                        )
                    return _clamp_reference(ids, weights, coefficients, expert_map, signs, limit)

                def execute():
                    expert.apply(
                        output, hidden, w1, w2, weights, ids, MoEActivation.SILU,
                        total, expert_map, None, None, empty, empty, None, False,
                    )

                reference = update(0)
                sys.setprofile(observe)
                try:
                    execute()
                finally:
                    sys.setprofile(None)
                _assert_numerics(output, reference, variant, ids, expert_map)
                assert torch.count_nonzero(output) > 0
                if variant == 'nonuniform' and rank == 0 and rows == 16:
                    for scale_index in (0, 1):
                        for axis in (0, 1):
                            scales = [scale1, scale2]
                            scale = scales[scale_index]
                            scales[scale_index] = scale.narrow(axis, 0, 1).expand_as(scale)
                            broadcast = _nonuniform_reference(
                                hidden, ids, weights, coefficients, *scales, expert_map,
                            )
                            assert not torch.allclose(broadcast, reference, rtol=0.02, atol=0.02)
                            negative_controls += 1
                    unclamped = _nonuniform_reference(
                        hidden, ids, weights, coefficients, scale1, scale2, expert_map,
                        clamp=False,
                    )
                    assert not torch.allclose(unclamped, reference, rtol=0.02, atol=0.02)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    execute()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    execute()
                previous = output.clone()
                for epoch in (1, 2, 3):
                    reference = update(epoch)
                    execute()
                    eager = output.clone()
                    output.fill_(float('nan'))
                    graph.replay()
                    torch.testing.assert_close(output, eager, rtol=0, atol=0)
                    _assert_numerics(output, reference, variant, ids, expert_map)
                    assert not torch.equal(output, previous)
                    previous.copy_(output)
                    replays += 1
                cases += 1
    for actual, expected in zip((scale1, scale2), frozen_scales):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    print(TAG + json.dumps(dict(cases=cases, changed_replays=replays,
                               observed_native_calls=observed,
                               variant=variant, negative_controls=negative_controls)), flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--component' or sys.argv[2] not in ('clamp', 'nonuniform', 'ep4', 'ep8', 'plain', 'limit'):
        raise SystemExit('Use pytest or --component {clamp,nonuniform,ep4,ep8,plain,limit}')
    _component(sys.argv[2])
