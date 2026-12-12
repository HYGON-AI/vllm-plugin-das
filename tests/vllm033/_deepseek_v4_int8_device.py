"""Exact V4 geometry with analytically clamped outputs and changing EP routes."""

import json
import os
import signal
import subprocess
import sys

import pytest

TAG = 'HCU_DEEPSEEK_V4_INT8_RESULT='


def run_component(expected_arch):
    if os.environ.get('HCU_VLLM033_AITER_INT8_LIVE') != '1':
        pytest.skip(f'set HCU_VLLM033_AITER_INT8_LIVE=1 on idle {expected_arch} devices')
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                       HCU_DEEPSEEK_V4_EXPECTED_ARCH=expected_arch)
    process = subprocess.Popen(
        [sys.executable, '-P', '-B', __file__, '--component'],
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
    assert records[0]['observed_clamped_triton_calls'] >= 6, stdout


def _component():
    import torch
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.oracle import int8 as oracle
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.cuda.set_device(0)
    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == os.environ['HCU_DEEPSEEK_V4_EXPECTED_ARCH']
    hcu_runtime_plugin()
    device = torch.device('cuda', 0)
    w1 = torch.zeros((32, 4096, 4096), device=device, dtype=torch.int8)
    w1[:, :2048, 0] = 1
    w1[:, 2048:, 1] = 1
    w2 = torch.zeros((32, 4096, 2048), device=device, dtype=torch.int8)
    coefficients = (2 ** (torch.arange(32, device=device) % 4)).to(torch.int8)
    w2[:, :, 0] = coefficients[:, None]
    scale1 = torch.ones((32, 4096, 1), device=device)
    scale2 = torch.full((32, 4096, 1), 1 / 64, device=device)
    observed = 0
    replays = 0
    cases = 0

    def observe(frame, event, argument):
        nonlocal observed
        if (event == 'call' and frame.f_code.co_name == 'aiter_moe'
                and frame.f_globals.get('__name__') == 'aiter.moe'):
            assert frame.f_locals['gemm1_limit'] == 10
            assert frame.f_locals['gemm1_alpha'] is None
            assert frame.f_locals['moe_config'].solution_type == 'triton'
            observed += 1

    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        init_workspace_manager(0)
        for rank in (0, 7):
            parallel = FusedMoEParallelConfig(
                tp_size=1, pcp_size=1, dp_size=1, ep_size=8,
                tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=rank, sp_size=1,
                use_ep=True, all2all_backend='allgather_reducescatter',
                enable_eplb=False,
            )
            config = FusedMoEConfig(
                num_experts=256, num_logical_experts=256, num_local_experts=32,
                experts_per_token=6, hidden_dim=4096, intermediate_size=2048,
                activation=MoEActivation.SILU, in_dtype=torch.bfloat16,
                device='cuda', routing_method=RoutingMethodType.DeepseekV4,
                moe_backend='aiter', moe_parallel_config=parallel, swiglu_limit=10,
            )
            backend, experts_cls = oracle.select_int8_moe_backend(config)
            assert backend.value == 'aiter' and experts_cls.__name__ == 'HcuAiterInt8Experts'
            quant = oracle.make_int8_moe_quant_config(
                backend, scale1, scale2, per_act_token_quant=True,
            )
            kernel = oracle.make_int8_moe_kernel(backend, quant, config, experts_cls)
            expert = kernel.fused_experts
            expert_map = torch.full((256,), -1, device=device, dtype=torch.int32)
            expert_map[rank * 32:(rank + 1) * 32] = torch.arange(
                32, device=device, dtype=torch.int32,
            )
            for rows in (1, 16, 64):
                hidden = torch.zeros((rows, 4096), device=device, dtype=torch.bfloat16)
                ids = torch.empty((rows, 6), device=device, dtype=torch.int32)
                weights = torch.empty((rows, 6), device=device)
                output = torch.empty_like(hidden)
                empty = torch.empty(0, device=device)

                def update(epoch):
                    signs = 1 - 2 * ((torch.arange(rows, device=device) + epoch) % 2)
                    hidden[:, 0] = 32
                    hidden[:, 1] = signs * 32
                    local_ids = (torch.arange(rows * 6, device=device).reshape(rows, 6)
                                 + epoch * 7) % 32
                    ids.copy_(local_ids + rank * 32)
                    ids[:, -1] = ((rank + 1) % 8) * 32
                    if epoch == 2:
                        ids[::2] = ((rank + 1) % 8) * 32
                    route_weights = torch.tensor(
                        [.5, .25, .125, .0625, .03125, .03125], device=device,
                    ).roll(epoch)
                    weights.copy_(route_weights.expand(rows, 6))
                    local = expert_map[ids.long()]
                    contributions = coefficients[local.clamp_min(0).long()].float()
                    contributions = torch.where(local >= 0, contributions, 0)
                    scalar = (contributions * weights).sum(-1) * (100 / 64) * signs
                    return scalar[:, None].expand_as(hidden).to(torch.bfloat16)

                def execute():
                    expert.apply(
                        output, hidden, w1, w2, weights, ids, MoEActivation.SILU,
                        256, expert_map, None, None, empty, empty, None, False,
                    )

                reference = update(0)
                sys.setprofile(observe)
                try:
                    execute()
                finally:
                    sys.setprofile(None)
                torch.testing.assert_close(output, reference, rtol=0, atol=0)
                assert torch.count_nonzero(output) > 0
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
                    output.fill_(float('nan'))
                    graph.replay()
                    torch.testing.assert_close(output, reference, rtol=0, atol=0)
                    assert not torch.equal(output, previous)
                    previous.copy_(output)
                    replays += 1
                cases += 1
    print(TAG + json.dumps(dict(cases=cases, changed_replays=replays,
                               observed_clamped_triton_calls=observed)), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] != ['--component']:
        raise SystemExit('Use pytest or --component')
    _component()
