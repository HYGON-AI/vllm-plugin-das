"""Eight-rank native1536 LL transport plus W4A8 arithmetic qualification."""
import datetime
import json
import os

import deep_ep
import deepgemm
import torch
import torch.distributed as dist

from hcu_vllm_das.quantization.ct_w4a8_weights import (
    convert_ct_int4_to_hipc_bytes_, hipc_channel_scale)
from hcu_vllm_das.models.hy_v4_flash.deepep1536_ll_rows import activate_quantize


def quantize(value):
    scale = value.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
    return (value / scale).round().clamp(-127, 127) * scale


def pack(value, local):
    data = (value[:, 0::2] | (value[:, 1::2] << 4)).contiguous()
    ct = data[None].expand(local, -1, -1).contiguous().view(torch.int32)
    return deepgemm.pack_w4a8_moe_hipc_weight(convert_ct_int4_to_hipc_bytes_(ct))


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=180))
    world = dist.get_world_size()
    assert world == 8
    hidden = intermediate = 1536
    experts, topk, local = 512, 16, 64
    expected_m = int(os.environ.get('HCU_HY4_FLASH_LL_GEMM_HINT', '16'))
    assert expected_m in (16, 32, 64, 128)
    torch.manual_seed(5678)
    w1 = torch.randint(0, 16, (3072, hidden), dtype=torch.uint8, device='cuda')
    w2 = torch.randint(0, 16, (hidden, intermediate), dtype=torch.uint8, device='cuda')
    packed1, packed2 = pack(w1, local), pack(w2, local)
    factors = torch.arange(rank * local + 1, (rank + 1) * local + 1, device='cuda') / experts
    s1 = hipc_channel_scale(torch.full((local, 3072, 1), .01, device='cuda'))
    s2 = hipc_channel_scale((.01 * factors[:, None, None]).expand(local, hidden, 1).contiguous())
    ref1, ref2 = (w1.float() - 8) * .01, (w2.float() - 8) * .01
    results = []
    # ROCSHMEM retains its process-wide heap after Buffer.destroy(). Qualify
    # each capacity in a fresh process instead of growing an initialized heap.
    for capacity in (int(os.environ.get('LL_CAPACITY', '384')),):
        assert capacity in (64, 128, 384)
        rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            capacity, hidden, world, experts, quant_group_size=0, num_topk=topk)
        buffer = deep_ep.Buffer(dist.group.WORLD, num_rdma_bytes=rdma,
            low_latency_mode=True, num_qps_per_rank=64, explicitly_destroy=True)
        total = capacity * world
        gateup = torch.empty((local, total, 3072), device='cuda', dtype=torch.bfloat16)
        activated = torch.empty((local, total, hidden), device='cuda', dtype=torch.bfloat16)
        expert_output = torch.empty_like(activated)
        try:
            for iteration in range(6):
                rows = (capacity if iteration == 5 else
                        66 if iteration == 3 and capacity >= 128 else
                        0 if iteration == 0 or rank == iteration - 1 else 3 + rank)
                torch.manual_seed(9000 + rank * 4 + iteration)
                x = torch.randn((rows, hidden), device='cuda', dtype=torch.bfloat16) * .1
                ids = ((torch.arange(rows * topk, device='cuda').reshape(rows, topk)
                        * 17 + rank * 31 + iteration * 7) % experts).long()
                if iteration == 5:
                    # Every rank targets the same experts: each receives the
                    # full global capacity, far beyond an expected-M hint.
                    ids = torch.arange(topk, device='cuda').expand(rows, -1).contiguous()
                weights = torch.full((rows, topk), 1. / topk, device='cuda')
                received, counts, handle, event, _ = buffer.low_latency_dispatch(
                    x, ids, weights, capacity, experts, quant_type=1, quant_group_size=0,
                    fp8_round_scale=False, async_finish=False, return_recv_hook=False)
                if event.event is not None:
                    event.current_stream_wait()
                deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    received, (packed1, s1), gateup, counts, expected_m)
                q, scale = activate_quantize(gateup, activated, counts)
                expert_output.zero_()
                deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    (q, scale), (packed2, s2), expert_output, counts, expected_m)
                output, event, _ = buffer.low_latency_combine(
                    expert_output, ids, weights, handle, use_logfmt=False,
                    async_finish=False, return_recv_hook=False)
                if event.event is not None:
                    event.current_stream_wait()
                torch.cuda.synchronize()
                if rows:
                    gu = (quantize(x.float()) @ ref1.T).bfloat16().float()
                    native_rounding = os.environ.get('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS') == '1'
                    gate, up = (gu.bfloat16() if native_rounding else gu).chunk(2, -1)
                    a = (torch.nn.functional.silu(gate.clamp_max(10))
                         * up.clamp(-10, 10)).bfloat16().float()
                    reference = quantize(a) @ ref2.T
                    reference *= (((ids.float() + 1) / experts) * weights).sum(-1, keepdim=True)
                    delta = output.float() - reference
                    relative_l2 = (delta.norm() / reference.norm().clamp_min(1e-6)).item()
                    max_abs = delta.abs().max().item()
                    assert torch.isfinite(output).all()
                    assert relative_l2 < .04, (rank, capacity, iteration, relative_l2, max_abs)
                    results.append({'capacity': capacity, 'iteration': iteration,
                        'relative_l2': relative_l2, 'max_abs': max_abs})
                dist.barrier()
                if rank == 0:
                    print(json.dumps({'capacity': capacity, 'iteration_passed': iteration}), flush=True)
        finally:
            buffer.destroy()
        del gateup, activated, expert_output
    all_results = [None] * world
    dist.all_gather_object(all_results, results)
    if rank == 0:
        print(json.dumps({'result': 'passed', 'ranks': world, 'hidden': hidden,
            'intermediate': intermediate, 'experts': experts, 'topk': topk,
            'all_empty_warmup': True, 'per_rank': all_results}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
