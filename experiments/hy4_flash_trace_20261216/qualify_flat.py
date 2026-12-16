"""Standalone D16 DeepEP LL masked GEMM and combine qualification."""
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
    assert world == 16
    hidden, capacity, experts, topk, local = 1536, 128, 512, 16, 32
    expected_m = int(os.environ.get('HCU_HY4_FLASH_LL_GEMM_HINT', '64'))
    assert expected_m == 64
    os.environ['HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS'] = '1'
    os.environ['HCU_HY4_FLASH_LL_ACTIVATION_WORKERS'] = '64'
    os.environ['HCU_HY4_FLASH_LL_FLAT_ACTIVATION'] = '1'
    torch.manual_seed(5678)
    w1 = torch.randint(0, 16, (3072, hidden), dtype=torch.uint8, device='cuda')
    w2 = torch.randint(0, 16, (hidden, hidden), dtype=torch.uint8, device='cuda')
    packed1, packed2 = pack(w1, local), pack(w2, local)
    factors = torch.arange(rank * local + 1, (rank + 1) * local + 1, device='cuda') / experts
    s1 = hipc_channel_scale(torch.full((local, 3072, 1), .01, device='cuda'))
    s2 = hipc_channel_scale((.01 * factors[:, None, None]).expand(local, hidden, 1).contiguous())
    rdma = deep_ep.Buffer.get_low_latency_rdma_size_hint(
        capacity, hidden, world, experts, quant_group_size=0, num_topk=topk)
    buffer = deep_ep.Buffer(dist.group.WORLD, num_rdma_bytes=rdma,
        low_latency_mode=True, num_qps_per_rank=32, explicitly_destroy=True)
    total = capacity * world
    gateup = torch.empty((local, total, 3072), device='cuda', dtype=torch.bfloat16)
    activated = torch.empty((local, total, hidden), device='cuda', dtype=torch.bfloat16)
    reference = torch.empty_like(activated)
    # Consecutive cases reuse expert storage, including NaN padding.
    output = torch.full_like(activated, -77)
    row_idx = torch.arange(total, device='cuda').view(1, total)
    failures = []
    try:
        for case in ('dummy', 'mixed', 'random60', 'random66', 'hot72', 'hot128'):
            n = dict(dummy=1, mixed=1 if rank % 4 == 0 else rank+2,
                     random60=60, random66=66, hot72=72, hot128=128)[case]
            torch.manual_seed(9100 + n*13 + rank)
            x = torch.randn((n, hidden), device='cuda', dtype=torch.bfloat16)*.1
            if case.startswith('hot'):
                ids = torch.arange(topk, device='cuda').expand(n,-1).contiguous()
            else:
                ids = torch.rand((n, experts),device='cuda').topk(topk,dim=-1).indices
            weights = torch.softmax(torch.randn((n, topk),device='cuda'),dim=-1)
            if case in ('dummy','mixed'):
                ids[0].fill_(-1)
                weights[0].zero_()
                x[0].zero_()
            base = None
            for mode in ('zero','poison','skip'):
                received, counts, handle, event, _ = buffer.low_latency_dispatch(
                    x, ids, weights, capacity, experts, quant_type=1, quant_group_size=0,
                    fp8_round_scale=False, async_finish=False, return_recv_hook=False)
                if event.event is not None:
                    event.current_stream_wait()
                def gemm1():
                    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                        received, (packed1, s1), gateup, counts, expected_m)
                def gemm2(dst):
                    deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                        (q, scale), (packed2, s2), dst, counts, expected_m)
                gemm1()
                # Both variants run on this exact dispatch and first GEMM.
                q0, scale0 = activate_quantize(gateup, activated, counts)
                activated.fill_(float('nan'))
                q, scale = activate_quantize(gateup, activated, counts, scratch_only=True)
                live = (row_idx < counts.view(-1, 1)).unsqueeze(-1)
                no_y = torch.isnan(activated).all()
                q_ok = ((q == q0) | ~live).all()
                scale_ok = ((scale.view(torch.int32) == scale0.view(torch.int32)) | ~live).all()
                # Reference is local to this dispatch. LL can reorder rows across launches.
                reference.zero_()
                deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                    (q0, scale0), (packed2, s2), reference, counts, expected_m)
                if mode == 'zero':
                    output.zero_()
                elif mode == 'poison':
                    output.fill_(float('nan'))
                gemm2(output)
                live = (row_idx < counts.view(-1, 1)).unsqueeze(-1)
                finite = (torch.isfinite(output) | ~live).all()
                same = ((output.view(torch.int16)==reference.view(torch.int16)) | ~live).all()
                bounds = ((counts>=0) & (counts<=total)).all()
                if mode == 'poison':
                    # Force inactive slots back to NaN even when GEMM rounds up its tiles.
                    output.masked_fill_(~live, float('nan'))
                combined = torch.full_like(x,float('nan'))
                res, event, _ = buffer.low_latency_combine(
                    output, ids, weights, handle, out=combined, use_logfmt=False,
                    async_finish=False, return_recv_hook=False)
                if event.event is not None:
                    event.current_stream_wait()
                if mode == 'zero':
                    base = res.clone()
                equal_result = (res.view(torch.int16)==base.view(torch.int16)).all()
                pad_ok = ((ids>=0).any(-1, keepdim=True) | (res==0)).all()
                flags = torch.stack((no_y,q_ok,scale_ok,bounds,finite,same,torch.isfinite(res).all(),
                                     equal_result,pad_ok)).to(torch.int32)
                dist.all_reduce(flags,op=dist.ReduceOp.MIN)
                volume = torch.stack((counts.sum().long(),(ids>=0).sum().long()))
                dist.all_reduce(volume)
                checks=flags.cpu().tolist()
                actual,expected = volume.cpu().tolist()
                ok = all(checks) and actual == expected
                if not ok:
                    failures.append((case, mode, checks, actual, expected))
                if rank == 0:
                    print('LL_CHECK',case,mode,checks,actual,expected,'PASS' if ok else 'FAIL',flush=True)
    finally:
        buffer.destroy()
        dist.destroy_process_group()
    if failures:
        raise RuntimeError(failures)
    if rank == 0:
        print('FLAT_LL_QUALIFIED D16 128 zero poison skip ALL PASS', flush=True)


if __name__ == '__main__':
    main()
