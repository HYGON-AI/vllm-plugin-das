"""Real eight-rank Flash W4A8 arithmetic, routing and empty-rank retirement."""
import datetime
import json
import os
from types import SimpleNamespace as NS

import torch
import torch.distributed as dist
from deepgemm import mega
from hcu_vllm_das.models.hy_v4_flash.megamoe_w4a8 import _FlashW4A8Tile


def quantize(x):
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 127
    return (x / scale).round().clamp(-127, 127) * scale


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=120))
    world = dist.get_world_size()
    assert world == 8
    hidden = intermediate = 1536
    experts, topk = 512, 16
    capacity = int(os.environ.get('MEGAMOE_NUMERICS_CAPACITY', '64'))
    assert capacity in (64, 2048, 4096, 4128)
    local = experts // world
    torch.manual_seed(5678)
    # Same integer matrices across experts, expert-specific output scales.
    # This makes a compact independent reference sensitive to routed expert IDs.
    w1 = torch.randint(0, 16, (2 * intermediate, hidden), dtype=torch.uint8, device='cuda')
    w2 = torch.randint(0, 16, (hidden, intermediate), dtype=torch.uint8, device='cuda')
    s1 = torch.full((local, 2 * intermediate), .01, device='cuda')
    factors = torch.arange(rank * local + 1, (rank + 1) * local + 1, device='cuda') / experts
    s2 = (.01 * factors[:, None]).expand(local, hidden).contiguous()
    l1, l2 = mega.transform_weights_for_mega_moe(
        (w1[None].expand(local, -1, -1).contiguous(), s1),
        (w2[None].expand(local, -1, -1).contiguous(), s2), mode='w4a8')
    buffer = mega.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, experts, capacity, topk, hidden, intermediate, quant_mode='w4a8')
    tile = object.__new__(_FlashW4A8Tile)
    tile.buffer, tile.l1, tile.l2, tile.mega = buffer, l1, l2, mega
    tile.stage_empty = False
    tile.moe_config = NS(hidden_dim=hidden, experts_per_token=topk)
    tile.quant_config = NS(gemm1_clamp_limit=10.)
    # HIPC carries signed two's-complement nibbles. CT offset-binary has
    # already been converted before this native packer is called.
    w1_ref = torch.where(w1 < 8, w1.float(), w1.float() - 16) * .01
    w2_ref = torch.where(w2 < 8, w2.float(), w2.float() - 16) * .01
    errors = []
    try:
        # All-empty collective first reproduces the short-workspace warmup.
        for iteration in range(5):
            rows = (capacity if iteration == 4 else
                    0 if iteration == 0 or rank == iteration - 1 else 3 + rank)
            torch.manual_seed(9000 + rank * 4 + iteration)
            x = torch.randn((rows, hidden), device='cuda', dtype=torch.bfloat16) * .1
            ids = ((torch.arange(rows * topk, device='cuda').reshape(rows, topk)
                    * 17 + rank * 31 + iteration * 7) % experts).long()
            weights = torch.full((rows, topk), 1. / topk, device='cuda')
            output = torch.empty_like(x)
            tile.run(output, x, ids, weights)
            torch.cuda.synchronize()
            if rows:
                gu = (quantize(x.float()) @ w1_ref.T).to(torch.bfloat16).float()
                gate, up = gu.chunk(2, dim=-1)
                gate = gate.clamp(max=10.)
                up = up.clamp(-10., 10.)
                activated = torch.nn.functional.silu(gate) * up
                reference = quantize(activated) @ w2_ref.T
                factor = (((ids.float() + 1) / experts) * weights).sum(-1, keepdim=True)
                reference *= factor
                delta = output.float() - reference
                relative_l2 = (delta.norm() / reference.norm().clamp_min(1e-6)).item()
                max_abs = delta.abs().max().item()
                assert torch.isfinite(output).all()
                assert relative_l2 < .04, (rank, iteration, relative_l2, max_abs)
                errors.append({'iteration': iteration, 'relative_l2': relative_l2,
                               'max_abs': max_abs})
            assert buffer._w4a8_hang_fix.pending is None
            dist.barrier()
        results = [None] * world
        dist.all_gather_object(results, errors)
        if rank == 0:
            result = {'result': 'passed', 'ranks': world, 'hidden': hidden,
                      'intermediate': intermediate, 'experts': experts, 'topk': topk,
                      'capacity': capacity, 'full_capacity_each_rank': True,
                      'hang_fix': True, 'all_empty_warmup': True, 'per_rank': results}
            print(json.dumps(result), flush=True)
    finally:
        buffer.destroy()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
