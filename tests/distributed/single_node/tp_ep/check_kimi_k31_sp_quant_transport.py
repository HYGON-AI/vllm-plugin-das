# SPDX-License-Identifier: Apache-2.0
import os
import torch
import torch.distributed as dist
from vllm_hcu.patch.worker.op_opt._kimi_k3_sp_shared_quant import pack_pair, unpack_pair

def main():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    for rows in (1, 5, 32):
        torch.manual_seed(315 + rows)
        q = torch.randint(-127, 128, (rows * world, 7168), dtype=torch.int8, device='cuda')
        scales = torch.logspace(-35, 20, rows * world, device='cuda').reshape(-1, 1)
        pair = q[rank * rows:(rank + 1) * rows], scales[rank * rows:(rank + 1) * rows]
        packet = pack_pair(pair)
        gathered = packet.new_empty((packet.numel() * world,))
        def pipeline():
            dist.all_gather_into_tensor(gathered, packet)
            quantized, actual_scales = unpack_pair(gathered, 7168, world)
            return quantized.contiguous(), actual_scales.contiguous()
        for _ in range(3):
            result = pipeline()
        torch.cuda.synchronize()
        assert torch.equal(result[0], q)
        assert torch.equal(result[1].view(torch.int32), scales.view(torch.int32))
        dist.barrier()
        with torch.cuda.graph(graph := torch.cuda.CUDAGraph()):
            result = pipeline()
        q.add_(1)
        scales.mul_(.5)
        packet.copy_(pack_pair(pair))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(result[0], q)
        assert torch.equal(result[1].view(torch.int32), scales.view(torch.int32))
        del graph
        dist.barrier()
        if rank == 0:
            print(f'PASS TP{world} rows_per_rank={rows}: byte-exact all-gather and changed-input Graph replay', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
