# SPDX-License-Identifier: Apache-2.0
"""CPU contracts and a standalone 16-rank Gloo test for HY4 Flash Engram.

Run as a script for the distributed CPU check. For an isolated HCU test use
torchrun --standalone --nproc-per-node=16 <this file> --hcu on reserved nodes.
No HCU work is performed by the default invocation.
"""
import argparse
import datetime
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from hcu_vllm_das.models.hy_v4_flash import engram_ep16 as ep
from hcu_vllm_das.models.hy_v4_flash import engram


def config(pcp):
    return NS(
        additional_config={ep.KEY: True, 'hy4_flash_supernode16': True},
        parallel_config=NS(enable_expert_parallel=True, tensor_parallel_size=1,
                           pipeline_parallel_size=1, decode_context_parallel_size=1,
                           prefill_context_parallel_size=16 if pcp else 1,
                           data_parallel_size=1 if pcp else 16),
        scheduler_config=NS(max_num_batched_tokens=40960 if pcp else 72, max_num_seqs=1024 if pcp else 11),
        compilation_config=NS(cudagraph_capture_sizes=[1, 2, 64, 66]),
        load_config=NS(load_format='safetensors'),
    )


def test_admission():
    for name in ('hcu_hyv4_flash_engram_ep16', 'hcu_hyv4_flash_engram_lookup_rows'):
        assert torch._C._dispatch_has_kernel_for_dispatch_key('vllm::' + name, 'CUDA'), name
    assert ep.ep16_options(config(True)) == 4608
    assert ep.ep16_options(config(False)) == 72
    for key, value in ((ep.KEY, 1), ('hyv4_flash_engram_cpu_offload', True),
                       ('hyv4_flash_engram_shared', {}), ('hy4_flash_supernode16', False)):
        cfg = config(False)
        cfg.additional_config[key] = value
        try:
            ep.ep16_options(cfg)
        except ValueError:
            continue
        raise AssertionError(key)
    cfg = config(True)
    cfg.additional_config = {}
    assert ep.ep16_options(cfg) == 0


def test_profile_collective_count():
    # Keep real P/D geometries but count collectives on shape-only tensors.
    # The standalone Gloo check below verifies actual values with smaller tiles.
    tables = [torch.empty(7, 96, device="meta", dtype=torch.bfloat16) for _ in range(4)]
    context = NS(batch_descriptor=NS(num_tokens=40960))
    pcp = NS(world_size=16)
    with patch.object(ep, "is_forward_context_available", return_value=True), \
         patch.object(ep, "get_forward_context", return_value=context), \
         patch.object(ep, "get_pcp_group", return_value=pcp), \
         patch.object(ep, "get_ep_group", return_value=NS(device_group=object())), \
         patch.object(dist, "get_world_size", return_value=16), \
         patch.object(dist, "all_to_all_single") as exchange, \
         patch.object(ep, "lookup_rows"):
        def check(n, slots, count):
            ids = torch.empty((4, n, 16), device="meta", dtype=torch.int32)
            output = torch.empty((4, n, 16, 96), device="meta", dtype=torch.bfloat16)
            exchange.reset_mock()
            ep._exchange(ids, tables, [0] * 4, slots, output)
            assert [tuple(c.args[1].shape) for c in exchange.call_args_list] == (
                [(16, 4, slots), (16, 4, slots, 96)] * count
            )

        for n in (40960, 4609, 4608, 1, 0):
            check(n, 4608, 9)
        context.batch_descriptor.num_tokens = 4608
        check(4608, 4608, 1)
        context.batch_descriptor.num_tokens = 0
        check(0, 4608, 1)
        pcp.world_size = 1
        for n in (0, 1, 72):
            context.batch_descriptor.num_tokens = n
            check(n, 72, 1)
        context.batch_descriptor.num_tokens = 40960
        check(72, 72, 1)
        for pcp_size, descriptor, n, slots in (
            (1, NS(num_tokens=73), 73, 72),
            (16, NS(num_tokens=4608), 4609, 4608),
            (16, None, 4609, 4608),
        ):
            pcp.world_size = pcp_size
            context.batch_descriptor = descriptor
            try:
                check(n, slots, 1)
            except ValueError as exc:
                assert "geometry" in str(exc)
                assert not exchange.called
            else:
                raise AssertionError("uncoordinated oversize input was accepted")


def fixture(rank, device):
    # Different widths in all 64 shards. The intended checkpoint is BF16
    # even when its outer model config has an FP8 hint.
    tables, owners, starts, sizes = [], [], [], []
    for layer in range(4):
        counts = [5 + (j * 3 + layer) % 11 for j in range(16)]
        sizes.append(counts)
        weight = torch.arange(sum(counts)*96, dtype=torch.int32).view(-1, 96)
        weight = ((weight * 73 + layer * 7) % 257 - 128).bfloat16()
        tables.append(weight)
        start = sum(counts[:rank])
        starts.append(start)
        with patch.object(engram, 'get_tensor_model_parallel_world_size', return_value=1), \
             patch.object(engram, 'get_tensor_model_parallel_rank', return_value=0), torch.device(device):
            item = engram.FlashEmbedding(counts, 96, None, False, ep_head=rank)
        assert (item.head_start, item.head_end) == (0, 16)
        assert (item.vocab_start, item.vocab_end) == (start, start + counts[rank])
        local = weight.narrow(0, start, counts[rank])
        if device.type == "cuda":
            item.load_weight('weight', weight)
        else:
            item.embedding.weight.data = local.clone()
        assert torch.equal(item.embedding.weight.cpu(), local)
        owners.append(item)
    return tables, owners, starts, sizes


def batch(rank, n, seed, tables, sizes):
    ids = torch.empty((4, n, 16), dtype=torch.int32)
    expected = torch.zeros((4, n, 16, 96), dtype=torch.bfloat16)
    for layer, (table, widths) in enumerate(zip(tables, sizes)):
        for head, width in enumerate(widths):
            begin = sum(widths[:head])
            rows = (torch.arange(n) * 3 + seed + rank + layer) % width + begin
            if n >= 4:
                rows[0], rows[1], rows[-1] = begin, begin + width - 1, -1
            valid = rows >= 0
            ids[layer, :, head] = rows
            expected[layer, valid, head] = table[rows[valid]]
    return ids, expected


def run(rank, uri, hcu):
    torch.set_num_threads(1)
    if hcu:
        torch.cuda.set_device(rank)
    device = torch.device('cuda', rank) if hcu else torch.device('cpu')
    dist.init_process_group("nccl" if hcu else "gloo", init_method=uri, rank=rank,
                            world_size=16, timeout=datetime.timedelta(seconds=120))
    try:
        tables, owners, starts, sizes = fixture(rank, device)
        group = NS(device_group=dist.group.WORLD)
        with patch.object(ep, 'get_ep_group', return_value=group):
            # A real Gloo collective, routed via the production custom op.
            if not hcu:
                lib = torch.library.Library("vllm", "IMPL", "CPU")
                lib.impl("hcu_hyv4_flash_engram_ep16", ep._exchange)
            for n, seed in [(0 if not rank else rank+2, 1), (72, 7), (1, 8), (0, 9), (36, 10)]:
                ids, expected = batch(rank, n, seed, tables, sizes)
                ids = ids.to(device)
                rows = ep.prepare_rows(ids, owners, 72)
                torch.testing.assert_close(rows.cpu(), expected, rtol=0, atol=0)
            # Scale both profile dimensions by 256 (40960/4608 -> 160/18).
            # Exercise nine tiles, including the partial last tile and empty
            # contributors. Keep the 36-row DP batch for the graph test.
            ctx = NS(batch_descriptor=NS(num_tokens=160))
            with patch.object(ep, "is_forward_context_available", return_value=True), \
                 patch.object(ep, "get_forward_context", return_value=ctx), \
                 patch.object(ep, "get_pcp_group", return_value=NS(world_size=16)):
                local_n = (0, 1, 17, 18, 19, 72, 159, 160)[rank % 8]
                p_ids, p_expected = batch(rank, local_n, 11, tables, sizes)
                p_rows = ep.prepare_rows(p_ids.to(device), owners, 18)
                torch.testing.assert_close(p_rows.cpu(), p_expected, rtol=0, atol=0)
            if hcu:
                dist.barrier()
                # Capture on a side stream after eager collectives have been warmed.
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    ep.prepare_rows(ids, owners, 72)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    static = ep.prepare_rows(ids, owners, 72)
                for seed in (15, 42):
                    changed, expected = batch(rank, 36, seed, tables, sizes)
                    ids.copy_(changed)
                    graph.replay()
                    torch.testing.assert_close(static.cpu(), expected, rtol=0, atol=0)
                # Release captured RCCL work before destroying its communicator.
                torch.cuda.synchronize()
                graph.reset()
                del graph, static
                torch.cuda.synchronize()
            dist.barrier()
            if not rank:
                print('ENGRAM_EP16_PASS', dist.get_backend(), 'graph_replay', hcu, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hcu', action='store_true')
    opts = parser.parse_args()
    test_admission()
    if opts.hcu:
        assert int(os.environ['LOCAL_WORLD_SIZE']) == int(os.environ['WORLD_SIZE']) == 16
        run(int(os.environ['LOCAL_RANK']), 'env://', True)
    else:
        assert not torch.cuda.is_initialized()
        with tempfile.TemporaryDirectory() as tmp:
            uri = (Path(tmp)/'gloo').as_uri()
            torch.multiprocessing.start_processes(run, args=(uri, False), nprocs=16, start_method='fork')
        assert not torch.cuda.is_initialized()
