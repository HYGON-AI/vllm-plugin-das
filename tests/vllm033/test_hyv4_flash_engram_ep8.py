# SPDX-License-Identifier: Apache-2.0
"""CPU contracts and eight-rank Gloo exchange for Flash GPU Engram EP8.

Run directly with Python in an environment containing Torch and vLLM. The
default path uses CPU only; it does not initialize an HCU.
"""
import datetime
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist

from hcu_vllm_das.models.hy_v4_flash import engram, engram_ep8 as ep


def config():
    return NS(
        additional_config={ep.KEY: True},
        parallel_config=NS(enable_expert_parallel=True, tensor_parallel_size=1,
                           pipeline_parallel_size=1, decode_context_parallel_size=1,
                           prefill_context_parallel_size=8, data_parallel_size=1),
        scheduler_config=NS(max_num_batched_tokens=20480, max_num_seqs=16),
        compilation_config=NS(cudagraph_capture_sizes=[1, 2, 64]),
        load_config=NS(load_format="safetensors"),
    )


def test_admission():
    cfg = config()
    from hcu_vllm_das.dsv41.profile_worker import local_token_bound

    assert ep.ep8_options(cfg) == local_token_bound(20480, 16, 8) == 2592
    for key, value in ((ep.KEY, 1), ("hyv4_flash_engram_cpu_offload", True),
                       ("hyv4_flash_engram_shared", {}),
                       ("hyv4_flash_engram_ep16", True),
                       ("hy4_flash_supernode16", True)):
        cfg = config()
        cfg.additional_config[key] = value
        try:
            ep.ep8_options(cfg)
        except ValueError:
            continue
        raise AssertionError(key)
    cfg = config()
    cfg.parallel_config.prefill_context_parallel_size = 16
    try:
        ep.ep8_options(cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("PCP16 accepted as EP8")


def test_exchange_shapes():
    tables = [torch.empty(7, 96, device="meta", dtype=torch.bfloat16) for _ in range(4)]
    descriptor = NS(batch_descriptor=NS(num_tokens=40))
    with patch.object(ep, "is_forward_context_available", return_value=True), \
         patch.object(ep, "get_forward_context", return_value=descriptor), \
         patch.object(ep, "get_pcp_group", return_value=NS(world_size=8)), \
         patch.object(ep, "get_ep_group", return_value=NS(device_group=object())), \
         patch.object(dist, "get_world_size", return_value=8), \
         patch.object(dist, "all_to_all_single") as exchange, \
         patch.object(ep, "lookup_rows"):
        for n in (0, 1, 7, 8, 9, 40):
            ids = torch.empty((4, n, 16), device="meta", dtype=torch.int32)
            rows = torch.empty((4, n, 16, 96), device="meta", dtype=torch.bfloat16)
            exchange.reset_mock()
            ep._exchange(ids, tables, [0] * 4, 8, rows)
            assert [tuple(c.args[1].shape) for c in exchange.call_args_list] == (
                [(8, 4, 2, 8), (8, 4, 2, 8, 96)] * 5
            )
        ids = torch.empty((4, 9, 16), device="meta", dtype=torch.int32)
        rows = torch.empty((4, 9, 16, 96), device="meta", dtype=torch.bfloat16)
        descriptor.batch_descriptor.num_tokens = 8
        exchange.reset_mock()
        try:
            ep._exchange(ids, tables, [0] * 4, 8, rows)
        except ValueError:
            assert not exchange.called
        else:
            raise AssertionError("uncoordinated oversize input was accepted")


def fixture(rank):
    tables, owners, starts, sizes = [], [], [], []
    for layer in range(4):
        counts = [5 + (j * 3 + layer) % 11 for j in range(16)]
        sizes.append(counts)
        weight = torch.arange(sum(counts) * 96, dtype=torch.int32).view(-1, 96)
        weight = ((weight * 73 + layer * 7) % 257 - 128).bfloat16()
        tables.append(weight)
        first, stop = 2 * rank, 2 * rank + 2
        start, end = sum(counts[:first]), sum(counts[:stop])
        starts.append(start)
        with patch.object(engram, "get_tensor_model_parallel_world_size", return_value=1), \
             patch.object(engram, "get_tensor_model_parallel_rank", return_value=0):
            item = engram.FlashEmbedding(counts, 96, None, False, ep_head=(first, stop))
        assert (item.head_start, item.head_end) == (0, 16)
        assert (item.vocab_start, item.vocab_end) == (start, end)
        item.embedding.weight.data = weight[start:end].clone()
        assert torch.equal(item.embedding.weight, weight[start:end])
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


def run(rank, uri):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=8,
                            timeout=datetime.timedelta(seconds=120))
    try:
        tables, owners, starts, sizes = fixture(rank)
        lib = torch.library.Library("vllm", "IMPL", "CPU")
        lib.impl("hcu_hyv4_flash_engram_ep8", ep._exchange)
        with patch.object(ep, "get_ep_group", return_value=NS(device_group=dist.group.WORLD)):
            for n, seed in ((0 if rank == 0 else rank + 2, 1), (1, 7), (36, 8), (0, 9)):
                ids, expected = batch(rank, n, seed, tables, sizes)
                rows = ep.prepare_rows(ids, owners, 72)
                torch.testing.assert_close(rows, expected, rtol=0, atol=0)
            # All ranks perform five tiles even when local query counts differ.
            descriptor = NS(batch_descriptor=NS(num_tokens=40))
            with patch.object(ep, "is_forward_context_available", return_value=True), \
                 patch.object(ep, "get_forward_context", return_value=descriptor), \
                 patch.object(ep, "get_pcp_group", return_value=NS(world_size=8)):
                n = (0, 1, 7, 8, 9, 17, 39, 40)[rank]
                ids, expected = batch(rank, n, 11, tables, sizes)
                rows = ep.prepare_rows(ids, owners, 8)
                torch.testing.assert_close(rows, expected, rtol=0, atol=0)
            dist.barrier()
            if rank == 0:
                print("ENGRAM_EP8_CPU_PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    test_admission()
    test_exchange_shapes()
    assert not torch.cuda.is_initialized()
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(
            run, args=((Path(tmp) / "gloo").as_uri(),), nprocs=8, start_method="fork")
    assert not torch.cuda.is_initialized()
