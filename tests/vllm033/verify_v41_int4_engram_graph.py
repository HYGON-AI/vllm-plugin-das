# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun --standalone --nproc-per-node=8 on a V4.1 INT4 checkpoint.

Use small tables of real packed rows. Substitute the DP context and the TP1
rank accessors, retaining device collectives, registered HIP storage, lookup,
gather, head reordering, graph capture and replay. No model service needed.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors import safe_open
from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.common import engram as native

from hcu_vllm_das import v41_target_engram as host


HEADS, WIDTH, PER_HEAD = 24, 256, 128
SLOTS = (6, 24, 30, 64, 252)


class DPGroup:
    def __init__(self):
        self.world_size = dist.get_world_size()
        self.rank_in_group = dist.get_rank()

    def all_gather(self, x, dim):
        assert dim == 0
        dst = x.new_empty((self.world_size * x.shape[0], *x.shape[1:]))
        dist.all_gather_into_tensor(dst, x)
        return dst


def sample(path, layer):
    index = json.loads((path / "model.safetensors.index.json").read_text())
    key = f"layers.{layer}.engram.embed."

    def rows(field):
        with safe_open(path / index["weight_map"][key + field],
                       framework="pt", device="cpu") as f:
            data = f.get_slice(key + field)
            length = data.get_shape()[0]
            starts = [i * (length - PER_HEAD) // (HEADS - 1) for i in range(HEADS)]
            return torch.cat([data[i:i + PER_HEAD] for i in starts])

    words = rows("weight_packed")
    scales = rows("weight_scale")
    assert words.dtype == torch.int32 and scales.dtype == torch.bfloat16
    # Independent CPU reference in offset-binary, least significant nibble first.
    values = ((words.long().unsqueeze(-1) >> (torch.arange(8) * 4)) & 15) - 8
    ref = (values.reshape(-1, WIDTH) * scales.float().repeat_interleave(32, 1))
    assert torch.isfinite(ref).all() and torch.count_nonzero(ref)
    return words, scales, ref.bfloat16()


def run_layer(group, model, layer_id, scratch):
    words, scales, ref = sample(model, layer_id)
    table = host.HcuV41HostEmbedding(HEADS * PER_HEAD, WIDTH, (PER_HEAD,) * HEADS,
                                     cpu_offload=True)
    assert table._hcu_int4 and table.dp_size == 8 and table.tp_size == 1
    assert table.weight.is_pinned() and table.weight_scale_inv.is_pinned()
    table.weight.weight_loader(table.weight, words)
    table.weight_scale_inv.weight_loader(table.weight_scale_inv, scales)
    layer = object.__new__(host.HcuV41HostEngram)
    torch.nn.Module.__init__(layer)
    layer.embed_tokens = table
    with torch.device("cuda"):
        layer._init_staging(max(SLOTS), WIDTH)
    assert layer._prefetch_stream is None and layer._prefetch_done is None
    ptrs = [t.data_ptr() for t in table._storage()] + [layer.staged_rows.data_ptr()]
    rank = group.rank_in_group
    results = []
    for slot in SLOTS:
        scratch.num_tokens_across_dp_cpu = torch.full((8,), slot, dtype=torch.int32)
        ids = torch.zeros(slot, HEADS, dtype=torch.int32, device="cuda")

        def invoke():
            hashes = native.gather_engram_hashes(ids)
            layer.prepare_embeddings(hashes)
            return layer.embed(ids)

        for _ in range(12 if slot == SLOTS[0] else 3):
            invoke()
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = invoke()
        torch.cuda.synchronize()
        static = out.data_ptr()
        previous = None
        for step, scenario in enumerate(("dense", "ragged", "empty_rank", "all_padding", "refill")):
            live = (slot, max(1, slot - rank - 1), 0 if rank % 2 else slot, 0, slot)[step]
            offsets = torch.arange(HEADS, dtype=torch.int32) * PER_HEAD
            local = ((torch.arange(slot)[:, None] * 7 + torch.arange(HEADS)
                      + rank * 11 + step * 29 + layer_id) % PER_HEAD).int()
            local[0, :2] = torch.tensor([0, PER_HEAD - 1])
            batch = local + offsets
            batch[live:] = -1
            expected = ref[batch.long().clamp_min(0)]
            expected[live:] = 0
            ids.copy_(batch)
            eager = invoke().clone()
            # Poison both reusable buffers so stale outputs cannot pass.
            out.fill_(float("nan"))
            layer.staged_rows.fill_(float("nan"))
            graph.replay()
            actual = out.cpu()
            assert out.data_ptr() == static
            assert [t.data_ptr() for t in table._storage()] + [layer.staged_rows.data_ptr()] == ptrs
            torch.testing.assert_close(actual, eager.cpu(), rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if scenario == "refill":
                assert previous is not None and torch.count_nonzero(previous) == 0
                assert torch.count_nonzero(actual)
            previous = actual
            results.append(dict(layer=layer_id, slot=slot, rank=rank, live=live,
                                scenario=scenario, checked=actual.numel(), max_abs=0))
        del graph, out
    return results


def main(model, output):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        group = DPGroup()
        assert group.world_size == 8
        settings = NS(cpu_offload=True, dp_shared_memory=False, embedding_across_dp=True,
                      use_thp=False)
        parallel = NS(tensor_parallel_size=1, data_parallel_size=8, pipeline_parallel_size=1,
                      prefill_context_parallel_size=1, decode_context_parallel_size=1,
                      enable_eplb=False, enable_elastic_ep=False, enable_dbo=False)
        cfg = NS(parallel_config=parallel, engram_config=settings, use_v2_model_runner=True,
                 model_config=NS(enforce_eager=False, hf_config=NS(engram_layer_ids=[1, 14])),
                 quant_config=NS(engram_embed_int4=True), lora_config=None,
                 compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE))
        scratch = NS()
        stream = torch.cuda.Stream()
        results = []
        with ExitStack() as stack:
            stack.enter_context(torch.cuda.stream(stream))
            stack.enter_context(torch.no_grad())
            stack.enter_context(patch.object(host, "get_current_vllm_config", lambda: cfg))
            stack.enter_context(patch.multiple(
                native, get_tensor_model_parallel_world_size=lambda: 1,
                get_tensor_model_parallel_rank=lambda: 0,
                get_engram_dp_size=lambda: group.world_size,
                get_engram_dp_group=lambda: group, get_dp_group=lambda: group,
                get_forward_context=lambda: NS(dp_metadata=scratch)))
            host.validate_host_config(cfg)
            for layer in (1, 14):
                results.extend(run_layer(group, model, layer, scratch))
        torch.cuda.synchronize()
        dist.barrier()
        path = output / f"rank-{group.rank_in_group}.json"
        path.write_text(json.dumps(results, indent=2))
        print(f"rank {group.rank_in_group}: {len(results)} exact replay checks", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
