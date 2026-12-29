"""Build the large PCP gather permutation on device from small region metadata."""

import inspect

import numpy as np
import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d

from .indexer_plan_layout import chunk_layout


@triton.jit(do_not_specialize=("local_total", "num_regions"),
            do_not_specialize_on_alignment=("local_total", "num_regions"))
def _pcp_deinterleave_indices(Regions, Output, local_total, num_regions,
                            WORLD: tl.constexpr, INTERLEAVE: tl.constexpr,
                            BLOCK: tl.constexpr):
    region = tl.program_id(1)
    start = tl.load(Regions + region).to(tl.int64)
    local_start = tl.load(Regions + num_regions + region).to(tl.int64)
    padded = tl.load(Regions + 2 * num_regions + region).to(tl.int64)
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    local = ((t // WORLD) // INTERLEAVE) * INTERLEAVE + t % INTERLEAVE
    local = tl.minimum(local, padded - 1)
    source = ((t // INTERLEAVE) % WORLD) * local_total + local_start + local
    tl.store(Output + start + t, source, t < padded * WORLD)


def build_gpu_plan(row_req_idx, row_shard_rows, dcp_world_size, device, interleave=1):
    from vllm.v1.attention.backends.mla.indexer import PCPGlobalChunkPlan

    if interleave < 1:
        raise ValueError("PCP indexer interleave must be positive")
    cu, regions, local_total, total = chunk_layout(row_req_idx, row_shard_rows, dcp_world_size)
    # Both transfers scale with the number of request segments. No host
    # tensor or transfer scales with the full cached context length.
    metadata = async_tensor_h2d(np.concatenate((cu.ravel(), regions.ravel())), device=device)
    device_cu = metadata[:cu.size].view(cu.shape)
    indices = torch.empty(total, dtype=torch.int64, device=device)
    if total:
        _pcp_deinterleave_indices[(triton.cdiv(int(regions[2].max()) * dcp_world_size, 256), regions.shape[1])](
            metadata[cu.size:], indices, local_total, regions.shape[1],
            WORLD=dcp_world_size, INTERLEAVE=interleave, BLOCK=256,
        )
    return PCPGlobalChunkPlan(device_cu[0], device_cu[1], device_cu[2], local_total, total, indices)


def install(config):
    """Enable only for an explicitly selected Flash PCP experiment."""
    import os
    from vllm.v1.attention.backends.mla import indexer

    p = config.parallel_config
    if (os.getenv("HCU_FLASH_P_GPU_INDEXER_PLAN") != "1"
            or (config.additional_config or {}).get("hy4_flash_pcp") is not True
            or p.tensor_parallel_size != 1 or p.prefill_context_parallel_size not in (2, 4, 8, 16)
            or p.pipeline_parallel_size != 1 or p.data_parallel_size != 1):
        return False
    original = indexer.build_pcp_global_chunk_plan
    if getattr(original, "_hcu_flash_gpu_plan", False):
        return True
    expected = ("row_req_idx", "row_shard_rows", "dcp_world_size", "device", "interleave")
    if tuple(inspect.signature(original).parameters) != expected:
        raise RuntimeError("Core PCP chunk-plan interface changed")

    def build(*args, **kwargs):
        return build_gpu_plan(*args, **kwargs)

    build._hcu_flash_gpu_plan = True
    indexer.build_pcp_global_chunk_plan = build
    return True
