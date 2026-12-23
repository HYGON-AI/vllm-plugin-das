# SPDX-License-Identifier: Apache-2.0
"""Invalidate recycled 64-slot blocks across the HY4 hot tables in one launch."""
from types import MethodType
import os
from ...environment import fp8_fusions_enabled
import torch
from vllm.triton_utils import tl, triton

@triton.jit(do_not_specialize=["NB"])
def _invalidate(Tables, States, Blocks, NB, WIDTH: tl.constexpr,
                STEP: tl.constexpr, TILE: tl.constexpr):
    layer = tl.program_id(2)
    table = Tables[0]
    for i in tl.static_range(1, 12):
        if layer == i:
            table = Tables[i]
    r = tl.program_id(1)
    state = tl.load(States + r)
    # Each destination is written by its first occurrence only.
    rr = tl.arange(0, 128)
    prev = tl.load(States + rr, rr < r, -1)
    if tl.sum((prev == state).to(tl.int32), 0) == 0:
        j = tl.program_id(0) * TILE + tl.arange(0, TILE)
        slot = tl.load(table + state * WIDTH + j, j < WIDTH, -1)
        bid = slot >> 6
        pos = tl.full([TILE], 0, tl.int32)
        for t in tl.static_range(0, STEP):
            skip = 1 << (STEP - 1 - t)
            q = pos + skip
            cand = tl.load(Blocks + q, q < NB, 2147483647)
            pos = tl.where(cand <= bid, q, pos)
        match = tl.load(Blocks + pos)
        tl.store(table + state * WIDTH + j, -1, (j < WIDTH) & (slot >= 0) & (match == bid))


def run(tables, block_ids, ids):
    if not block_ids or not ids.numel():
        return
    b = sorted(set(block_ids))
    staging = torch.tensor(b, dtype=torch.int32, pin_memory=True)
    blocks = staging.to(ids.device, non_blocking=True)
    height, width = tables[0].shape
    # Retain the index_select bounds check without staging the hot rows.
    labels = torch.arange(height, device=ids.device, dtype=torch.int32)
    states = labels.index_select(0, ids)
    step = 8  # At most 256 distinct blocks. Avoid JIT variants by block count.
    _invalidate[(triton.cdiv(width,512), ids.numel(), 12)](
        tables, states, blocks, len(b), width, step, 512, num_warps=4)

def eligible(worker, ids, blocks):
    if not (
        torch.version.hip and fp8_fusions_enabled()
        and worker.kernel_block_size == 64
        and isinstance(blocks, list) and 0 < len(blocks) <= 256
        and all(type(b) is int and 0 <= b < (1 << 25) for b in blocks)
        and ids.is_cuda and ids.ndim == 1 and 0 < ids.numel() <= 128
        and ids.dtype in (torch.int32, torch.int64)
        and ids.device.index == torch.cuda.current_device()
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_properties(ids.device).gcnArchName.split(':')[0] == 'gfx936'
        and len(worker.leader_runtimes) == 12
    ):
        return None
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    if any(type(r) is not HiSparseRuntime or 'invalidate_sorted_slots' in vars(r)
           for r in worker.leader_runtimes):
        return None
    tables = tuple(r.index_group.device_global_indices for r in worker.leader_runtimes)
    dims = tables[0].shape
    if not (len(dims) == 2 and 0 < dims[0] <= 128 and 0 < dims[1] <= 32768):
        return None
    ranges = []
    for t in tables:
        if not (t.is_contiguous() and t.shape == dims and t.device == ids.device
                and t.dtype == torch.int32):
            return None
        ranges.append(t.data_ptr())
    ranges.sort()
    if any(b - a < 4 * dims[0] * dims[1] for a, b in zip(ranges, ranges[1:])):
        return None
    return tables


def _invalidate_blocks(worker, block_ids, request_state_indices):
    pid, original = worker._hy4_original_invalidation
    if pid != os.getpid():
        raise RuntimeError("HiSparse invalidation bound in another process")
    tables = eligible(worker, request_state_indices, block_ids)
    if tables is None:
        return original(block_ids, request_state_indices)
    run(tables, block_ids, request_state_indices)
    worker._hy4_invalidations += 1


def install(worker):
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker

    if type(worker) is not HiSparseConnectorWorker or "invalidate_blocks" in vars(worker):
        return
    worker._hy4_original_invalidation = (os.getpid(), worker.invalidate_blocks)
    worker._hy4_invalidations = 0
    worker.invalidate_blocks = MethodType(_invalidate_blocks, worker)
