# SPDX-License-Identifier: Apache-2.0
"""Node-local shared host storage for frozen Flash Engram tables."""

from __future__ import annotations

import gc
import logging
import mmap
import os
from pathlib import Path
import tempfile
import weakref

logger = logging.getLogger(__name__)
_CHUNK = 4 * 1024**3
_SHM = "/dev/shm"
_failed_registrations = []


def _group_rank(group):
    return getattr(group, "rank_in_group", getattr(group, "rank", 0))


def _group_size(group):
    return getattr(group, "world_size", 1)


def resolve_share_group(vllm_config, cpu_offload):
    """Return the co-located ranks that hold the same TP-local Engram shard."""
    if not cpu_offload:
        return None
    storage = getattr(vllm_config, "engram_config", None)
    if storage is not None and getattr(storage, "dp_shared_memory", None) is False:
        return None
    parallel = vllm_config.parallel_config
    try:
        from vllm.distributed import get_dp_group, get_pcp_group
    except Exception:
        return None
    try:
        if getattr(parallel, "prefill_context_parallel_size", 1) > 1:
            group = get_pcp_group()
        elif getattr(parallel, "data_parallel_size", 1) > 1:
            group = get_dp_group()
        else:
            return None
    except Exception:
        return None
    if group is None or _group_size(group) <= 1:
        return None
    return group


def _release(mapping, pointers, hip):
    failed = False
    for pointer in reversed(pointers):
        try:
            hip.unregister(pointer)
        except Exception:
            failed = True
            logger.exception("Shared Flash Engram host unregister failed")
    if failed:
        _failed_registrations.append((mapping, pointers, hip))


def _register_mapping(tensor, mapping, owner):
    from hcu_vllm_das.engram_host import runtime

    pointers = []
    hip = runtime()
    try:
        pointer = tensor.data_ptr()
        if pointer % mmap.PAGESIZE:
            raise RuntimeError("Shared Flash Engram mapping is not page aligned")
        for offset in range(0, len(mapping), _CHUNK):
            hip.register(pointer + offset, min(_CHUNK, len(mapping) - offset))
            pointers.append(pointer + offset)
        if not tensor.is_pinned() or not hip.device_pointer(pointer):
            raise RuntimeError("Shared Engram registration did not produce pinned UVA storage")
    except BaseException:
        _release(mapping, pointers, hip)
        raise
    finalizer = weakref.finalize(owner, _release, mapping, pointers, hip)
    finalizer.atexit = False
    return pointers


def allocate_shared_table(shape, dtype, group, *, shm_path=_SHM, register=True):
    """Map one /dev/shm table across a node-local sharing group."""
    import numpy as np
    import torch

    if dtype != torch.bfloat16 or len(shape) != 2:
        raise ValueError("Shared Flash Engram currently supports BF16 2-D tables")
    nbytes = int(shape[0]) * int(shape[1]) * dtype.itemsize
    if nbytes <= 0:
        raise ValueError("Shared Flash Engram requires a nonempty table")
    rounded = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    rank = _group_rank(group)
    path = error = None
    backing = None
    if rank == 0:
        try:
            if not os.path.isdir(shm_path):
                raise RuntimeError(f"{shm_path} is not mounted")
            stat = os.statvfs(shm_path)
            free = stat.f_bavail * stat.f_frsize
            if rounded > free:
                raise RuntimeError(
                    f"shared Engram table needs {rounded} bytes, {shm_path} has {free}"
                )
            backing = tempfile.NamedTemporaryFile(prefix="hy4_engram_", dir=shm_path)
            backing.truncate(rounded)
            path = backing.name
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    path, error = group.broadcast_object((path, error))
    if error is not None:
        raise RuntimeError("Flash Engram shared-memory creation failed: " + error)

    mapping = None
    try:
        with open(path, "r+b") as handle:
            mapping = mmap.mmap(handle.fileno(), rounded, flags=mmap.MAP_SHARED)
        mapping.madvise(mmap.MADV_NOHUGEPAGE)
        owner = np.frombuffer(mapping, dtype=np.uint8, count=nbytes)
        tensor = torch.from_numpy(owner).view(dtype).view(shape)
        # Keep the name until every rank has opened the file, then unlink.
        group.barrier()
    except BaseException:
        if mapping is not None:
            mapping.close()
        raise
    finally:
        if backing is not None:
            backing.close()

    if register:
        _register_mapping(tensor, mapping, owner)
    tensor._hcu_flash_engram_mapping = mapping
    logger.info(
        "Shared Flash Engram table: shape=%s bytes=%d group_rank=%d/%d",
        tuple(shape), rounded, rank, _group_size(group),
    )
    return tensor


def publish_shared_table(tensor, shard, group):
    """Leader writes the TP-local shard; peers wait before lookup."""
    if _group_rank(group) == 0:
        tensor.copy_(shard)
    group.barrier()
    return tensor
