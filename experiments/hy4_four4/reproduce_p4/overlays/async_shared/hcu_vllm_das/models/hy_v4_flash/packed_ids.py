# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-instance int32 CPU token staging for MRV2 text workers."""
import os
from array import array
from types import MethodType

import numpy as np

from .indexpool_dynamic_gate import small_producer


def _packed_or_original(ids):
    # Only large lists need acceleration. On CPython an unsigned array packs a
    # list of normal, non-negative token IDs without a Python-level loop.
    if type(ids) is not list or len(ids) < 8192:
        return ids
    try:
        packed = array('I', ids)
    except (OverflowError, ValueError, TypeError):
        # Negative placeholders, special objects or non-integral IDs follow
        # exactly the original path. No UVA slot has advanced at this point.
        return ids
    words = np.frombuffer(packed, dtype=np.int32)
    if words.min() < 0:
        # Preserve Core's own validation of values outside signed int32.
        return ids
    return words


def _packed_copy_to_uva(pool, x):
    # Core owns size growth, host copy, buffer cycling and the device view.
    return type(pool).copy_to_uva(pool, _packed_or_original(x))


def _native_copy_to_uva(pool, x):
    if type(x) is list and len(x) >= 8192:
        raw = pool._hy4_pack_ids(x)
        if raw is not None:
            x = np.frombuffer(raw, dtype=np.int32)
            if not pool._hy4_pack_seen:
                from vllm.logger import init_logger
                init_logger(__name__).info('HY4 Flash P native int32 first payload n=%d', len(x))
                pool._hy4_pack_seen = True
    # Exactly one Core call, including on fallback. Never retry after slot advancement.
    return type(pool).copy_to_uva(pool, x)


class _IdChunks:
    """Stage immutable snapshots. Core 0.33 still owns slot reuse and device writes."""
    def __init__(self, pack):
        self.pack = pack
        self.clear()

    def __len__(self):
        return self.count

    def clear(self):
        self.parts = []
        self.count = 0
        self.flat = None

    def _fallback(self):
        if self.flat is None:
            self.flat = []
            for part in self.parts:
                self.flat.extend(part.tolist())
            self.parts.clear()
        return self.flat

    def extend(self, row):
        if (self.flat is None and type(row) is array and row.typecode == 'i'
                and row.itemsize == 4 and len(row) >= 8192):
            # Keep the original stage_write snapshot semantics, including if
            # a caller later mutates an array or reuses its backing store.
            self.parts.append(np.frombuffer(row, dtype=np.int32).copy())
            self.count += len(row)
            if not getattr(self, '_array_seen', False):
                print(f'HY4_RPC_ARRAY direct pid={os.getpid()} tokens={len(row)}', flush=True)
                self._array_seen = True
            return
        if self.flat is None and type(row) is list and len(row) >= 8192:
            data = self.pack(row)
            if data is not None:
                self.parts.append(np.frombuffer(data, dtype=np.int32))
                self.count += len(row)
                return
        buf = self._fallback()
        buf.extend(row)
        self.count = len(buf)

    def append(self, value):
        self._fallback().append(value)
        self.count += 1

    def payload(self):
        if self.flat is not None:
            return self.flat
        if not self.parts:
            return []
        if len(self.parts) == 1:
            return self.parts[0]
        return np.concatenate(self.parts)



class _LinearChunks(_IdChunks):
    """Reusable per-worker CPU snapshot. Core copies it synchronously to its own slot."""
    def __init__(self, pack):
        self.storage = np.empty(0, dtype=np.int32)
        super().__init__(pack)

    def _save(self, src):
        end = self.count + len(src)
        if end > len(self.storage):
            dst = np.empty(1 << (end - 1).bit_length(), dtype=np.int32)
            dst[:self.count] = self.storage[:self.count]
            self.storage = dst
        self.storage[self.count:end] = src
        self.count = end
        self.parts.append(None)  # Only the number of rows is logged.

    def extend(self, row):
        if self.flat is None and type(row) is array and row.typecode == 'i' and row.itemsize == 4 and len(row) >= 8192:
            self._save(np.frombuffer(row, dtype=np.int32))
            if not getattr(self, '_array_seen', False):
                print(f'HY4_RPC_ARRAY direct linear pid={os.getpid()} tokens={len(row)}', flush=True)
                self._array_seen = True
            return
        if self.flat is None and type(row) is list and len(row) >= 8192:
            raw = self.pack(row)
            if raw is not None:
                self._save(np.frombuffer(raw, dtype=np.int32))
                return
        buf = self._fallback()
        buf.extend(row)
        self.count = len(buf)

    def _fallback(self):
        if self.flat is None:
            self.flat = self.storage[:self.count].tolist()
            self.parts.clear()
        return self.flat

    def payload(self):
        if self.flat is not None or not self.count:
            return super().payload()
        return self.storage[:self.count]


def _chunks_to_uva(pool, chunks):
    if isinstance(chunks, _IdChunks):
        contents = chunks.payload()
        if not pool._hy4_pack_seen and isinstance(contents, np.ndarray):
            print(f'HY4 Flash P int32 chunks pid={os.getpid()} '
                  f'rows={len(chunks.parts)} tokens={len(contents)}', flush=True)
            pool._hy4_pack_seen = True
    else:
        contents = chunks
    return type(pool).copy_to_uva(pool, contents)


def bind_packed_ids(runner, *, native=False, chunks=False):
    import torch
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBufferPool

    target = getattr(getattr(runner, 'req_states', None), 'all_token_ids', None)
    pool = getattr(target, 'write_contents', None)
    if (type(target) is not StagedWriteTensor or type(pool) is not UvaBufferPool
            or target.dtype != torch.int32 or pool.dtype != torch.int32
            or array('I').itemsize != 4 or (chunks and native)):
        return False
    hook = _native_copy_to_uva if native else _packed_copy_to_uva
    if chunks:
        hook = _chunks_to_uva
    if 'copy_to_uva' in vars(pool):
        return getattr(pool.copy_to_uva, '__func__', None) is hook
    if type(target._staged_write_contents) is not list or target._staged_write_contents:
        return False
    if chunks:
        from ._hy4_ids import pack
        mode = os.environ.get("HY4_LINEAR_CHUNKS", "0")
        if mode not in ("0","1"):
            raise ValueError("HY4_LINEAR_CHUNKS must be 0 or 1")
        cls = _LinearChunks if mode == "1" else _IdChunks
        target._staged_write_contents = cls(pack)
        pool._hy4_pack_seen = False
    if native:
        from ._hy4_ids import pack
        pool._hy4_pack_ids = pack
        pool._hy4_pack_seen = False
    pool.copy_to_uva = MethodType(hook, pool)
    return True


def _bind_prefill(context):
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    config = context.vllm_config
    runner = context.worker.model_runner
    p = config.parallel_config
    if (type(runner) is not GPUModelRunner or not config.use_v2_model_runner
            or config.model_config.hf_text_config.model_type != 'hy_v4_flash'
            or not (p.prefill_context_parallel_size == 16
                    or small_producer(config))
            or p.data_parallel_size != 1
            or p.tensor_parallel_size != 1 or not p.enable_expert_parallel):
        return
    if os.environ.get('HCU_HY4_FLASH_P_PACKED_IDS') == 'chunks':
        if not bind_packed_ids(runner, chunks=True):
            raise RuntimeError('incompatible HY4 Flash P typed chunk staging pool')
        if os.getenv("HCU_HY4_FLASH_RPC_ARRAY") == "1":
            from .ipc_scheduler import authorize_arrays
            authorize_arrays(runner)
        init_logger(__name__).info_once('HY4 Flash P typed chunk staging bound')
        return
    if os.environ.get('HCU_HY4_FLASH_P_PACKED_IDS') == 'native':
        if not bind_packed_ids(runner, native=True):
            raise RuntimeError('incompatible HY4 Flash P native int32 staging pool')
        init_logger(__name__).info_once('HY4 Flash P native int32 staging bound')
        return
    active = bind_packed_ids(runner)
    init_logger(__name__).info_once('HY4 Flash P packed token staging enabled=%s', active)


def prepare_prefill(config):
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load, require_post_model_load
    from ...environment import custom_ops_enabled
    from .supernode16 import enabled

    if custom_ops_enabled() and (enabled(config) or small_producer(config)):
        require_post_model_load(config)
        register_post_model_load('hy4-flash-prefill-packed-ids', _bind_prefill)
