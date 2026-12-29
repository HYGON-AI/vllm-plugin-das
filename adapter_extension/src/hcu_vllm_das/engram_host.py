# SPDX-License-Identifier: Apache-2.0
"""Private mapped HCU host storage for source-owned Engram tables.

Registration lifetime follows numpy-backed Torch storage (including Parameters
and native UVA views). Never substitute a pageable host address on failure.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache
import logging
import math
import mmap
import weakref
import numpy as np
import torch

logger = logging.getLogger(__name__)


class _MappedAllocationOOM(RuntimeError):
    """HIP could not allocate a mapped region. Registration can still work."""


class _HipRuntime:
    def __init__(self):
        path = ctypes.util.find_library('amdhip64') or 'libamdhip64.so'
        self.lib = ctypes.CDLL(path)
        self._allocate = self.lib.hipHostMalloc
        self._allocate.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        self._allocate.restype = ctypes.c_int
        self._free = self.lib.hipHostFree
        self._free.argtypes = (ctypes.c_void_p,)
        self._free.restype = ctypes.c_int
        self._register = self.lib.hipHostRegister
        self._register.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
        self._register.restype = ctypes.c_int
        self._unregister = self.lib.hipHostUnregister
        self._unregister.argtypes = (ctypes.c_void_p,)
        self._unregister.restype = ctypes.c_int
        self._pointer = self.lib.hipHostGetDevicePointer
        self._pointer.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
        self._pointer.restype = ctypes.c_int

    def allocate_mapped(self, nbytes):
        pointer = ctypes.c_void_p()
        result = self._allocate(ctypes.byref(pointer), nbytes, 2)  # hipHostMallocMapped
        if result == 2 and not pointer.value:  # hipErrorOutOfMemory
            raise _MappedAllocationOOM(f'Engram hipHostMalloc failed: code=2, bytes={nbytes}')
        if result or not pointer.value:
            raise RuntimeError(f'Engram hipHostMalloc failed: code={result}, bytes={nbytes}')
        return pointer.value

    def free(self, pointer):
        result = self._free(pointer)
        if result:
            raise RuntimeError(f'Engram hipHostFree failed: code={result}')

    def register(self, pointer, nbytes):
        # hipHostRegisterMapped exposes the mapping through the native UVA op.
        result = self._register(pointer, nbytes, 2)
        if result:
            raise RuntimeError(f'Engram hipHostRegister failed: code={result}, bytes={nbytes}')

    def unregister(self, pointer):
        result = self._unregister(pointer)
        if result:
            raise RuntimeError(f'Engram hipHostUnregister failed: code={result}')

    def device_pointer(self, pointer):
        device = ctypes.c_void_p()
        result = self._pointer(ctypes.byref(device), pointer, 0)
        if result or not device.value:
            raise RuntimeError(f'Engram hipHostGetDevicePointer failed: code={result}')
        return device.value


@lru_cache(maxsize=1)
def runtime():
    """Load HIP only when allocating a non-meta production table."""
    return _HipRuntime()


def _release(mapping, pointer, hip):
    # Mapping is deliberately captured: unregister before its last reference is
    # released. numpy itself may be finalizing, so do not force mmap.close().
    try:
        hip.unregister(pointer)
    except Exception:
        logger.exception('HCU Engram host unregister failed')


def _rollback_host_allocation(release, pointer, error):
    try:
        release(pointer)
    except Exception as cleanup_error:
        error.add_note(f'HCU Engram allocation cleanup failed: {cleanup_error}')


def allocate_registered(nbytes):
    if not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError('HCU Engram storage requires a positive byte count')
    hip = runtime()
    mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    owner = np.frombuffer(mapping, dtype=np.uint8)
    tensor = torch.from_numpy(owner)
    pointer = tensor.data_ptr()
    if pointer % mmap.PAGESIZE:
        raise RuntimeError('HCU Engram host mapping is not page aligned')
    hip.register(pointer, nbytes)
    try:
        if not tensor.is_pinned():
            raise RuntimeError('HCU did not recognize registered Engram memory as pinned')
        if not hip.device_pointer(pointer):
            raise RuntimeError('HCU Engram host memory has no device pointer')
    except BaseException as error:
        _rollback_host_allocation(hip.unregister, pointer, error)
        raise
    finalizer = weakref.finalize(owner, _release, mapping, pointer, hip)
    finalizer.atexit = False
    return tensor


class PinnedTableTorch:
    """Keep Core's table allocation first, with a registered UVA fallback."""

    def __init__(self, native):
        self._native = native

    def __getattr__(self, name):
        return getattr(self._native, name)

    def empty(self, *args, **kwargs):
        from hcu_adapter.infra import hcu_env

        try:
            return self._native.empty(*args, **kwargs)
        except getattr(self._native, "AcceleratorError", ()) as error:
            # The DTK pinned allocator reports hipErrorOutOfMemory as code 2.
            # Do not reinterpret copy errors, device OOM or new Core layouts.
            if (getattr(error, "error_code", None) != 2
                    or len(args) != 1 or set(kwargs) != {"device", "dtype", "pin_memory"}
                    or kwargs["pin_memory"] is not True
                    or getattr(kwargs["device"], "type", kwargs["device"]) != "cpu"
                    or kwargs["dtype"] not in (torch.bfloat16, torch.float8_e4m3fn)
                    or not hcu_env.vllm_custom_ops_allowed()):
                raise
            shape = (args[0],) if isinstance(args[0], int) else args[0]
            if not isinstance(shape, tuple) or len(shape) not in (1, 2) or min(shape) <= 0:
                raise
            dtype = kwargs["dtype"]
            nbytes = math.prod(shape) * dtype.itemsize
            storage = allocate_registered(nbytes)
            logger.info("Engram registered %d pinned CPU bytes after allocation OOM", nbytes)
            return storage.view(dtype).view(shape)


def allocate_mapped(nbytes):
    """Allocate exact-size HIP-owned backing for private PCP tables."""
    if not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError('HCU Engram storage requires a positive byte count')
    hip = runtime()
    try:
        pointer = hip.allocate_mapped(nbytes)
    except _MappedAllocationOOM:
        # The kernel-side allocator can reject a large NUMA-local allocation
        # even with reclaimable page cache. Still require pinned UVA storage.
        logger.warning("Engram hipHostMalloc exhausted, registering %d host bytes", nbytes)
        return allocate_registered(nbytes)
    try:
        buffer = (ctypes.c_uint8 * nbytes).from_address(pointer)
        owner = np.ctypeslib.as_array(buffer)
        tensor = torch.from_numpy(owner)
        if not tensor.is_pinned() or not hip.device_pointer(pointer):
            raise RuntimeError('HCU Engram mapped allocation is not GPU-accessible')
        # Tensor views and Parameters retain the ndarray that owns this finalizer.
        finalizer = weakref.finalize(owner, hip.free, pointer)
    except BaseException as error:
        _rollback_host_allocation(hip.free, pointer, error)
        raise
    finalizer.atexit = False
    return tensor


def allocate_table(table, allocator=allocate_registered):
    """Return weight and scale views of one mapped private allocation."""
    scale_dim = table.dim // table.block_size
    if getattr(table, "_hcu_int4", False):
        width, data_type, scale_type = table.dim // 8, torch.int32, torch.bfloat16
    else:
        width, data_type, scale_type = table.dim, torch.float8_e4m3fn, torch.uint8
    weight_bytes = table.part_num_embeddings * width * data_type.itemsize
    scale_bytes = table.part_num_embeddings * scale_dim * scale_type.itemsize
    table._packed = allocator(weight_bytes + scale_bytes)
    weight = table._packed[:weight_bytes].view(data_type).view(-1, width)
    scales = table._packed[weight_bytes:].view(scale_type).view(-1, scale_dim)
    table._hcu_storage = (weight.data_ptr(), scales.data_ptr(), tuple(weight.shape), tuple(scales.shape))
    return weight, scales


def check_table_storage(table):
    if table.weight.is_meta:
        raise RuntimeError('HCU Engram cannot look up meta storage')
    actual = (table.weight.data_ptr(), table.weight_scale_inv.data_ptr(),
              tuple(table.weight.shape), tuple(table.weight_scale_inv.shape))
    if actual != table._hcu_storage:
        raise RuntimeError('HCU Engram registered weight/scale storage was replaced')
