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
import mmap
import weakref
import numpy as np
import torch

logger = logging.getLogger(__name__)


def _hip_symbol(library, name):
    try:
        return getattr(library, name)
    except AttributeError:
        raise RuntimeError(f"Missing HIP runtime symbol: {name}") from None


class _HipRuntime:
    def __init__(self):
        library_name = 'amdhip64'
        try:
            path = ctypes.util.find_library(library_name) or f'lib{library_name}.so'
        except OSError as exc:
            message = "Cannot locate the HIP runtime: library search failed"
            if exc.errno is not None:
                raise OSError(exc.errno, message) from None
            raise OSError(message) from None
        try:
            self.lib = ctypes.CDLL(path)
        except OSError as exc:
            detail = str(exc).lower()
            if exc.errno in (1, 13) or "permission denied" in detail:
                reason = "permission denied"
            elif "not found" in detail and (
                "version " in detail or "glibcxx_" in detail or "glibc_" in detail
            ):
                reason = "incompatible runtime version"
            elif "undefined symbol" in detail or "symbol not found" in detail:
                reason = "missing symbol or incompatible runtime version"
            elif exc.errno == 2 or "no such file" in detail or "not found" in detail:
                reason = "runtime or dependency missing from the library path"
            elif "file too short" in detail:
                reason = "truncated binary"
            elif any(
                marker in detail
                for marker in ("wrong elf", "invalid elf", "elf class", "invalid image", "exec format")
            ):
                reason = "incompatible or corrupt binary"
            else:
                reason = "dynamic loader failure"
            message = f"Cannot load the HIP runtime: {reason}"
            # Keep SONAMEs, missing symbols and ABI versions, never complete paths.
            import re

            fields = re.findall(
                r"(?:(?<![\w+.-])([a-z0-9_][\w+.-]*\.so(?:\.[0-9]+)*)"
                r"|(?:undefined symbol|symbol not found)\s*:\s*['\"\x60]?([a-z_$][\w$@.]*)"
                r"|\bversion\s+['\"\x60]([\w.-]+)"
                r"|\bversion\s+([a-z][a-z0-9_]*_[0-9]+(?:\.[0-9]+)*))"
                r"(?=$|[\s,;:'\")\x60])",
                str(exc),
                flags=re.IGNORECASE | re.ASCII,
            )
            # Filter backend labels even when embedded in a name or separated by punctuation.
            private = re.compile(r"a[_.-]?m[_.-]?d|d[_.-]?c[_.-]?u", re.IGNORECASE)
            tokens = [token for row in fields for token in row if token and not private.search(token)]
            if tokens:
                message += " (" + ", ".join(dict.fromkeys(tokens)) + ")"
            if exc.errno is not None:
                raise OSError(exc.errno, message) from None
            raise OSError(message) from None
        self._allocate = _hip_symbol(self.lib, 'hipHostMalloc')
        self._allocate.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        self._allocate.restype = ctypes.c_int
        self._free = _hip_symbol(self.lib, 'hipHostFree')
        self._free.argtypes = (ctypes.c_void_p,)
        self._free.restype = ctypes.c_int
        self._register = _hip_symbol(self.lib, 'hipHostRegister')
        self._register.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
        self._register.restype = ctypes.c_int
        self._unregister = _hip_symbol(self.lib, 'hipHostUnregister')
        self._unregister.argtypes = (ctypes.c_void_p,)
        self._unregister.restype = ctypes.c_int
        self._pointer = _hip_symbol(self.lib, 'hipHostGetDevicePointer')
        self._pointer.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint)
        self._pointer.restype = ctypes.c_int

    def allocate_mapped(self, nbytes):
        pointer = ctypes.c_void_p()
        result = self._allocate(ctypes.byref(pointer), nbytes, 2)  # hipHostMallocMapped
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


def allocate_mapped(nbytes):
    """Allocate exact-size HIP-owned backing for private PCP tables."""
    if not isinstance(nbytes, int) or nbytes <= 0:
        raise ValueError('HCU Engram storage requires a positive byte count')
    hip = runtime()
    pointer = hip.allocate_mapped(nbytes)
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
