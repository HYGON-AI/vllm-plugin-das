# SPDX-License-Identifier: Apache-2.0
"""HCU operations for the upstream runtime. UNTESTED ON DEVICE.

No runtime is loaded and no device is queried until an operation is requested.
"""
import ctypes
import ctypes.util
from functools import lru_cache

import torch

from ..triton import cache_ops
from .host_memory import pin_tensor, unpin_tensor


class HCUHiSparseBackend:
    supports_shared_host_pool = False
    stats_dtype = torch.uint64
    pin_tensor = staticmethod(pin_tensor)
    unpin_tensor = staticmethod(unpin_tensor)

    def uses_cuda_residency_shared_memory(self):
        # RuntimeCacheOps picks these providers before the Triton resolver.
        # Only that CUDA implementation has the upstream union hash table
        # and compacted LRU in dynamically allocated shared memory.
        return any(getattr(getattr(torch.ops, namespace), 'hisparse_resolve_residency', None) is not None
                   for namespace in ('_C_cache_ops', 'lightop'))

    def check_available(self):
        from ..triton.kernels import triton
        names = ('resolve_residency', 'invalidate_written_slots', 'gather_plan', 'gather_compact')
        native = all(any(getattr(getattr(torch.ops, namespace), 'hisparse_' + name, None) is not None
                         for namespace in ('_C_cache_ops', 'lightop')) for name in names)
        if triton is None and not native:
            raise RuntimeError('HiSparse requires Triton or native cache operators')

    def create_cache_ops(self, runtime):
        from ..ops import RuntimeCacheOps
        return RuntimeCacheOps()

    def validate_kv_cache_config(self, config):
        if not config.host_group_ids:
            raise ValueError('HiSparse requires an independently sized host group')

    def prepare_kv_cache_views(self, config, caches, context):
        return None

    def create_ipc_event(self):
        return torch.cuda.Event(interprocess=True)

    def export_event(self, event):
        return event.ipc_handle()

    def import_event(self, device, handle):
        return torch.cuda.Event.from_ipc_handle(device, handle)

    def is_current_stream_capturing(self):
        return torch.cuda.is_current_stream_capturing()

    def gather_resident_rows(self, source, destination, row_ids):
        rows = row_ids.long().clamp_min(0)
        payload = source[rows // source.shape[1], rows % source.shape[1]]
        if payload.dtype != destination.dtype:
            payload = payload.contiguous().view(destination.dtype)
        destination.copy_(payload)

    def swap_blocks_batch(self, src, dst, sizes):
        """Enqueue address descriptors on the caller's current DMA stream."""
        op = getattr(torch.ops._C_cache_ops, 'swap_blocks_batch', None)
        if op is not None:
            return op(src, dst, sizes)
        if any(t.device.type != 'cpu' for t in (src, dst, sizes)):
            raise ValueError('DMA descriptors must be CPU tensors')
        if src.numel() != dst.numel() or src.numel() != sizes.numel():
            raise ValueError('DMA descriptor lengths differ')
        descriptors = tuple(zip(src.tolist(), dst.tolist(), sizes.tolist()))
        if any(size < 0 or source <= 0 or target <= 0 for source, target, size in descriptors):
            raise ValueError('invalid DMA descriptor')
        runtime, memcpy = _memcpy_runtime(bool(torch.version.hip))
        stream = torch.cuda.current_stream().cuda_stream
        for source, target, size in descriptors:
            status = memcpy(target, source, size, 4, stream)
            if status:
                raise RuntimeError(f'HiSparse asynchronous DMA failed: status={status}')


@lru_cache(maxsize=2)
def _memcpy_runtime(hip):
    name = ctypes.util.find_library('amdhip64' if hip else 'cudart')
    if name is None:
        raise RuntimeError('HiSparse cannot locate the HIP/CUDA memcpy runtime')
    runtime = ctypes.CDLL(name)
    function = getattr(runtime, 'hipMemcpyAsync' if hip else 'cudaMemcpyAsync')
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                         ctypes.c_int, ctypes.c_void_p]
    function.restype = ctypes.c_int
    return runtime, function


@lru_cache(maxsize=1)
def get_hisparse_backend():
    return HCUHiSparseBackend()
