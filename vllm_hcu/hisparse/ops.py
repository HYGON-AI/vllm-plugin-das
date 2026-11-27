# SPDX-License-Identifier: Apache-2.0
"""Plugin operator registration and native-first upstream cache ABI.

Triton implementations are UNTESTED ON DEVICE. Importing registers schemas
only; no stream, event, device tensor or device probe is created.
"""
import inspect
import ctypes
import ctypes.util
from functools import lru_cache

import torch

from .triton import get_impl
from .triton import reference

_LIBRARIES = []
_NAMES = ('resolve_residency', 'invalidate_written_slots', 'gather_plan', 'gather_compact')


def register_ops():
    if _LIBRARIES:
        return False
    library = torch.library.Library('hcu_hisparse', 'FRAGMENT')
    for name in _NAMES:
        signature = inspect.signature(getattr(reference, name))
        parameters = []
        integers = {'num_state_rows', 'region_stride', 'max_union_rows',
                    'attention_block_stride', 'source_block_size', 'resident_block_size'}
        optional = {'stats', 'attention_indices', 'request_ids', 'source_block_table',
                    'request_state_indices', 'valid_counts', 'swap_host_physical_rows',
                    'swap_device_physical_rows', 'swap_counts', 'resident_block_table', 'num_valid_rows'}
        outputs = {'hot_cache', 'hot_indices', 'device_global_indices', 'lru_slots',
                   'stats', 'attention_indices', 'valid_counts', 'swap_host_physical_rows',
                   'swap_device_physical_rows', 'swap_counts'}
        alias = iter('abcdefghijklmnopqrstuvwxyz')
        for parameter in signature.parameters:
            if parameter in integers:
                kind = 'int'
            else:
                kind = 'Tensor'
                if parameter in outputs:
                    kind += '(' + next(alias) + '!)'
                if parameter in optional:
                    kind += '?'
            parameters.append(f'{kind} {parameter}')
        library.define(f'{name}({", ".join(parameters)}) -> ()')
        library.impl(name, get_impl(name), 'CompositeExplicitAutograd')
    _LIBRARIES.append(library)
    return True


class RuntimeCacheOps:
    """Own pointer-table tensors needed by upstream's invalidator ABI."""
    def __init__(self):
        register_ops()
        self.tables = {}

    def register_index_tables(self, pointer_table, tables):
        self.tables[pointer_table.data_ptr()] = tuple(tables)

    def __getattr__(self, name):
        short = name.removeprefix('hisparse_')
        if short not in _NAMES:
            raise AttributeError(name)
        for namespace in ('_C_cache_ops', 'lightop'):
            native = getattr(getattr(torch.ops, namespace), name, None)
            if native is not None:
                return native
        if short == 'invalidate_written_slots':
            return self.invalidate
        if short.startswith('gather'):
            def gather(host, hot, *args):
                if host.device.type == 'cpu' and hot.device.type != 'cpu':
                    host = MappedHostTensor(host, hot.device)
                return get_impl(short)(host, hot, *args)
            return gather
        return getattr(torch.ops.hcu_hisparse, short)

    def invalidate(self, pointer_table, indices, requests, slots, states, stride):
        tables = self.tables.get(pointer_table.data_ptr())
        if tables is None:
            if pointer_table.ndim == 3:
                return get_impl('invalidate_written_slots')(pointer_table, indices, requests, slots, states, stride)
            raise ValueError('unowned HiSparse pointer table')
        # Never dereference arbitrary host pointers. Every tensor remains owned
        # by its index group and its stream orders these copies with the resolver.
        stacked = torch.stack(tables)
        get_impl('invalidate_written_slots')(stacked, indices, requests, slots, states, stride)
        for target, updated in zip(tables, stacked.unbind()):
            target.copy_(updated)


@lru_cache(maxsize=2)
def _host_pointer_function(hip):
    name = ctypes.util.find_library('amdhip64' if hip else 'cudart')
    if name is None:
        raise RuntimeError('HiSparse cannot locate the mapped-host runtime')
    runtime = ctypes.CDLL(name)
    function = getattr(runtime, 'hipHostGetDevicePointer' if hip else 'cudaHostGetDevicePointer')
    function.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    return runtime, function


class MappedHostTensor:
    """Triton pointer protocol over an owned, registered host allocation.

    UNTESTED ON DEVICE. Mapping failure is fatal; never gather from arbitrary
    CPU addresses or synchronize device indices to Python during graph replay.
    """
    def __init__(self, tensor, device, *, pointer=None):
        self.tensor, self.device = tensor, device
        if pointer is None:
            _, function = _host_pointer_function(bool(torch.version.hip))
            address = ctypes.c_void_p()
            status = function(ctypes.byref(address), tensor.data_ptr(), 0)
            if status or address.value is None:
                raise RuntimeError(f'HiSparse host allocation is not device mapped: status={status}')
            pointer = address.value
        self.pointer = pointer

    def data_ptr(self): return self.pointer
    @property
    def dtype(self): return self.tensor.dtype
    @property
    def shape(self): return self.tensor.shape
    def stride(self, *args): return self.tensor.stride(*args)
    def view(self, dtype):
        view = self.tensor.view(dtype)
        return MappedHostTensor(view, self.device,
            pointer=self.pointer + view.data_ptr() - self.tensor.data_ptr())
