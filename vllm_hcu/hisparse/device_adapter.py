# SPDX-License-Identifier: Apache-2.0
"""Packed-row contracts with an explicit opt-in synchronous torch device path."""
from __future__ import annotations

import os

from dataclasses import dataclass
from numbers import Integral

import torch

from .runtime import PagedCacheView
from .sparse_gather import HostRowSource, build_compact_cache, get_row_source


class DeviceTensorPolicy:
    """Inspect placement before any tensor operation, including for test doubles."""

    @staticmethod
    def require_cpu(tensor, name='tensor') -> torch.Tensor:
        device = getattr(tensor, 'device', None)
        if getattr(device, 'type', None) == 'cuda':
            if isinstance(tensor, torch.Tensor) and os.environ.get('VLLM_HCU_HISPARSE_DEVICE') == '1':
                return tensor
            raise NotImplementedError(f'{name}: CUDA paging requires VLLM_HCU_HISPARSE_DEVICE=1 and a real tensor')
        if getattr(device, 'type', None) not in (None, 'cpu'):
            raise NotImplementedError(f'{name}: only CPU tensor adapters are implemented')
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a tensor')
        return tensor


def integer_tensor(tensor, name='indices'):
    DeviceTensorPolicy.require_cpu(tensor, name)
    if tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError(f'{name} must have int32 or int64 dtype')
    return tensor


def _positive(value, name, *, zero=False):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < (0 if zero else 1):
        raise ValueError(f'{name} must be a {"non-negative" if zero else "positive"} integer')
    return int(value)


@dataclass(frozen=True)
class PackedRowLayout:
    pages: torch.Tensor
    row_cache: torch.Tensor
    byte_pages: torch.Tensor
    kv_cache_dtype: str
    num_blocks: int
    block_size: int
    row_width: int
    dtype_itemsize: int
    row_bytes: int
    block_stride_rows: int
    block_stride_bytes: int
    storage_offset_bytes: int

    @classmethod
    def from_paged_view(cls, view: PagedCacheView, kv_cache_dtype: str):
        cache = DeviceTensorPolicy.require_cpu(view.cache, 'paged cache')
        attention = DeviceTensorPolicy.require_cpu(view.attention_cache, 'attention cache')
        expected = {'fp8_ds_mla': (torch.uint8, torch.int8), 'fp16': (torch.float16,)}
        if kv_cache_dtype not in expected or cache.dtype not in expected[kv_cache_dtype]:
            raise ValueError('fp8_ds_mla requires packed byte storage; fp16 requires float16 storage')
        if cache.ndim != 3 or cache.shape[2] <= 0:
            raise ValueError('paged cache must have shape [blocks, block_size, row_width]')
        block_size = _positive(view.block_size, 'block_size')
        width = cache.shape[2]
        if (cache.shape[1] != block_size or cache.stride(2) != 1 or cache.stride(1) != width):
            raise ValueError('rows must be contiguous and match the declared block size')
        if cache.stride(0) % width:
            raise ValueError('block stride must be aligned to whole rows')
        stride_rows = cache.stride(0) // width
        if stride_rows < block_size or view.attention_block_stride != stride_rows:
            raise ValueError('overlapping blocks or inconsistent attention block stride')
        if attention.dtype != cache.dtype or attention.data_ptr() != cache.data_ptr():
            raise ValueError('attention and paged views must start at the same typed storage')
        itemsize = cache.element_size()
        if cache.data_ptr() % itemsize:
            raise ValueError('cache storage pointer must be dtype-aligned')
        rows = (cache.shape[0] - 1) * stride_rows + block_size if cache.shape[0] else 0
        # Include inter-block padding in the address space, without flattening a
        # strided tensor into an accidental copy. validate_rows excludes padding.
        row_cache = torch.as_strided(cache, (rows, width), (width, 1), cache.storage_offset())
        return cls(cache, row_cache, cache.view(torch.uint8), kv_cache_dtype, cache.shape[0],
                   block_size, width, itemsize, width * itemsize, stride_rows,
                   cache.stride(0) * itemsize, cache.storage_offset() * itemsize)

    def validate_rows(self, row_ids):
        integer_tensor(row_ids, 'device row IDs')
        if bool((row_ids < -1).any()):
            raise ValueError('only -1 is a valid missing row sentinel')
        valid = row_ids >= 0
        if bool(((row_ids[valid] // self.block_stride_rows >= self.num_blocks)
                 | (row_ids[valid] % self.block_stride_rows >= self.block_size)).any()):
            raise ValueError('device row ID is out of bounds or addresses block padding')

    def compact(self, indices, host_source=None):
        """Use the existing sparse gather with physical strides and registered host rows."""
        self.validate_rows(indices)
        source = get_row_source(self.row_cache) if host_source is None else host_source
        if source is not None:
            self.validate_rows(source.row_ids)
            if (bool((source.row_ids < 0).any())
                    or bool((source.row_ids[1:] <= source.row_ids[:-1]).any())):
                raise ValueError('host source row IDs must be sorted, unique and non-negative')
            DeviceTensorPolicy.require_cpu(source.host_rows, 'host rows')
            if (source.host_rows.ndim != 2 or source.host_rows.shape[1] != self.row_width
                    or source.host_rows.dtype != self.pages.dtype):
                raise ValueError('host rows must match the packed cache dtype and row width')
        result = build_compact_cache(self.row_cache, indices, source)
        synchronize_tensors(self.pages)
        return result


class HostDeviceRowMap:
    """One-to-one owned host slots / resident blocks for one request and group.

    Host block zero is usable, device block zero is null. In-range unowned rows
    map to -1, as do -1 sentinels. Padding/out-of-range rows are errors. Inputs
    are snapshotted so caller mutation cannot change inverse mapping semantics.
    """

    def __init__(self, layout: PackedRowLayout, host_capacity: int,
                 host_block_ids: torch.Tensor, device_block_ids: torch.Tensor):
        self.layout = layout
        self.host_capacity = _positive(host_capacity, 'host_capacity', zero=True)
        integer_tensor(host_block_ids, 'host block IDs')
        integer_tensor(device_block_ids, 'device block IDs')
        if host_block_ids.ndim != 1 or device_block_ids.shape != host_block_ids.shape:
            raise ValueError('host/device block IDs must be matching vectors')
        if (bool(((host_block_ids < 0) | (host_block_ids >= host_capacity)).any())
                or bool(((device_block_ids <= 0) | (device_block_ids >= layout.num_blocks)).any())):
            raise ValueError('host/device block ID is out of bounds or null')
        if (host_block_ids.unique().numel() != host_block_ids.numel()
                or device_block_ids.unique().numel() != device_block_ids.numel()):
            raise ValueError('host/device block mappings must be one-to-one')
        hosts, devices = host_block_ids.to('cpu', dtype=torch.int64).clone(), device_block_ids.to('cpu', dtype=torch.int64).clone()
        self._hosts, order = hosts.sort()
        self._devices_by_host = devices[order]
        self._devices, order = devices.sort()
        self._hosts_by_device = hosts[order]

    @staticmethod
    def _lookup(rows, stride, out_stride, keys, values):
        result = torch.full_like(rows, -1, dtype=torch.int64)
        if not keys.numel():
            return result
        keys, values = keys.to(rows.device), values.to(rows.device)
        pages = rows.clamp(min=0).long() // stride
        pos = torch.searchsorted(keys, pages)
        safe = pos.clamp(max=keys.numel() - 1)
        hit = (rows >= 0) & (pos < keys.numel()) & (keys[safe] == pages)
        result[hit] = values[safe[hit]] * out_stride + rows[hit].long() % stride
        return result

    def host_to_device_rows(self, host_rows):
        integer_tensor(host_rows, 'host row IDs')
        if bool(((host_rows < -1) | (host_rows >= self.host_capacity * self.layout.block_size)).any()):
            raise ValueError('host row ID is out of bounds')
        return self._lookup(host_rows, self.layout.block_size, self.layout.block_stride_rows,
                            self._hosts, self._devices_by_host)

    def device_to_host_rows(self, device_rows):
        self.layout.validate_rows(device_rows)
        return self._lookup(device_rows, self.layout.block_stride_rows, self.layout.block_size,
                            self._devices, self._hosts_by_device)

    def host_row_source(self, host_cache):
        """Create the physical-row provider consumed by PackedRowLayout.compact."""
        DeviceTensorPolicy.require_cpu(host_cache, 'host cache')
        if (host_cache.ndim != 2 or host_cache.shape[1] != self.layout.row_width
                or host_cache.dtype != self.layout.pages.dtype or not host_cache.is_contiguous()
                or host_cache.shape[0] < self.host_capacity * self.layout.block_size):
            raise ValueError('host cache shape, bounds or dtype does not match the row layout')
        offsets = torch.arange(self.layout.block_size)
        device_rows = (self._devices[:, None] * self.layout.block_stride_rows + offsets).flatten()
        host_rows = (self._hosts_by_device[:, None] * self.layout.block_size + offsets).flatten()
        return HostRowSource(device_rows, host_cache[host_rows])


def synchronize_tensors(*tensors):
    """Finish current-device work before publishing bytes or completion counts."""
    devices = {t.device for t in tensors if isinstance(t, torch.Tensor) and t.device.type == 'cuda'}
    for device in devices:
        torch.cuda.synchronize(device)
