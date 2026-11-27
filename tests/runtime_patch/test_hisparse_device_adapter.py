# SPDX-License-Identifier: Apache-2.0
"""Packed layout/mapping checks using CPU storage and placement test doubles."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.device_adapter import DeviceTensorPolicy, HostDeviceRowMap, PackedRowLayout
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.sparse_gather import register_row_source


def paged(dtype=torch.uint8, width=656, stride_rows=3, blocks=3, offset=0):
    itemsize = dtype.itemsize
    raw = torch.arange(offset + blocks * stride_rows * width * itemsize, dtype=torch.int64).to(torch.uint8)
    view = PagedCacheView.bind(raw, dtype=dtype, row_width=width, byte_offset=offset,
                              block_stride=stride_rows * width * itemsize, num_blocks=blocks, block_size=2)
    return raw, view


@pytest.mark.parametrize('dtype,fmt,width', [(torch.uint8, 'fp8_ds_mla', 656),
                                           (torch.int8, 'fp8_ds_mla', 656),
                                           (torch.float16, 'fp16', 8)])
@pytest.mark.parametrize('stride_rows', [2, 3, 4])
def test_layout_derived_from_paged_view_without_copy(dtype, fmt, width, stride_rows):
    raw, view = paged(dtype, width, stride_rows, offset=width * dtype.itemsize * 2)
    layout = PackedRowLayout.from_paged_view(view, fmt)
    assert layout.row_width == width and layout.dtype_itemsize == dtype.itemsize
    assert layout.block_stride_rows == view.attention_block_stride == stride_rows
    assert layout.block_stride_bytes == stride_rows * width * dtype.itemsize
    assert layout.storage_offset_bytes == width * dtype.itemsize * 2
    assert layout.byte_pages.shape == (3, 2, width * dtype.itemsize)
    assert layout.byte_pages.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    for block in range(3):
        for row in range(2):
            physical = block * stride_rows + row
            assert torch.equal(layout.row_cache[physical].view(torch.uint8), view.cache[block, row].view(torch.uint8))
    layout.byte_pages[1, 0, 0] = 201
    assert raw[layout.storage_offset_bytes + layout.block_stride_bytes] == 201


@pytest.mark.parametrize('fmt,dtype', [('fp16', torch.uint8), ('fp8_ds_mla', torch.float16),
                                      ('auto', torch.uint8)])
def test_format_dtype_mismatch_rejected(fmt, dtype):
    _, view = paged(dtype, width=4)
    with pytest.raises(ValueError, match='requires'):
        PackedRowLayout.from_paged_view(view, fmt)


def test_alignment_stride_and_overlap_validation():
    _, view = paged(width=4)
    bad_cache = torch.as_strided(view.cache, view.cache.shape, (13, 4, 1))
    with pytest.raises(ValueError, match='aligned'):
        PackedRowLayout.from_paged_view(replace(view, cache=bad_cache), 'fp8_ds_mla')
    with pytest.raises(ValueError, match='stride'):
        PackedRowLayout.from_paged_view(replace(view, attention_block_stride=99), 'fp8_ds_mla')
    overlap = torch.as_strided(view.cache, view.cache.shape, (4, 4, 1))
    with pytest.raises(ValueError, match='overlapping'):
        PackedRowLayout.from_paged_view(replace(view, cache=overlap, attention_block_stride=1), 'fp8_ds_mla')
    with pytest.raises(ValueError, match='contiguous'):
        PackedRowLayout.from_paged_view(replace(view, cache=view.cache[:, :, ::2]), 'fp8_ds_mla')


class CUDAPlacement:
    device = SimpleNamespace(type='cuda')

    def __getattr__(self, name):
        raise AssertionError('placement must be rejected before tensor operations')


def test_policy_accepts_cpu_and_rejects_cuda_without_device_execution():
    tensor = torch.zeros(1)
    assert DeviceTensorPolicy.require_cpu(tensor) is tensor
    with pytest.raises(NotImplementedError, match='VLLM_HCU_HISPARSE_DEVICE=1'):
        DeviceTensorPolicy.require_cpu(CUDAPlacement())
    with pytest.raises(NotImplementedError, match='CUDA'):
        PackedRowLayout.from_paged_view(SimpleNamespace(cache=CUDAPlacement()), 'fp8_ds_mla')
    with pytest.raises(TypeError):
        DeviceTensorPolicy.require_cpu(object())
    with pytest.raises(NotImplementedError, match='only CPU'):
        DeviceTensorPolicy.require_cpu(torch.empty(1, device='meta'))


def mapping():
    _, view = paged(width=4, blocks=4, stride_rows=3)
    layout = PackedRowLayout.from_paged_view(view, 'fp8_ds_mla')
    hosts, devices = torch.tensor([3, 0]), torch.tensor([1, 3])
    return layout, HostDeviceRowMap(layout, 4, hosts, devices), hosts, devices


def test_mapping_roundtrip_strides_sentinels_and_snapshot():
    layout, row_map, hosts, devices = mapping()
    hosts.fill_(1)
    devices.fill_(2)
    host_rows = torch.tensor([[0, 1, 6, 7, -1]], dtype=torch.int32)
    physical = row_map.host_to_device_rows(host_rows)
    assert physical.tolist() == [[9, 10, 3, 4, -1]]
    assert torch.equal(row_map.device_to_host_rows(physical), host_rows.long())
    assert row_map.host_to_device_rows(torch.tensor([2, 3])).tolist() == [-1, -1]
    assert row_map.device_to_host_rows(torch.tensor([0, 1, 6, 7])).tolist() == [-1] * 4
    assert layout.num_blocks == 4


@pytest.mark.parametrize('method,ids', [('host_to_device_rows', [8]), ('host_to_device_rows', [-2]),
                                       ('device_to_host_rows', [2]), ('device_to_host_rows', [12])])
def test_mapping_rejects_bounds_and_block_padding(method, ids):
    _, row_map, _, _ = mapping()
    with pytest.raises(ValueError):
        getattr(row_map, method)(torch.tensor(ids))


def test_mapping_rejects_bad_dtype_null_and_duplicate_ownership():
    layout, row_map, _, _ = mapping()
    with pytest.raises(ValueError, match='dtype'):
        row_map.host_to_device_rows(torch.tensor([0.0]))
    for hosts, devices in [([0], [0]), ([4], [1]), ([0, 0], [1, 2]), ([0, 1], [1, 1])]:
        with pytest.raises(ValueError):
            HostDeviceRowMap(layout, 4, torch.tensor(hosts), torch.tensor(devices))


@pytest.mark.parametrize('dtype,fmt', [(torch.uint8, 'fp8_ds_mla'), (torch.float16, 'fp16')])
def test_gather_fetches_mapped_host_rows_byte_exact(dtype, fmt):
    _, view = paged(dtype, width=4, blocks=4, stride_rows=3)
    layout = PackedRowLayout.from_paged_view(view, fmt)
    row_map = HostDeviceRowMap(layout, 4, torch.tensor([2, 0]), torch.tensor([1, 3]))
    host = torch.arange(32).view(8, 4).to(dtype)
    source = row_map.host_row_source(host)
    view.cache[1].zero_()
    view.cache[3].zero_()
    register_row_source(layout.row_cache, source)
    try:
        ids = torch.tensor([[10, 3, 4, 9, 3, -1]], dtype=torch.int32)
        scratch, remapped, _ = layout.compact(ids)
        expected = torch.cat((host[[1, 4, 5, 0, 4]], torch.zeros(1, 4, dtype=dtype))).unsqueeze(0)
        assert torch.equal(scratch[remapped].view(torch.uint8), expected.view(torch.uint8))
    finally:
        register_row_source(layout.row_cache, None)


def test_host_source_dtype_and_size_validation():
    _, row_map, _, _ = mapping()
    for bad in [torch.zeros(8, 4), torch.zeros(7, 4, dtype=torch.uint8), torch.zeros(8, 3, dtype=torch.uint8)]:
        with pytest.raises(ValueError, match='host cache'):
            row_map.host_row_source(bad)


def test_empty_map_and_empty_layout():
    raw = torch.empty(0, dtype=torch.uint8)
    view = PagedCacheView.bind(raw, dtype=torch.uint8, row_width=4, byte_offset=0,
                              block_stride=8, num_blocks=0, block_size=2)
    layout = PackedRowLayout.from_paged_view(view, 'fp8_ds_mla')
    empty = torch.empty(0, dtype=torch.int64)
    row_map = HostDeviceRowMap(layout, 0, empty, empty)
    assert row_map.host_to_device_rows(empty).numel() == 0
    assert row_map.device_to_host_rows(torch.tensor([-1])).tolist() == [-1]
    assert layout.compact(torch.tensor([[-1]]))[0].shape == (1, 4)


def test_fp16_storage_pointer_must_be_aligned():
    unaligned = torch.frombuffer(bytearray(37), dtype=torch.float16, count=18, offset=1)
    pages = torch.as_strided(unaligned, (3, 2, 2), (6, 2, 1))
    view = PagedCacheView(pages, pages, block_size=2, attention_block_stride=3)
    with pytest.raises(ValueError, match='dtype-aligned'):
        PackedRowLayout.from_paged_view(view, 'fp16')
