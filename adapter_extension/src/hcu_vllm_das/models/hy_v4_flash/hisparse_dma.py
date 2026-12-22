# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Owned-worker adaptation of upstream vLLM PR #70259 (b4c1439a).

Only descriptor preparation and redundant full-page copies change. Core owns the descriptor buffers, DMA
submission, ready/completion events and registered tensor lifetimes. Import
does not load Core or Torch. Multiple HCU layer groups keep bounded geometry
entries until Core rebinds the caches through _init_dma.
"""
import os
from types import MethodType
from typing import NamedTuple

import numpy as np


class _Geometry(NamedTuple):
    source_index: np.ndarray
    source_base: np.ndarray
    source_block_stride: np.ndarray
    source_num_blocks: np.ndarray
    row_bytes: np.ndarray
    destination_base: np.ndarray
    destination_num_rows: np.ndarray


def _geometry(worker, layers):
    fields = [[] for _ in range(7)]
    for index in layers:
        source = worker.resident_caches[index]
        destination = worker.host_caches[index]
        row_bytes = source.shape[-1] * source.element_size()
        if (source.stride(1) * source.element_size() != row_bytes
                or destination.shape[1] * destination.element_size() != row_bytes):
            raise RuntimeError('HiSparse row DMA requires contiguous rows.')
        values = (worker.cache_handles[index].runtime.resident_source_index,
                  source.data_ptr(), source.stride(0) * source.element_size(),
                  source.shape[0], row_bytes, destination.data_ptr(), destination.shape[0])
        for field, value in zip(fields, values):
            field.append(value)
    return _Geometry(*(np.asarray(values, dtype=np.int64) for values in fields))


def _fill(descriptors, geometry, source_starts, destination_starts, row_counts, block_size):
    if np.any(geometry.source_index < 0) or np.any(geometry.source_index >= source_starts.shape[1]):
        raise RuntimeError('HiSparse row DMA source index is out of range.')
    blocks, offsets = np.divmod(source_starts[:, geometry.source_index], block_size)
    rows = row_counts[:, None]
    destinations = destination_starts[:, None]
    if (np.any(blocks < 0) or np.any(blocks >= geometry.source_num_blocks)
            or np.any(rows < 0) or np.any(offsets + rows > block_size)):
        raise RuntimeError('HiSparse row DMA source is out of range.')
    if np.any(destinations < 0) or np.any(destinations + rows > geometry.destination_num_rows):
        raise RuntimeError('HiSparse row DMA index is out of range.')
    shape, count = blocks.shape, blocks.size
    # Preserve Core's mirror-major, layer-minor descriptor order.
    descriptors.src_np[:count].reshape(shape)[:] = (
        geometry.source_base + blocks * geometry.source_block_stride + offsets * geometry.row_bytes)
    descriptors.dst_np[:count].reshape(shape)[:] = (
        geometry.destination_base + destinations * geometry.row_bytes)
    descriptors.sizes_np[:count].reshape(shape)[:] = rows * geometry.row_bytes


class _State:
    def __init__(self, worker):
        self.worker, self.pid = worker, os.getpid()
        self.original_init = worker._init_dma
        self.original_enqueue = worker._enqueue_row_dma
        self.init_wrapper = MethodType(_owned_init, worker)
        self.enqueue_wrapper = MethodType(_owned_enqueue, worker)
        self.geometry_builder, self.descriptor_fill = _geometry, _fill
        self.geometry_code, self.fill_code = _geometry.__code__, _fill.__code__
        self.geometries = {}
        self.sealed = None

    def check(self):
        if self.pid != os.getpid():
            raise RuntimeError('HiSparse DMA batching belongs to another process')
        worker = self.worker
        if self.sealed is not None and (
                worker._submit_dma_descriptors != self.sealed.submit_checked
                or worker._finish_previous_step != self.sealed.finish_previous
                or type(worker)._submit_dma_descriptors is not self.sealed.submit.__func__
                or type(worker)._finish_previous_step is not self.sealed.finish.__func__):
            raise RuntimeError('HiSparse sealed-page ownership changed; restart the worker')
        if (worker._hcu_row_dma_state is not self
                or worker._init_dma != self.init_wrapper
                or worker._enqueue_row_dma != self.enqueue_wrapper
                or type(worker)._init_dma is not self.original_init.__func__
                or type(worker)._enqueue_row_dma is not self.original_enqueue.__func__
                or _geometry is not self.geometry_builder or _fill is not self.descriptor_fill
                or _geometry.__code__ is not self.geometry_code or _fill.__code__ is not self.fill_code):
            raise RuntimeError('HiSparse DMA batching ownership changed; restart the worker')


def _owned_init(worker):
    state = worker._hcu_row_dma_state
    state.check()
    state.geometries.clear()
    if state.sealed is not None:
        state.sealed.reset()
    return state.original_init()


def _owned_enqueue(worker, layer_indices, ready_event=None):
    state = worker._hcu_row_dma_state
    state.check()
    if (not layer_indices or not worker._row_mirror_num_rows or not worker.is_host_writer
            or len(layer_indices) < 4 or len(worker._row_mirrors) * len(layer_indices) > 4096):
        return state.original_enqueue(layer_indices, ready_event=ready_event)
    layers = tuple(layer_indices)
    geometry = state.geometries.get(layers)
    if geometry is None:
        geometry = _geometry(worker, layers)
        if len(state.geometries) >= max(1, len(worker.cache_handles)):
            state.geometries.pop(next(iter(state.geometries)))
        state.geometries[layers] = geometry
    count = len(worker._row_mirrors) * len(layers)
    descriptors = worker._acquire_dma_descriptors(count)
    _fill(descriptors, geometry, worker._row_mirror_source_starts,
          worker._row_mirror_destination_starts, worker._row_mirror_counts,
          worker.kernel_block_size)
    if state.sealed is not None:
        return state.sealed.mirror(descriptors, count, layers, ready_event)
    return worker._submit_dma_descriptors(descriptors, count, ready_event=ready_event)


def check_row_dma_batching(worker):
    state = getattr(worker, '_hcu_row_dma_state', None)
    if not isinstance(state, _State):
        # This is an invalid lifecycle state, not an argument type error.
        raise RuntimeError('HiSparse DMA batching is not installed on this worker')  # noqa: TRY004
    state.check()


def install_row_dma_batching(worker, *, sealed_pages=False):
    """Bind only the explicit HCU connector's worker; Core classes stay intact."""
    previous = getattr(worker, '_hcu_row_dma_state', None)
    if previous is not None:
        check_row_dma_batching(worker)
        return
    state = _State(worker)
    if sealed_pages:
        from .hisparse_sealed import SealedPages

        state.sealed = SealedPages(worker)
        worker._submit_dma_descriptors = state.sealed.submit_checked
        worker._finish_previous_step = state.sealed.finish_previous
    worker._hcu_row_dma_state = state
    worker._init_dma, worker._enqueue_row_dma = state.init_wrapper, state.enqueue_wrapper
