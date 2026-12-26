# SPDX-License-Identifier: Apache-2.0
"""Synthetic transfer lifetimes, without importing torch or vLLM."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from hcu_vllm_das.models.hy_v4_flash import hisparse_dma as dma

PAGE = 64 * 656


class Worker:
    def __init__(self):
        self._forward_ready_event = object()
        self._draft_layers = ()
        self._draft_mirror_pending = False
        self.is_host_writer = True
        self.cache_handles = [NS(runtime=NS(eager_host_mirror=False, resident_source_index=0))
                              for _ in range(12)]
        self.kernel_block_size = 64
        self._post_forward_transfers = [
            NS(transfer_id=i, after_forward=True, restore=False) for i in range(5)
        ]
        self.calls = []
        self.ids = tuple(range(5))
        self.fail = False
        self.resident_caches = [NS(shape=(5, 64, 656), element_size=lambda: 1,
                                   stride=lambda j: (12 * PAGE, 656, 1)[j],
                                   data_ptr=lambda i=i: i * PAGE) for i in range(12)]
        self.host_caches = [NS(shape=(320, 656), element_size=lambda: 1,
                               data_ptr=lambda i=i: (100 + 5 * i) * PAGE) for i in range(12)]
        self._row_mirrors = range(5)
        self._row_mirror_num_rows = 320
        self._row_mirror_source_starts = np.arange(5)[:, None] * 64
        self._row_mirror_destination_starts = np.arange(5) * 64
        self._row_mirror_counts = np.full(5, 64)
        self.spill = self._acquire_dma_descriptors(60)
        self.spill.src_np[:] = np.arange(60) * PAGE
        self.spill.dst_np[:] = (100 + np.arange(60) % 12 * 5 + np.arange(60) // 12) * PAGE
        self.spill.sizes_np[:] = PAGE

    def _acquire_dma_descriptors(self, n):
        a, b, c = np.zeros((3, n), dtype=np.int64)
        return NS(src_np=a, dst_np=b, sizes_np=c)

    def _init_dma(self):
        pass

    def _enqueue_row_dma(self, layers, ready_event=None):
        raise AssertionError

    def _submit_dma_descriptors(self, descriptors, descriptor_count, transfer_ids=(), ready_event=None):
        if self.fail:
            raise ValueError('submit failure')
        self.calls.append((descriptor_count, transfer_ids, ready_event))

    def _finish_previous_step(self):
        self._post_forward_transfers = []
        self._submit_dma_descriptors(self.spill, 60, transfer_ids=self.ids)


@pytest.mark.parametrize('case', [
    'exact', 'source', 'rebind', 'event', 'destination', 'duplicate', 'partial', 'draft',
    'ids', 'intervening', 'replaced', 'init', 'eager', 'restore', 'failure', 'off',
])
def test_handoff(case):
    w = Worker()
    dma.install_row_dma_batching(w, sealed_pages=case != 'off')
    event = w._forward_ready_event
    if case == 'draft':
        w._draft_layers = (3,)
    if case == 'partial':
        w._row_mirror_counts[2] = 31
    if case == 'event':
        event = object()
    if case == 'restore':
        w._post_forward_transfers[0].restore = True
    if case == 'eager':
        w.cache_handles[0].runtime.eager_host_mirror = True
    if case == 'failure':
        w.fail = True
        with pytest.raises(ValueError, match='submit failure'):
            w._enqueue_row_dma(range(12), event)
        w.fail = False
    else:
        w._enqueue_row_dma(range(12), event)
        assert w.calls == [(60, (), event)]
    if case == 'source':
        w.spill.src_np[25] += PAGE
    if case == 'destination':
        w.spill.dst_np[25] += 1000 * PAGE
    if case == 'duplicate':
        w.spill.dst_np[25] = w.spill.dst_np[13]
    if case == 'replaced':
        w._post_forward_transfers = list(w._post_forward_transfers)
    if case == 'ids':
        w.ids = (9, 8, 7, 6, 5)
    if case == 'intervening':
        w._submit_dma_descriptors(w.spill, 60)
    if case == 'init':
        w._init_dma()
    if case == 'rebind':
        w._draft_mirror_pending = True
    expected = 12 if case in ('exact', 'partial', 'source', 'destination') else 60
    left = 48 if case == 'exact' else 24
    before = w.spill.src_np[left:left + 12].copy()
    w._finish_previous_step()
    assert w.calls[-1] == (expected, w.ids, None)
    if expected == 12:
        assert np.array_equal(w.spill.src_np[:12], before)
    w._finish_previous_step()
    assert w.calls[-1] == (60, w.ids, None)
    dma.check_row_dma_batching(w)



@pytest.mark.parametrize('case', ['last', 'earlier', 'incomplete', 'split', 'partial'])
def test_grouped_layer_event(case):
    w = Worker()
    dma.install_row_dma_batching(w, sealed_pages=True)
    w._layer_ready_events = tuple(object() for _ in range(12))
    w._per_layer_mirrored = set(range(11 if case == 'incomplete' else 12))
    w._submitted_mirror_layers = {1} if case == 'split' else set()
    event = w._layer_ready_events[-2 if case == 'earlier' else -1]
    layers = range(11 if case == 'partial' else 12)
    w._enqueue_row_dma(layers, event)
    assert w.calls == [(5 * len(layers), (), event)]
    w._submitted_mirror_layers.update(layers)
    w._finish_previous_step()
    assert w.calls[-1] == (12 if case == 'last' else 60, w.ids, None)
    w._finish_previous_step()
    assert w.calls[-1] == (60, w.ids, None)
