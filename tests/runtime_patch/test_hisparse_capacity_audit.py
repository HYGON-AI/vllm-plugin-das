# SPDX-License-Identifier: Apache-2.0
"""Capacity traces must follow actual free-queue transitions and DMA sizes."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_hcu.hisparse.capacity_audit import SchedulerAudit, WorkerAudit


def test_hisparse_audit_tracks_real_reclaim_and_host_only_pages(tmp_path):
    from test_hisparse_alignment import make_manager
    from vllm.v1.request import RequestStatus
    manager, c = make_manager()
    audit = SchedulerAudit(c, tmp_path)
    req = NS(request_id='audit', num_tokens=16, num_prompt_tokens=16,
             num_computed_tokens=0, num_in_flight_tokens=0,
             status=RequestStatus.WAITING, block_hashes=[])
    assert manager.allocate_slots(req, 16) is not None
    c.advance_scheduled([('audit', 16)])
    transfers = [t.transfer_id for t in c.build_offload_command().page_transfers]
    c.update_spills(dict.fromkeys(transfers, 2), dict.fromkeys(transfers, 2))
    c.hot_managers[0].require_hot('audit')
    c.hot_managers[0].allocate_new_blocks('audit', 0, 0)
    before = manager.block_pool.get_num_free_blocks()
    c.update_residency('audit')
    data = audit.sample(emit=True)
    assert data['gpu_blocks_returned'] == manager.block_pool.get_num_free_blocks() - before > 0
    assert 0 < data['resident_high_water_blocks'] <= data['gpu_blocks_capacity']
    assert data['gpu_blocks_in_use'] <= data['gpu_blocks_high_water'] <= data['gpu_blocks_capacity']
    assert data['host_only_pages'] == 0
    allocated = manager.block_pool.get_new_blocks(manager.block_pool.get_num_free_blocks())
    assert audit.sample()['host_only_pages'] > 0
    manager.block_pool.free_blocks(allocated)
    assert list(tmp_path.glob('scheduler-*.jsonl'))


@pytest.mark.parametrize('keywords', [False, True])
def test_hisparse_audit_counts_submitted_dma_and_gather_deltas(tmp_path, keywords):
    calls, fail = [], [False]
    def submit(descriptors, descriptor_count):
        if fail[0]: raise ValueError('submit failed')
        calls.append(descriptor_count)
        return 'submitted'
    data = [NS(data={'host_to_device_bytes': [32]}), None]
    worker = NS(_submit_dma_descriptors=submit, _restore_pages=lambda transfers: 'restored',
        get_kv_connector_stats=lambda: data.pop(0), host_block_size=2,
        resident_caches=[torch.zeros(4, 2, 4, dtype=torch.float16)], cache_handles=[],
        vllm_config=NS(compilation_config=NS(static_forward_context={}),
                       cache_config=NS(kv_cache_memory_bytes=4294967296)))
    audit = WorkerAudit(worker, tmp_path)
    descriptors = NS(sizes_np=np.array([8, 12, 400]))
    if keywords:
        result = worker._submit_dma_descriptors(descriptors=descriptors, descriptor_count=2)
    else:
        result = worker._submit_dma_descriptors(descriptors, 2)
    assert result == 'submitted' and calls == [2]
    assert worker._restore_pages([object(), object()]) == 'restored'
    worker.get_kv_connector_stats(); worker.get_kv_connector_stats()
    record = audit.sample()
    assert record['GPU_to_CPU_bytes'] == 20
    assert record['CPU_to_GPU_bytes'] == 64  # 32 bytes restore + 32 bytes hot misses.
    fail[0] = True
    with pytest.raises(ValueError, match='submit failed'):
        worker._submit_dma_descriptors(descriptors, 3)
    assert audit.sample()['GPU_to_CPU_bytes'] == 20


def test_hisparse_audit_flushes_pending_gpu_stats_before_shutdown(tmp_path, monkeypatch):
    calls = []
    worker = NS(_submit_dma_descriptors=lambda *args: None, _restore_pages=lambda *args: None,
        get_kv_connector_stats=lambda: None, cache_handles=[], _initialized=True,
        _metrics_pending=True, _release_completed_dma_descriptors=lambda: calls.append('release'),
        leader_runtimes=[NS(index_group=NS(swap_stats_host=torch.tensor([2, 3]),
                                          swap_stats=torch.tensor([0, 5]), stats_row_bytes=4))],
        vllm_config=NS(compilation_config=NS(static_forward_context={}),
                       cache_config=NS(kv_cache_memory_bytes=4294967296)))
    def shutdown():
        calls.append('shutdown'); worker._initialized = False
    worker.shutdown = shutdown
    monkeypatch.setattr(torch.accelerator, 'synchronize', lambda: calls.append('sync'))
    audit = WorkerAudit(worker, tmp_path)
    worker.shutdown(); worker.shutdown()
    assert audit.hot_h2d == 32
    assert calls == ['sync', 'release', 'shutdown', 'shutdown']
    assert audit.sample()['CPU_to_GPU_bytes'] == 32
