# SPDX-License-Identifier: Apache-2.0
"""Regressions for independently reproduced alignment audit defects; CPU only."""
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.hisparse import alignment
from vllm_hcu.hisparse.upstream import interface as api
from vllm_hcu.hisparse.upstream import single_type_kv_cache_manager as managers
from test_hisparse_alignment import planning_case, make_manager


def test_planner_publishes_legacy_group_api_before_any_scheduler_exists(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_ALIGNMENT', '1')
    monkeypatch.delattr(api.KVCacheGroup, 'kv_cache_spec', raising=False)
    monkeypatch.delattr(api.KVCacheGroup, 'is_eagle_group', raising=False)
    module = ModuleType('audit.planner')
    def native(vllm_config, kv_cache_specs, available_memory):
        pytest.fail('native planner used')
    module.get_kv_cache_configs = native
    alignment.install_planning(module)
    config, layers = planning_case()
    configs = module.get_kv_cache_configs(config, [layers], [128 * 1024])
    # This is the wheel EngineCore's actual first consumer, before Scheduler
    # construction (not a test-side install_legacy_group_access call).
    participating = [g.kv_cache_spec.block_size for g in configs[0].kv_cache_groups
                     if g.kv_cache_spec.prefix_cacheable]
    assert participating and all(not g.is_eagle_group for g in configs[0].kv_cache_groups)


def test_mamba_native_builder_receives_manager_checkpoint_and_speculation_policy():
    from vllm.v1.kv_cache_interface import MambaSpec as NativeMamba
    from vllm_hcu.hisparse.upstream.worker_utils import AttentionGroup
    spec = api.MambaSpec(block_size=64, shapes=((4, 4),), dtypes=(torch.float16,))
    layer = managers.MambaManager.layer_config(spec, enable_prefix_caching=True,
        num_speculative_blocks=2, num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16)
    group = api.KVCacheGroup.from_layers({'kda': layer})
    received = []
    class Builder:
        def __init__(self, spec, names, config, device): received.append(spec)
    Builder.__module__ = 'vllm.audit_native'
    backend = NS(get_builder_cls=lambda: Builder)
    config = NS(cache_config=NS(mamba_cache_mode='align'), num_speculative_tokens=5)
    attention = AttentionGroup(backend=backend, layer_names=['kda'], kv_cache_spec=spec, kv_cache_group_id=0)
    attention.create_metadata_builders(config, torch.device('cpu'), kv_cache_group=group)
    actual = received[0]
    assert isinstance(actual, NativeMamba)
    assert actual.num_speculative_blocks == 2
    assert actual.num_prefill_checkpoint_blocks == 1
    assert actual.prefill_checkpoint_alignment == 16


def test_backend_counter_dtype_satisfies_native_resolver_contract(monkeypatch):
    from vllm_hcu.hisparse.upstream.backend import HCUHiSparseBackend
    from vllm_hcu.hisparse.ops import RuntimeCacheOps
    called = []
    def native(stats):
        # Pinned official csrc/hisparse_kernels.cu requires UInt64 counters.
        if stats.dtype != torch.uint64:
            raise ValueError('native resolver requires uint64 stats')
        called.append(stats)
    monkeypatch.setattr(torch.ops._C_cache_ops, 'hisparse_resolve_residency', native, raising=False)
    counters = torch.zeros(2, dtype=HCUHiSparseBackend.stats_dtype)
    RuntimeCacheOps().hisparse_resolve_residency(counters)
    assert called == [counters]


def test_invalid_dma_batch_fails_before_any_submission_or_runtime_load(monkeypatch):
    from vllm_hcu.hisparse.upstream import backend
    calls = []
    monkeypatch.setattr(torch.ops._C_cache_ops, 'swap_blocks_batch', None, raising=False)
    monkeypatch.setattr(backend, '_memcpy_runtime', lambda hip: (None,
        lambda *args: calls.append(args) or 0))
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda: NS(cuda_stream=123))
    with pytest.raises(ValueError, match='descriptor'):
        backend.HCUHiSparseBackend().swap_blocks_batch(torch.tensor([10, 0]),
            torch.tensor([20, 30]), torch.tensor([4, 4]))
    assert calls == []


def test_failed_host_copy_does_not_advertise_completed_destination(monkeypatch):
    from vllm_hcu.hisparse.upstream import conn_worker
    def fail(*args): raise ValueError('injected CPU copy error')
    monkeypatch.setattr(conn_worker, 'copy_kv_cache_blocks_inplace', fail)
    worker = NS(_completed_host_copy_dst_ids=[], is_host_writer=True,
                host_caches=[], host_num_blocks=8, shared_host_region=None)
    with pytest.raises(ValueError, match='injected'):
        conn_worker.HiSparseConnectorWorker._copy_host_blocks(worker,
            [NS(src_block_id=1, dst_block_id=3)], NS(synchronize=lambda: None))
    assert worker._completed_host_copy_dst_ids == []


@pytest.mark.parametrize('raw_context', [None, 'dict', 'list'])
def test_mla_hook_uses_resolved_forward_argument_not_raw_context(monkeypatch, raw_context):
    from vllm import forward_context
    metadata = NS(num_actual_tokens=2)
    raw = ({'layer': metadata} if raw_context == 'dict' else
           [{'layer': metadata}] if raw_context == 'list' else None)
    monkeypatch.setattr(forward_context, 'get_forward_context', lambda: NS(attn_metadata=raw))
    seen = []
    class Layer:
        def __init__(self): pass
        def forward_impl(self, q, attn_metadata): return attn_metadata
    module = ModuleType('audit.mla'); module.MLAAttention = Layer
    alignment.install_mla_layer(module)
    layer = object.__new__(Layer)
    layer.hisparse_cache, layer.layer_name = object(), 'layer'
    layer.impl = NS(record_logical_topk_ready=lambda: None,
                    prepare_for_batch=lambda metadata: seen.append(metadata))
    assert layer.forward_impl(object(), metadata) is metadata
    assert seen == [metadata]


def test_device_gather_rejects_strided_plan_before_kernel_launch(monkeypatch):
    from vllm_hcu.hisparse.triton import kernels, reference
    source = torch.arange(8, dtype=torch.int32).reshape(2, 4)[:, ::2]
    dest = torch.arange(4, dtype=torch.int32).reshape(2, 2)
    host = torch.arange(20).reshape(10, 2)
    hot = torch.full((4, 2, 2), -1)
    mask = torch.ones_like(dest)
    reference.gather_plan(host, hot, source, dest, mask)
    assert torch.equal(hot.view(-1, 2)[:4], host[[0, 2, 4, 6]])
    class NoLaunch:
        def __getitem__(self, grid): pytest.fail('device launch attempted')
    monkeypatch.setattr(kernels, '_gather', NoLaunch(), raising=False)
    with pytest.raises(ValueError, match='contiguous plan'):
        kernels._device_gather(dict(host_cache=host, hot_cache=hot, global_indices=source,
            hot_indices=dest, miss_mask=mask), False)


@pytest.mark.parametrize('resident_size', [2, 4])
def test_preempt_readmit_same_id_keeps_old_transfer_refs_until_ack(resident_size):
    from vllm.v1.request import RequestStatus
    manager, c = make_manager(resident_size=resident_size)
    baseline_gpu = manager.block_pool.get_num_free_blocks()
    baseline_host = c.get_host_block_pool().get_num_free_blocks()
    def request():
        return NS(request_id='reuse', num_tokens=16, num_prompt_tokens=16,
            num_computed_tokens=0, num_in_flight_tokens=0, block_hashes=[],
            status=RequestStatus.WAITING, is_finished=lambda: False)
    old = request()
    assert manager.allocate_slots(old, 16) is not None
    c.advance_scheduled([('reuse', 16)])
    transfers = [t.transfer_id for t in c.build_offload_command().page_transfers]
    c.update_spills(dict.fromkeys(transfers, 2), {})
    manager.free(old)
    assert c.pending_spills
    current = request()
    current.num_tokens = current.num_prompt_tokens = 8
    assert manager.allocate_slots(current, 8) is not None
    current_blocks = manager.get_block_ids('reuse')
    c.advance_scheduled([('reuse', 8)])
    new_transfers = [t.transfer_id for t in c.build_offload_command().page_transfers]
    c.update_spills({}, dict.fromkeys(transfers, 2))
    assert all(t not in c.pending_spills for t in transfers)
    assert manager.get_block_ids('reuse') == current_blocks
    assert not c.request_states['reuse'].valid_pages
    manager.free(current)
    c.update_spills(dict.fromkeys(new_transfers, 2), dict.fromkeys(new_transfers, 2))
    assert not c.pending_spills
    assert manager.block_pool.get_num_free_blocks() == baseline_gpu
    assert c.get_host_block_pool().get_num_free_blocks() == baseline_host
