# SPDX-License-Identifier: Apache-2.0
"""CPU decode integration with synthetic metadata and a reference row gather."""
import ast
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse import sparse_gather as gather
from vllm_hcu.hisparse.connector_meta import HiSparseConnectorScheduler
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.decode_step import finish_decode_step, prepare_decode_step
from vllm_hcu.hisparse.manager_glue import SlotCapacityError
from vllm_hcu.hisparse.residency import PageState


@pytest.fixture(autouse=True)
def cpu_protocol(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    monkeypatch.delenv('VLLM_HCU_HISPARSE_GATHER', raising=False)
    gather.clear_row_sources()
    yield
    gather.clear_row_sources()


def setup(capacity=2, pages=4, resident=(0,)):
    c = HiSparseCoordinator(block_size=2, resident_capacity=capacity, host_capacity=pages)
    c.register_request('r', pages, resident_pages=resident)
    original = torch.arange(pages * 2 * 5, dtype=torch.uint8).reshape(pages * 2, 5)
    host = original.clone()
    device = torch.zeros((capacity + 1) * 2, 5, dtype=torch.uint8)
    for page in resident:
        slot = c.manager.resident.page_to_slot['r', page]
        device[slot * 2:slot * 2 + 2] = original[page * 2:page * 2 + 2]
    return c, original, host, device


def reference(cache, indices):
    result = torch.zeros((*indices.shape, cache.shape[-1]), dtype=cache.dtype)
    valid = indices >= 0
    result[valid] = cache[indices[valid].long()]
    return result


def assert_rows(step, rid, expected, indices):
    actual = step.compact_caches[rid][step.remapped_topk_indices[rid].long()]
    assert torch.equal(actual.view(torch.uint8), reference(expected, indices).view(torch.uint8))


@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_host_row_fetch_and_remapped_indices_equal_reference(dtype):
    c, original, host, resident = setup()
    logical = original.clone()
    source = gather.install_row_source(logical, torch.tensor([2, 3, 6, 7]))
    indices = torch.tensor([[[3, 0, 3, -1], [1, 2, -9, 0]]], dtype=dtype)
    step = prepare_decode_step(c, {'r': indices}, kv_caches={'r': logical})
    assert_rows(step, 'r', original, indices)
    assert step.unique_rows['r'].tolist() == [0, 1, 2, 3]
    assert step.remapped_topk_indices['r'].dtype == dtype
    assert step.remapped_topk_indices['r'][indices < 0].unique().tolist() == [4]
    assert step.stats['host_rows'] == 2
    assert gather.get_row_source(logical) is source
    finish_decode_step(step, host_cache=host, resident_cache=resident)


def test_pool_slots_supply_bytes_even_when_logical_view_is_zero():
    c, original, host, resident = setup(resident=(2,))
    # Resident page 2 uses block 1, not logical page 2's row range.
    resident[2:4].add_(100)
    original[4:6].add_(100)
    logical = torch.zeros_like(original)
    previous = gather.install_row_source(logical, torch.tensor([4, 5]), zero_gpu=False)
    indices = torch.tensor([[5, 2, 4, -1]])
    step = prepare_decode_step(c, {'r': indices}, kv_caches={'r': logical},
                               host_cache=host, resident_cache=resident)
    assert_rows(step, 'r', original, indices)
    assert step.stats['host_rows'] == 1
    assert gather.get_row_source(logical) is previous  # scoped pool provider restored
    finish_decode_step(step, host_cache=host, resident_cache=resident)
    ready = prepare_decode_step(c, {'r': indices}, kv_caches={'r': logical},
                                host_cache=host, resident_cache=resident)
    assert ready.can_schedule and not c.blocked
    assert ready.stats['host_rows'] == 0
    assert_rows(ready, 'r', original, indices)
    finish_decode_step(ready)


def test_shared_host_slot_mapping_across_requests():
    c = HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=4)
    c.register_request('z', 2, resident_pages=(1,))
    c.register_request('a', 2)
    host = torch.arange(8 * 3, dtype=torch.int32).view(8, 3)
    resident = torch.zeros(6, 3, dtype=torch.int32)
    resident[2:4] = host[2:4]
    logical = {rid: torch.zeros(4, 3, dtype=torch.int32) for rid in ('z', 'a')}
    indices = {'z': torch.tensor([[2]]), 'a': torch.tensor([[0, 1]])}
    step = prepare_decode_step(c, indices, kv_caches=logical, host_cache=host,
                               resident_cache=resident)
    assert_rows(step, 'z', host[:4], indices['z'])
    assert_rows(step, 'a', host[4:], indices['a'])
    assert not c.blocked_pages.get('z') and c.blocked_pages['a'] == (0,)
    finish_decode_step(step, host_cache=host, resident_cache=resident)


def test_written_tail_outside_topk_is_pinned_before_spill_selection():
    c, _, host, resident = setup(resident=(0, 3))
    step = prepare_decode_step(c, {'r': [2]}, written_tail_pages={'r': [3, 3]})
    assert step.pinned_pages == {'r': (3,)}
    assert c.planners['r'].leases.pin_count(3) == 1
    spill, = step.transfers
    assert not spill.restore
    assert c.outstanding_transfers[spill.transfer_id].page == 0
    assert step.blocked and not step.can_schedule
    assert step.metadata.can_schedule is False
    stats = finish_decode_step(step, host_cache=host, resident_cache=resident)
    assert stats['spills'] == 1 and stats['released_pages'] == 1
    assert stats['copied_rows'] == 2
    assert not c.planners['r'].leases.pinned_ids()


def test_finish_releases_tail_then_next_step_spills_written_bytes():
    c, original, host, resident = setup(capacity=1, resident=(3,))
    tail = prepare_decode_step(c, {'r': []}, written_tail_pages={'r': [3]})
    assert tail.can_schedule and tail.pinned_pages == {'r': (3,)}
    assert c.planners['r'].tracker.pages[3].dirty
    assert 3 not in c.request_states['r'].valid_pages
    resident[2:4].add_(70)  # simulated decode writes to its leased resident slot
    blocked = c.plan_step({'r': [0]})
    assert blocked.command is None  # tail lease prevents eviction
    assert c.blocked
    stats = finish_decode_step(tail)
    assert stats['released_pages'] == 1
    assert finish_decode_step(tail) == stats  # no double release
    next_step = prepare_decode_step(c, {'r': [0]})
    assert next_step.transfers and not next_step.transfers[0].restore
    stats = finish_decode_step(next_step, host_cache=host, resident_cache=resident)
    assert stats['spills'] == 1
    assert torch.equal(host[6:8], original[6:8] + 70)
    assert c.planners['r'].tracker.pages[3].state is PageState.HOST


def test_blocked_defers_and_acknowledgements_change_predicate_without_waiting():
    c, _, host, resident = setup(capacity=1, resident=())
    step = prepare_decode_step(c, {'r': [2]})
    assert c.blocked and step.blocked and not step.can_schedule
    assert c.blocked_pages == {'r': (1,)}
    stats = finish_decode_step(step, host_cache=host, resident_cache=resident)
    assert stats['restores'] == 1 and stats['pending_transfers'] == 0
    assert not c.blocked
    assert not step.can_schedule  # finished handles cannot be executed
    retry = prepare_decode_step(c, {'r': [2]})
    assert retry.can_schedule and retry.transfers == []
    finish_decode_step(retry)


def test_host_tail_is_included_in_plan_and_lease_acquired_after_retry():
    c, _, host, resident = setup(capacity=1, resident=())
    step = prepare_decode_step(c, {'r': []}, written_tail_pages={'r': [3]})
    assert step.blocked and not step.pinned_pages
    assert step.transfers[0].host_block_id == 3
    finish_decode_step(step, host_cache=host, resident_cache=resident)
    retry = prepare_decode_step(c, {'r': []}, written_tail_pages={'r': [3]})
    assert retry.can_schedule and retry.pinned_pages == {'r': (3,)}
    finish_decode_step(retry)


def test_capacity_includes_written_tail_and_rejects_before_mutation():
    c, _, _, _ = setup(capacity=1)
    with pytest.raises(SlotCapacityError, match='tails'):
        prepare_decode_step(c, {'r': [2]}, written_tail_pages={'r': [0]})
    assert c.step == 0 and not c.planners['r'].leases.pinned_ids()
    assert not c.outstanding_transfers


@pytest.mark.parametrize('tails', [{'unknown': [0]}, {'r': [999]}, {'r': [-1]}, {'r': [True]}])
def test_invalid_tail_fails_without_leaks(tails):
    c, _, _, _ = setup()
    with pytest.raises(ValueError):
        prepare_decode_step(c, {'r': [0]}, written_tail_pages=tails)
    assert c.step == 0 and not c.planners['r'].leases.pinned_ids()


def test_gather_failure_rolls_back_plan_and_compute_leases(monkeypatch):
    c, original, host, resident = setup()
    logical = original.clone()
    previous = gather.install_row_source(logical, torch.tensor([2, 3]), zero_gpu=False)

    def fail(*args, **kwargs):
        raise RuntimeError('synthetic gather failure')

    monkeypatch.setattr(gather, 'build_compact_cache', fail)
    with pytest.raises(RuntimeError, match='synthetic gather'):
        prepare_decode_step(c, {'r': torch.tensor([0, 2])}, kv_caches={'r': logical},
                            host_cache=host, resident_cache=resident)
    assert not c.outstanding_transfers and not c.planners['r'].pending
    assert c.manager.resident.free_count == 1
    assert not c.planners['r'].leases.pinned_ids()
    assert gather.get_row_source(logical) is previous


def test_finish_failure_releases_compute_and_transfer_pins():
    c, _, host, _ = setup()
    step = prepare_decode_step(c, {'r': [0, 2]})
    with pytest.raises(ValueError, match='together'):
        finish_decode_step(step, host_cache=host)
    assert step.finished and not c.outstanding_transfers
    assert not c.planners['r'].leases.pinned_ids()
    assert c.planners['r'].tracker.pages[1].state is PageState.HOST


def test_cancelled_step_and_request_cleanup():
    c, _, _, _ = setup()
    step = prepare_decode_step(c, {'r': [0, 2]})
    c.free('r')
    assert c.finishing_requests == {'r'}
    finish_decode_step(step, failed=True)
    assert not c.finishing_requests and not c.planners and not c.blocked
    assert c.manager.host.free_count == 4


def test_scheduler_hook_is_planner_only_and_requires_explicit_finish(monkeypatch):
    c, _, _, _ = setup()
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(c)

    def forbidden(*args, **kwargs):
        raise AssertionError('scheduler must not gather or copy tensors')

    monkeypatch.setattr(gather, 'build_compact_cache', forbidden)
    output = SimpleNamespace(hisparse_step_topk_indices={'r': [2]},
                             hisparse_written_tail_pages={'r': [0]})
    meta = scheduler.build_connector_meta(output)
    assert not meta.can_schedule and meta.pinned_pages == {'r': (0,)}
    assert scheduler.decode_step.compact_caches == {}
    with pytest.raises(RuntimeError, match='finish'):
        scheduler.build_connector_meta(output)
    stats = scheduler.finish_decode_step()
    assert stats['released_pages'] == 1 and stats['copied_rows'] == 0
    assert c.outstanding_transfers  # worker stays no-op; no implicit acknowledgement
    next_meta = scheduler.build_connector_meta(output)
    assert next_meta.command is None  # pending command is not duplicated
    scheduler.finish_decode_step(failed=True)


def test_flag_off_preserves_input_identity_and_state(monkeypatch):
    c, original, _, _ = setup()
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    indices, caches = {'r': torch.tensor([0])}, {'r': original}
    step = prepare_decode_step(None, indices, written_tail_pages={'bad': [-100]},
                               kv_caches=caches, num_resident_groups=999)
    assert not step.enabled and step.can_schedule
    assert step.compact_caches is caches and step.remapped_topk_indices is indices
    assert finish_decode_step(step) == {}
    assert c.step == 0 and not c.planners['r'].leases.pinned_ids()


def test_group_count_must_match_coordinator():
    c2 = HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=4,
                             num_resident_groups=2)
    assert c2.num_resident_groups == 2
    c, _, _, _ = setup()
    with pytest.raises(ValueError, match='match'):
        prepare_decode_step(c, {'r': [0]}, num_resident_groups=2)


def fake_ops(monkeypatch):
    ops = ModuleType('vllm_hcu.v1.attention.ops')
    fm = ModuleType('vllm_hcu.v1.attention.ops.flashmla')
    ops.flashmla = fm
    monkeypatch.setitem(sys.modules, ops.__name__, ops)
    monkeypatch.setitem(sys.modules, fm.__name__, fm)
    return fm


def test_gather_installation_on_ops_and_imported_holder_uses_registry(monkeypatch):
    fm = fake_ops(monkeypatch)
    holder = ModuleType('vllm_hcu.v1.attention.backends.mla.flashmla_sparse')
    calls = []

    def inner(q, kv, indices, scale, *args, **kwargs):
        calls.append((q, args, kwargs))
        return kv[indices.long()]

    fm.flash_mla_sparse_fwd = holder.flash_mla_sparse_fwd = inner
    monkeypatch.setitem(sys.modules, holder.__name__, holder)
    original = torch.arange(24, dtype=torch.uint8).view(8, 3)
    logical = original.clone()
    gather.install_row_source(logical, torch.tensor([2, 3, 6, 7]))
    indices = torch.tensor([[7, 0, -1, 2, 7]])
    assert gather.install_from_env()
    assert not gather.install_from_env()
    for fn in (fm.flash_mla_sparse_fwd, holder.flash_mla_sparse_fwd):
        assert torch.equal(fn(None, logical, indices, 1.0, 'extra', foo=3), reference(original, indices))
    assert calls == [(None, ('extra',), {'foo': 3})] * 2


def test_installed_wrapper_becomes_exact_noop_when_flags_off(monkeypatch):
    calls = []

    def inner(*args, **kwargs):
        calls.append((args, kwargs))
        return 'unchanged'

    fn = gather.wrap_sparse_fwd(inner)
    assert gather.wrap_sparse_fwd(fn) is fn
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    kv, indices, marker = object(), object(), object()
    assert fn(None, kv, indices, 0.5, marker, topk_length=marker) == 'unchanged'
    assert calls == [((None, kv, indices, 0.5, marker), {'topk_length': marker})]
    assert not gather.install_from_env()


def test_import_adapter_wraps_each_original_and_uses_host_registry(monkeypatch):
    from vllm_hcu.patch.platform.core_fix import patch_hisparse_sparse_gather as patch
    fm = fake_ops(monkeypatch)
    target = ModuleType(patch.TARGET_MODULE)
    fm.flash_mla_sparse_fwd = lambda q, kv, ix, scale: ('ops', kv[ix.long()])
    target.flash_mla_sparse_fwd = lambda q, kv, ix, scale: ('model', kv[ix.long()])
    original = torch.arange(12).view(4, 3)
    logical = original.clone()
    gather.install_row_source(logical, torch.tensor([2, 3]))
    assert patch.apply_to_module(target)
    assert not patch.apply_to_module(target)
    for holder, label in ((target, 'model'), (fm, 'ops')):
        tag, rows = holder.flash_mla_sparse_fwd(None, logical, torch.tensor([3, 0]), 1.0)
        assert tag == label
        assert torch.equal(rows, original[[3, 0]])


def test_backend_installation_seam_with_fake_ops_and_flag_off(monkeypatch):
    # Execute only the import-safe installation seam; no engine/kernel imports.
    path = Path(__file__).parents[2] / 'vllm_hcu/v1/attention/backends/mla/flashmla_sparse.py'
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == '_install_hisparse_decode_gather')
    namespace = {'os': os}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    fm = fake_ops(monkeypatch)
    inner = lambda *a, **kw: None
    fm.flash_mla_sparse_fwd = inner
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    assert not namespace[fn.name]() and fm.flash_mla_sparse_fwd is inner
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')
    assert namespace[fn.name]() and fm.flash_mla_sparse_fwd is not inner
