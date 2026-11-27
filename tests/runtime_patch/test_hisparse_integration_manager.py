"""Host ownership uses allocator block identities and obeys logical leases."""
import ast
from pathlib import Path

import pytest

from _hisparse_integration_fakes import BlockPool, KVCacheBlocks, KVCacheBlock
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.integration.manager_patch import HostBlockPool
from vllm_hcu.hisparse.lease import LeaseError
from vllm_hcu.hisparse.manager_glue import SlotCapacityError


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


def binding(ids=(7, 3, 9), groups=1):
    c = HiSparseCoordinator(block_size=2, resident_capacity=2, host_capacity=8,
                            num_resident_groups=groups)
    c.register_request('a', 4, resident_pages=(0,))
    c.register_request('b', 4)
    allocator = BlockPool(ids)
    return c, allocator, HostBlockPool(allocator, {r: p.leases for r, p in c.planners.items()})


def test_allocated_block_ids_are_not_page_or_slot_offsets():
    c, pool, h = binding()
    assert h.allocate([('a', 2), ('b', 0)]) == {('a', 2): 7, ('b', 0): 3}
    assert h.block_table(['b', 'a'], 4).tolist() == [[3, -1, -1, -1], [-1, -1, 7, -1]]
    h.free_request('a')
    assert pool.get_num_free_blocks() == 2
    h.free_request('a')
    assert h.allocate([('a', 1)]) == {('a', 1): 9}  # wheel pool is FIFO


def test_host_block_zero_is_usable_and_absent_is_negative():
    _, _, h = binding((0,))
    h.allocate([('a', 0)])
    assert h.block_table(['a'], 2).tolist() == [[0, -1]]


def test_capacity_failure_leaves_existing_ownership_intact():
    _, pool, h = binding((7,))
    h.allocate([('a', 1)])
    with pytest.raises(SlotCapacityError):
        h.allocate([('a', 1), ('b', 0)])
    assert h.block_table(['a', 'b'], 2).tolist() == [[-1, 7], [-1, -1]]
    assert pool.get_num_free_blocks() == 0


@pytest.mark.parametrize('groups', [1, 2, 3])
@pytest.mark.parametrize('page', [0, 1])
def test_lease_refuses_eviction_for_resident_and_host_pages(groups, page):
    c, pool, h = binding(groups=groups)
    h.allocate([('a', 0), ('a', 1)])
    with h.lease([('a', page)]):
        with pytest.raises(LeaseError):
            h.evict([('a', 0), ('a', 1)])
        assert pool.get_num_free_blocks() == 1
        assert c.planners['a'].leases.is_pinned(page)
    h.free_request('a')
    assert pool.get_num_free_blocks() == 3
    assert not c.planners['a'].leases.pinned_ids()


def test_exception_in_lease_scope_releases_every_acquired_page():
    c, _, h = binding()
    h.allocate([('a', 0), ('a', 1)])
    with pytest.raises(ValueError):
        with h.lease([('a', 0), ('a', 1), ('b', 0)]):
            pytest.fail('unowned block was leased')
    assert not c.planners['a'].leases.pinned_ids()


@pytest.mark.parametrize('pages', [[('missing', 0)], [('a', 99)], [('a', 0), ('a', 0)]])
def test_invalid_pages_do_not_allocate(pages):
    _, pool, h = binding()
    with pytest.raises(ValueError):
        h.allocate(pages)
    assert pool.get_num_free_blocks() == 3


def test_flag_off_does_not_call_allocator_or_lease_owner(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    h = HostBlockPool(object(), object())
    assert h.allocate(object()) == {}
    h.free(object()); h.free_request(object())
    with h.lease(object()):
        pass
    assert h.block_table(object(), object()) is None


def test_fake_block_api_matches_wheel_source_signatures():
    import inspect
    root = Path('/usr/local/lib/python3.10/dist-packages/vllm/v1/core')
    for filename, cls, fake, names in [
        ('block_pool.py', 'BlockPool', BlockPool, ['get_new_blocks', 'free_blocks', 'get_num_free_blocks']),
        ('kv_cache_manager.py', 'KVCacheBlocks', KVCacheBlocks, ['get_block_ids'])]:
        node = next(n for n in ast.parse((root/filename).read_text()).body if isinstance(n, ast.ClassDef) and n.name == cls)
        for name in names:
            method = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == name][-1]
            assert [a.arg for a in method.args.args] == list(inspect.signature(getattr(fake, name)).parameters)
    assert KVCacheBlocks(([KVCacheBlock(7)], [])).get_block_ids() == ([7], [])
    assert KVCacheBlocks(([],)).get_block_ids(allow_none=True) is None
