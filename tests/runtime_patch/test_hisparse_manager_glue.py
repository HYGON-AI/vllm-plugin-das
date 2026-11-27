# SPDX-License-Identifier: Apache-2.0
"""CPU tests for slot ownership and transfer leases."""
import pytest

from vllm_hcu.hisparse.lease import LeaseError, LeaseManager
from vllm_hcu.hisparse.manager_glue import (
    HiSparseManagerGlue, HostPageSlotPool, ResidentSlotPool, SlotCapacityError,
)


@pytest.mark.parametrize('pool_cls,start', [(ResidentSlotPool, 1), (HostPageSlotPool, 0)])
def test_bounded_lowest_slot_reuse(pool_cls, start):
    pool = pool_cls(2)
    assert pool.allocate(('a', 0)) == start
    assert pool.allocate(('b', 0)) == start + 1
    assert pool.allocate(('a', 0)) == start
    with pytest.raises(SlotCapacityError):
        pool.allocate(('a', 1))
    pool.free(('a', 0))
    pool.free(('a', 0))
    assert pool.allocate(('c', 0)) == start
    assert pool.free_count == 0


@pytest.mark.parametrize('capacity', [-1, -5])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        ResidentSlotPool(capacity)


def test_empty_pool():
    pool = ResidentSlotPool(0)
    with pytest.raises(SlotCapacityError):
        pool.allocate(('r', 0))


def test_slot_pin_counts_and_errors():
    pool = HostPageSlotPool(1)
    page = ('r', 0)
    with pytest.raises(KeyError):
        pool.pin(page)
    pool.allocate(page)
    pool.pin(page)
    pool.pin(page)
    pool.unpin(page)
    with pytest.raises(LeaseError):
        pool.free(page)
    pool.unpin(page)
    with pytest.raises(LeaseError):
        pool.unpin(page)
    pool.free(page)
    assert pool.free_count == 1


def test_transfer_pins_both_tiers_and_lease():
    glue = HiSparseManagerGlue(1, 1)
    leases = LeaseManager(1, active_tail_pages=0)
    leases.register(0)
    page = ('r', 0)
    glue.host.allocate(page)
    glue.resident.allocate(page)
    glue.pin_transfer(page, leases, 1)
    assert leases.is_pinned(0)
    assert glue.host.is_pinned(page) and glue.resident.is_pinned(page)
    with pytest.raises(LeaseError):
        glue.free_page(page, leases)
    glue.unpin_transfer(page, leases)
    leases.acquire(0, step=2)
    with pytest.raises(LeaseError):
        glue.free_page(page, leases)
    leases.release(0)
    glue.free_page(page, leases)
    assert glue.host.free_count == glue.resident.free_count == 1
    assert not leases.tracker.pages


def test_missing_slot_pin_is_atomic():
    glue = HiSparseManagerGlue(1, 1)
    leases = LeaseManager(1)
    leases.register(0)
    glue.host.allocate(('r', 0))
    with pytest.raises(KeyError):
        glue.pin_transfer(('r', 0), leases, 1)
    assert not leases.is_pinned(0)
    assert not glue.host.is_pinned(('r', 0))
