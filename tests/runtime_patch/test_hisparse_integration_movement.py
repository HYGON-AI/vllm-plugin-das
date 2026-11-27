"""CPU transfer bytes are authoritative before group/rank completions escape."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.hisparse.integration.data_movement import CPUTransferApplier
from vllm_hcu.hisparse.coordinator import HiSparseCoordinator
from vllm_hcu.hisparse.device_adapter import PackedRowLayout
from vllm_hcu.hisparse.runtime import PagedCacheView
from vllm_hcu.hisparse.submission import CompletionTopology, CPUFakeCompleter
from vllm_hcu.hisparse.residency import PageState
from vllm_hcu.hisparse.types import SparseKVPageTransfer


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_HISPARSE_RESIDENCY', '1')


@pytest.mark.parametrize('groups', [1, 2, 3])
@pytest.mark.parametrize('restore', [False, True])
def test_page_bytes_and_completion_after_all_groups(groups, restore):
    hosts = tuple(torch.arange(24, dtype=torch.uint8).view(8, 3) + 10*g for g in range(groups))
    residents = tuple(torch.full((8, 3), 77+g, dtype=torch.uint8) for g in range(groups))
    expected = [h[2:4].clone() if restore else r[(g+1)*2:(g+2)*2].clone()
                for g, (h, r) in enumerate(zip(hosts, residents))]
    events = []
    def acknowledge(tid, rid, group, worker):
        for g in range(groups):
            dst = residents[g][(g+1)*2:(g+2)*2] if restore else hosts[g][2:4]
            assert torch.equal(dst, expected[g])
        events.append((tid, rid, group, worker))
    t = SparseKVPageTransfer(7, 1, tuple(range(1, groups+1)), restore)
    a = CPUTransferApplier(hosts, residents, block_size=2, acknowledge=acknowledge)
    result = a.apply([t], {7: 'r'})
    assert result.copied_rows == 2*groups and result.verified_bytes == 6*groups
    assert events == [(7, 'r', g, 0) for g in range(groups)]
    assert a.apply([t], {7: 'r'}).copied_rows == 0
    assert len(events) == groups


def test_actual_coordinator_only_restores_after_all_rank_group_copies():
    c = HiSparseCoordinator(block_size=2, resident_capacity=1, host_capacity=2,
                            num_resident_groups=2, num_workers=2)
    c.register_request('r', 1)
    transfer, = c.plan_step({'r': [0]}).command.page_transfers
    topology = CompletionTopology(2, 2)
    topology.expect(transfer.transfer_id, 'r')
    completer = CPUFakeCompleter(c, topology)
    pools = []
    for rank in range(2):
        hosts = (torch.ones(4, 2), torch.full((4, 2), 2.0))
        residents = (torch.zeros(4, 2), torch.zeros(4, 2))
        pools.append((hosts, residents))
        CPUTransferApplier(hosts, residents, block_size=2, worker=rank,
            acknowledge=completer.complete).apply([transfer], {transfer.transfer_id: 'r'})
        assert c.planners['r'].leases.is_pinned(0) == (rank == 0)
    assert c.planners['r'].tracker.pages[0].state is PageState.RESIDENT
    assert not c.outstanding_transfers
    assert all(torch.equal(r[2:4], h[:2]) for hosts, residents in pools for h, r in zip(hosts, residents))


def test_packed_fp16_padding_uses_row_stride_not_width_or_itemsize():
    raw = torch.zeros(132, dtype=torch.uint8)
    view = PagedCacheView.bind(raw, dtype=torch.float16, row_width=2, byte_offset=4,
                              block_stride=16, num_blocks=3, block_size=2)
    layout = PackedRowLayout.from_paged_view(view, 'fp16')
    host = torch.tensor([[float('nan'), -0.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=torch.float16)
    before = layout.row_cache[2:4].clone()  # padding after block zero
    result = CPUTransferApplier(host, layout, block_size=2).apply([SparseKVPageTransfer(1, 0, (2,), True)], {1:'r'})
    assert result.verified_bytes == 8
    assert torch.equal(layout.pages[2].view(torch.uint8), host[:2].view(torch.uint8))
    assert torch.equal(layout.row_cache[2:4], before)


@pytest.mark.parametrize('bad', ['bounds', 'groups', 'duplicate', 'dtype', 'alias', 'gradient'])
def test_preflight_rejects_bad_batch_before_any_bytes_or_ack(bad):
    host, resident = torch.ones(8, 2), torch.zeros(8, 2)
    transfers = [SparseKVPageTransfer(1, 0, (1,), True)]
    if bad == 'bounds': transfers.append(SparseKVPageTransfer(2, 1, (99,), True))
    if bad == 'groups': transfers[0] = SparseKVPageTransfer(1, 0, (1, 2), True)
    if bad == 'duplicate': transfers *= 2
    if bad == 'dtype': host = host.double()
    if bad == 'alias': host = resident
    if bad == 'gradient': host.requires_grad_(True)
    before = resident.clone()
    a = CPUTransferApplier(host, resident, block_size=2, acknowledge=lambda *a: pytest.fail('early ack'))
    with pytest.raises(ValueError):
        a.apply(transfers, {1:'r', 2:'r'})
    assert torch.equal(resident, before)


def test_callback_exception_retry_preserves_ack_order_without_recopy():
    host, resident = (torch.ones(4, 2), torch.full((4, 2), 2.0)), (torch.zeros(4, 2), torch.zeros(4, 2))
    events = []
    fail = [True]
    def ack(tid, rid, group, worker):
        if group == 1 and fail[0]:
            fail[0] = False
            raise RuntimeError('temporary completion failure')
        events.append(group)
    a = CPUTransferApplier(host, resident, block_size=2, acknowledge=ack)
    t = SparseKVPageTransfer(1, 0, (1, 1), True)
    with pytest.raises(RuntimeError): a.apply([t], {1:'r'})
    host[0].fill_(8)  # successful bytes must not be copied again on ack retry
    assert a.apply([t], {1:'r'}).copied_rows == 0
    assert events == [0, 1] and bool((resident[0][2:4] == 1).all())
    with pytest.raises(ValueError, match='reused'):
        a.apply([SparseKVPageTransfer(1, 1, (1, 1), True)], {1:'r'})


def test_cuda_double_rejected_and_flag_off_does_not_inspect(monkeypatch):
    fake = SimpleNamespace(device=SimpleNamespace(type='cuda'))
    a = CPUTransferApplier(fake, fake, block_size=2)
    with pytest.raises(NotImplementedError, match='CUDA'):
        a.apply([], {})
    monkeypatch.delenv('VLLM_HCU_HISPARSE_RESIDENCY')
    assert a.apply(object(), object()).copied_rows == 0


def test_runtime_copy_exception_rolls_back_batch_before_ack(monkeypatch):
    hosts = (torch.ones(4, 2), torch.full((4, 2), 2.0))
    residents = (torch.zeros(4, 2), torch.zeros(4, 2))
    original = torch.Tensor.copy_
    calls = [0]
    def fail_second(self, source, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError('injected CPU copy failure')
        return original(self, source, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'copy_', fail_second)
    events = []
    a = CPUTransferApplier(hosts, residents, block_size=2, acknowledge=lambda *args: events.append(args))
    t = SparseKVPageTransfer(1, 0, (1, 1), True)
    with pytest.raises(RuntimeError, match='injected'): a.apply([t], {1:'r'})
    assert not events and all(not bool(r.any()) for r in residents)
    assert a.apply([t], {1:'r'}).copied_rows == 4
    assert len(events) == 2


def test_disjoint_group_views_in_one_host_backing_are_supported():
    backing = torch.arange(32, dtype=torch.uint8)
    hosts = (backing[:16].view(8, 2), backing[16:].view(8, 2))
    residents = (torch.zeros(4, 2, dtype=torch.uint8), torch.zeros(4, 2, dtype=torch.uint8))
    a = CPUTransferApplier(hosts, residents, block_size=2)
    result = a.apply([SparseKVPageTransfer(1, 0, (1, 1), True)], {1:'r'})
    assert result.copied_rows == 4
    assert all(torch.equal(r[2:4], h[:2]) for h, r in zip(hosts, residents))


def test_empty_cpu_pools_have_no_spurious_pointer_alias_error():
    hosts = (torch.empty(0, 2), torch.empty(0, 2))
    residents = (torch.empty(0, 2), torch.empty(0, 2))
    assert CPUTransferApplier(hosts, residents, block_size=2).apply([], {}).completed == ()
