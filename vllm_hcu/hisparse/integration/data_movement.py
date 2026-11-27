# SPDX-License-Identifier: Apache-2.0
"""Transactional CPU reference copies; device stream/event execution is TODO."""
from dataclasses import dataclass

import torch

from ..decode_step import residency_enabled
from ..device_adapter import DeviceTensorPolicy, PackedRowLayout, _positive, synchronize_tensors


@dataclass(frozen=True)
class MovementResult:
    copied_rows: int = 0
    verified_bytes: int = 0
    completed: tuple = ()


class CPUTransferApplier:
    """Copy and verify every group before publishing completion for a transfer.

    `acknowledge(tid, request_id, group, worker)` may be CPUFakeCompleter.complete.
    Retry after callback failure does not recopy bytes or re-ack successful groups.
    Transfer IDs are immutable and scoped to one coordinator lifetime.
    """

    def __init__(self, host_rows, resident_rows, *, block_size, acknowledge=None, worker=0):
        self.hosts = host_rows if isinstance(host_rows, (tuple, list)) else (host_rows,)
        self.residents = resident_rows if isinstance(resident_rows, (tuple, list)) else (resident_rows,)
        self.block_size = _positive(block_size, 'block size')
        self.acknowledge = acknowledge
        self.worker = _positive(worker, 'worker', zero=True)
        self._copied = {}
        self._acked = set()

    def apply(self, transfers, request_ids):
        if not residency_enabled():
            return MovementResult()
        transfers = tuple(transfers)
        if not self.hosts or len(self.hosts) != len(self.residents):
            raise ValueError('supply host/resident tensors for every group')
        if len({t.transfer_id for t in transfers}) != len(transfers):
            raise ValueError('duplicate transfer IDs')
        layouts = []
        intervals = []
        for host, resident in zip(self.hosts, self.residents):
            DeviceTensorPolicy.require_cpu(host, 'host rows')
            if isinstance(resident, PackedRowLayout):
                DeviceTensorPolicy.require_cpu(resident.pages, 'resident pages')
                rows, stride = resident.row_cache, resident.block_stride_rows
                if resident.block_size != self.block_size:
                    raise ValueError('resident block geometry mismatch')
            else:
                rows = DeviceTensorPolicy.require_cpu(resident, 'resident rows')
                stride = self.block_size
            if (host.ndim != 2 or rows.ndim != 2 or host.dtype != rows.dtype
                    or host.shape[1] != rows.shape[1] or host.shape[1] == 0
                    or not host.is_contiguous() or rows.stride(1) != 1
                    or rows.stride(0) != rows.shape[1] or host.requires_grad or rows.requires_grad):
                raise ValueError('copy requires compatible CPU rows without gradients')
            for tensor in (host, rows):
                start = tensor.data_ptr()
                end = start + tensor.numel() * tensor.element_size()
                if tensor.numel() and any(tensor.device == dev and start < hi and lo < end for dev, lo, hi in intervals):
                    raise ValueError('transfer pools must have non-overlapping row storage')
                if tensor.numel():
                    intervals.append((tensor.device, start, end))
            layouts.append((host, rows, stride))
        work, signatures = [], {}
        endpoints = set()
        for t in transfers:
            _positive(t.transfer_id, 'transfer ID')
            _positive(t.host_block_id, 'host block', zero=True)
            if len(t.resident_block_ids) != len(layouts):
                raise ValueError('transfer group count mismatch')
            rid = request_ids[t.transfer_id]
            if not isinstance(rid, str) or not rid:
                raise ValueError('invalid transfer request ID')
            signature = (rid, t.host_block_id, tuple(t.resident_block_ids), t.restore)
            signatures[t.transfer_id] = signature
            if t.transfer_id in self._copied and self._copied[t.transfer_id] != signature:
                raise ValueError('transfer ID reused with a different descriptor')
            for group, ((host, resident, stride), block) in enumerate(zip(layouts, t.resident_block_ids)):
                _positive(block, 'resident block')
                h = t.host_block_id * self.block_size
                d = block * stride
                if h + self.block_size > host.shape[0] or d + self.block_size > resident.shape[0]:
                    raise ValueError('transfer page out of bounds')
                for space, page in [('host', t.host_block_id), ('resident', block)]:
                    key = (group, space, page)
                    if key in endpoints:
                        raise ValueError('conflicting transfer endpoints in one batch')
                    endpoints.add(key)
                if t.transfer_id not in self._copied:
                    src, dst = ((host[h:h+self.block_size], resident[d:d+self.block_size]) if t.restore
                                else (resident[d:d+self.block_size], host[h:h+self.block_size]))
                    work.append((src.clone(), dst, dst.clone()))
        rows = verified = 0
        try:
            for source, destination, _ in work:
                destination.copy_(source.to(destination.device, non_blocking=False), non_blocking=False)
                synchronize_tensors(destination)
                if not torch.equal(destination.to('cpu').view(torch.uint8), source.to('cpu').view(torch.uint8)):
                    raise RuntimeError('transfer byte verification failed')
                rows += self.block_size
                verified += source.numel() * source.element_size()
        except Exception:
            for _, destination, previous in reversed(work):
                destination.copy_(previous, non_blocking=False)
                synchronize_tensors(destination)
            raise
        self._copied.update(signatures)
        completed = []
        # Only after all group bytes are copied and verified may any ack escape.
        for t in transfers:
            for group in range(len(layouts)):
                key = (t.transfer_id, group)
                if key not in self._acked:
                    if self.acknowledge is not None:
                        self.acknowledge(t.transfer_id, request_ids[t.transfer_id], group, self.worker)
                    self._acked.add(key)
            completed.append(t.transfer_id)
        return MovementResult(rows, verified, tuple(completed))


def apply_device_transfers(host_rows, resident_rows, transfers, request_ids, *, block_size,
                           acknowledge=None, worker=0):
    """Synchronous torch H2D/D2H, enabled by VLLM_HCU_HISPARSE_DEVICE=1.

    Every destination is synchronized and byte-verified before acknowledgement.
    CPU fallback retains the same transaction and completion ordering.
    """
    if not residency_enabled():
        return MovementResult()
    residents = resident_rows if isinstance(resident_rows, (tuple, list)) else (resident_rows,)
    for resident in residents:
        DeviceTensorPolicy.require_cpu(resident.pages if isinstance(resident, PackedRowLayout) else resident,
                                       'transfer destination')
    return CPUTransferApplier(host_rows, resident_rows, block_size=block_size,
        acknowledge=acknowledge, worker=worker).apply(transfers, request_ids)
