# SPDX-License-Identifier: Apache-2.0
"""Reuse the target's complete row mirror for sealed HiSparse pages."""

import numpy as np

_LAYERS = 12
_PAGE = 64 * 656


def _columns(descriptors, n):
    return tuple(a[:n] for a in (
        descriptors.src_np, descriptors.dst_np, descriptors.sizes_np,
    ))


def _compact(descriptors, count, mirror):
    # Both lists have been validated by their normal descriptor builders.
    # Require disjoint destinations, complete pages and identical addresses
    # across all twelve layers. Never match by host block number alone.
    src, dst, sizes = _columns(descriptors, count)
    a, b, lengths = mirror
    if count < 2 * _LAYERS or count % _LAYERS or not len(b) or np.any(sizes != _PAGE):
        return count
    order = b.argsort()
    prior = b[order]
    if (np.any(np.diff(prior) < lengths[order[:-1]])
            or np.any(np.diff(np.sort(dst)) < _PAGE)):
        return count
    slot = order[np.searchsorted(prior, dst).clip(max=len(b) - 1)]
    same = (b[slot] == dst) & (a[slot] == src) & (lengths[slot] == _PAGE)
    complete = same.reshape(-1, _LAYERS).all(1)
    if not complete.any():
        return count
    # Submit at least one complete page through the original stream. Core
    # records the normal completion event for the entire transfer ID list.
    if complete.all():
        complete[-1] = False
    keep = np.repeat(~complete, _LAYERS)
    kept = int(keep.sum())
    for column in (src, dst, sizes):
        column[:kept] = column[keep]
    return kept


class SealedPages:
    """A single handoff from finish_forward to the next start_step."""

    def __init__(self, worker):
        self.worker = worker
        self.submit = worker._submit_dma_descriptors
        self.finish = worker._finish_previous_step
        self.reset()

    def reset(self):
        self.pending = self.active = None

    def mirror(self, descriptors, count, layers, ready_event):
        w = self.worker
        self.reset()
        transfers = w._post_forward_transfers
        if (ready_event is None or w.kernel_block_size != 64 or w._draft_layers or w._draft_mirror_pending
                or len(w.cache_handles) != _LAYERS or layers != tuple(range(_LAYERS))
                or len(transfers) < 2 or w.cache_handles[0].runtime.eager_host_mirror):
            return self.submit(descriptors, count, ready_event=ready_event)
        # Core can issue the single all-layer DMA at the last layer callback,
        # before finish_forward. This is eligible only when that one event
        # covers all layers and there was no preceding layer submission.
        if ready_event is not w._forward_ready_event:
            events = getattr(w, '_layer_ready_events', ())
            if (len(events) != _LAYERS or ready_event is not events[-1]
                    or w._per_layer_mirrored != set(layers) or w._submitted_mirror_layers):
                return self.submit(descriptors, count, ready_event=ready_event)
        # The scheduler publishes only sealed pages here. Lookahead slots are
        # excluded. Independent draft layers must still use the original path.
        if not all(t.after_forward and not t.restore for t in transfers):
            return self.submit(descriptors, count, ready_event=ready_event)
        saved = tuple(a.copy() for a in _columns(descriptors, count))
        ids = tuple(t.transfer_id for t in transfers)
        result = self.submit(descriptors, count, ready_event=ready_event)
        self.pending = (transfers, ids, saved)
        return result

    def finish_previous(self):
        w = self.worker
        pending = self.pending
        self.reset()
        if (pending is not None and pending[0] is w._post_forward_transfers
                and not w._draft_layers and not w._draft_mirror_pending):
            self.active = pending
        try:
            return self.finish()
        finally:
            self.reset()

    def submit_checked(self, descriptors, descriptor_count, transfer_ids=(), ready_event=None):
        active = self.active
        self.reset()
        if (active is not None and ready_event is None and transfer_ids == active[1]
                and descriptor_count == len(transfer_ids) * _LAYERS):
            descriptor_count = _compact(descriptors, descriptor_count, active[2])
        return self.submit(descriptors, descriptor_count, transfer_ids, ready_event)
