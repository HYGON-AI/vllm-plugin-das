# SPDX-License-Identifier: Apache-2.0
"""Host page plans and receive-slot validity for LayerSplit prefills."""
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PageGroup:
    slot: int
    block_size: int  # Uncompressed request tokens per physical page.
    num_blocks: int
    prefixes: tuple[str, ...]
    sliding_window: int | None = None


@dataclass(frozen=True)
class PrefillRequest:
    req_id: str
    num_computed_tokens: int
    prompt_len: int
    block_ids: tuple[Sequence[int], ...]
    keep_prompt_rows: bool


def keeps_prompt_rows(params):
    return params is not None and (
        params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None
    )


def is_layer_split_mooncake_producer(config):
    transfer = getattr(config, 'kv_transfer_config', None)
    if (transfer is None or transfer.kv_role != 'kv_producer'
            or transfer.kv_connector_module_path != 'hcu_vllm_das.mooncake_layer_split'):
        return False
    from .mooncake_layer_split import CONNECTOR

    return transfer.kv_connector == CONNECTOR


def _has_pending_kv_transfer(output, *, send_only_mooncake):
    metadata = getattr(output, 'kv_connector_metadata', None)
    if metadata is None:
        return False
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorMetadata,
    )

    # Empty sends only register events. The Layer Split producer can also
    # publish completed requests while planning fresh pages for this batch.
    return (type(metadata) is not MooncakeConnectorMetadata
            or bool(metadata.reqs_to_recv or metadata.reqs_not_processed
                    or getattr(metadata, 'hcu_l3_loads', None))
            or (not send_only_mooncake
                and any(blocks for _, blocks in metadata.reqs_to_send.values())))


def prefill_requests(output, *, send_only_mooncake=False):
    scheduled = output.num_scheduled_tokens
    cached = output.scheduled_cached_reqs.req_ids
    continuing = getattr(output, 'hcu_prefill_continuations', ())
    if (not scheduled or len(continuing) != len(cached)
            or output.scheduled_spec_decode_tokens or output.scheduled_encoder_inputs
            or getattr(output, 'has_sync_kv_loads', False)
            or _has_pending_kv_transfer(output, send_only_mooncake=send_only_mooncake)
            or len(output.scheduled_new_reqs) + len(cached) != len(scheduled)):
        return None
    requests = {req.req_id: req for req in continuing}
    if requests.keys() != set(cached):
        return None
    for req in output.scheduled_new_reqs:
        if (req.req_id in requests or req.replay_start or req.prompt_token_ids is None
                or req.mm_features):
            return None
        requests[req.req_id] = PrefillRequest(
            req.req_id, req.num_computed_tokens, len(req.prompt_token_ids), req.block_ids,
            keeps_prompt_rows(req.sampling_params))
    if requests.keys() != scheduled.keys():
        return None
    for rid, count in scheduled.items():
        req = requests[rid]
        if (type(count) is not int or count <= 0 or type(req.num_computed_tokens) is not int
                or req.num_computed_tokens < 0
                or req.num_computed_tokens + count > req.prompt_len):
            return None
    return requests


def _request_pages(req, group, start, end):
    if group.slot >= len(req.block_ids):
        return None
    first = start // group.block_size
    stop = (end + group.block_size - 1) // group.block_size
    active = req.block_ids[group.slot][first:stop]
    if len(active) != stop - first or any(type(i) is not int or not 0 < i < group.num_blocks
                                         for i in active):
        return None
    return active


def fresh_prefill_page_ids(output, groups, *, send_only_mooncake=False, requests=None):
    """Exact global page union for text prefills with known host block tables."""
    if requests is None:
        requests = prefill_requests(output, send_only_mooncake=send_only_mooncake)
    if requests is None:
        return None
    result = {}
    for group in groups:
        selected = set()
        for rid, count in output.num_scheduled_tokens.items():
            req = requests[rid]
            active = _request_pages(req, group, 0, req.num_computed_tokens + count)
            if active is None:
                return None
            selected.update(active)
        result[group.slot] = tuple(sorted(selected))
    return result


def fresh_swa_prefill_page_ids(output, groups, *, replay_window=None, keep_prompt_rows=False,
                               send_only_mooncake=False, requests=None):
    """Global SWA page unions for full, first replay and later replay views.

    PCP partitions scheduled rows into contiguous segments. Together they read
    the suffix plus at most window-1 preceding cached rows. At the replay cut, the first layer already wrote
    the full KV and reads the kept tail plus its history. Later layers only
    wrote the tail, and Core floors their reads at the replay boundary.
    """
    if requests is None:
        requests = prefill_requests(output, send_only_mooncake=send_only_mooncake)
    if requests is None:
        return None
    result = {}
    for group in groups:
        window = group.sliding_window
        if not window or (replay_window is not None and window != replay_window):
            return None
        full, first_replay, later_replay = set(), set(), set()
        trimmed = False
        for rid, count in output.num_scheduled_tokens.items():
            req = requests[rid]
            start = req.num_computed_tokens
            end = start + count
            first_page = max(0, start - window + 1) // group.block_size
            active = _request_pages(req, group, first_page * group.block_size, end)
            if active is None:
                return None
            full.update(active)
            if replay_window is None:
                continue
            keep = keep_prompt_rows or req.keep_prompt_rows
            drop = 0 if keep else max(0, count - replay_window)
            trimmed |= drop > 0
            tail_start = start + drop
            # All subranges use coordinates already validated by the full view.
            halo_page = max(0, tail_start - window + 1) // group.block_size
            first_replay.update(active[halo_page - first_page:])
            # Core clamps the later replay floor only for trimmed requests.
            later_replay.update(active[tail_start // group.block_size - first_page:] if drop else active)
        # Core can gather the old halo for zero-query segments after the
        # first prefill row. The exact first-layer union then needs PCP order.
        first_is_exact = replay_window is not None and (
            not trimmed or (len(requests) == 1
                            and all(req.num_computed_tokens == 0 for req in requests.values())))
        result[group.slot] = (
            tuple(sorted(full)),
            tuple(sorted(first_replay)) if first_is_exact else None,
            tuple(sorted(later_replay)) if replay_window is not None else None,
        )
    return result


@dataclass(frozen=True)
class FirstSwaReplay:
    group: PageGroup
    requests: dict[str, PrefillRequest]
    keep_prompt_rows: bool

    def page_ids(self, req_ids, lengths, rank_chunks, decode_threshold):
        """Match Core's first replay SWA view across all PCP ranks."""
        window = self.group.sliding_window
        assert window is not None
        requests = [self.requests[rid] for rid in req_ids]
        starts = [req.num_computed_tokens for req in requests]
        cuts = [
            start + max(0, int(length) - window)
            if not (self.keep_prompt_rows or req.keep_prompt_rows) else start
            for req, start, length in zip(requests, starts, lengths, strict=True)
        ]
        selected = set()
        for chunks in rank_chunks:
            in_prefill = False
            # Core orders the rank's segments by request and then query offset.
            for index, offset, count in sorted(chunks):
                end = starts[index] + offset + count
                kept = max(0, min(count, end - cuts[index]))
                in_prefill |= kept > decode_threshold
                # Before the first prefill row, zero-query rows contribute no
                # decode indices. After it, Core still gathers their old halo.
                if kept or (in_prefill and window > 1):
                    first = max(0, end - kept - window + 1)
                    active = _request_pages(requests[index], self.group, first, end)
                    if active is None:
                        return None
                    selected.update(active)
        return tuple(sorted(selected))


@dataclass
class PrefillPages:
    by_prefix: dict
    receive_slot_by_prefix: dict[str, tuple[int, bool]]
    received: dict[tuple[int, bool], str] = field(default_factory=dict)
    swa_replay_by_prefix: dict = field(default_factory=dict)
    replay_layers: object | None = None

    complete_prompts: bool = False
    local_swa_write: tuple[str, object] | None = None
    swa_history_by_prefix: dict = field(default_factory=dict)
    swa_replay_history_by_prefix: dict = field(default_factory=dict)
    has_cached_prefix: bool = False
    mirrored_cut: tuple[str, object] | None = None
    transport_only: bool = False
    first_swa_replay: FirstSwaReplay | None = None
    prepared_kv_source: object | None = None
    kv_allgather_stream: object | None = None

    def mirrored_first_replay(self, prefix, metadata):
        if self.mirrored_cut is None:
            return False
        stored_prefix, replay = self.mirrored_cut
        return stored_prefix == prefix and metadata is replay.forward_context.attn_metadata

    def can_fill_swa(self, prefix, metadata):
        # Only independent SWA pools with known fresh pages are registered.
        # The replay cut reads a halo written by the separate full-batch KV
        # pass. Its compact insert alone cannot populate that halo.
        if prefix not in self.by_prefix or not prefix.endswith('.swa_cache'):
            return False
        layers = self.replay_layers
        replay = None if layers is None else layers.replay_batch
        if replay is not None and metadata is replay.forward_context.attn_metadata:
            if self.complete_prompts and self.mirrored_first_replay(prefix, metadata):
                return prefix in self.swa_history_by_prefix
            # Each later layer gathers the kept rows. Short or untrimmed
            # requests can still read the history that precedes this chunk.
            return (prefix != layers.first_swa_prefix
                    and prefix in self.swa_replay_by_prefix
                    and prefix in self.swa_replay_history_by_prefix)
        # A recorded None means the plan proved there are no historical pages.
        # A missing plan must use the normal broadcast.
        return prefix in self.swa_history_by_prefix

    def local_write_history(self, prefix, metadata):
        replay = None if self.replay_layers is None else self.replay_layers.replay_batch
        if replay is not None and metadata is replay.forward_context.attn_metadata:
            return self.swa_replay_history_by_prefix.get(prefix)
        return self.swa_history_by_prefix.get(prefix)

    def take_local_swa(self, prefix, metadata):
        entry, self.local_swa_write = self.local_swa_write, None
        return entry is not None and entry[0] == prefix and entry[1] is metadata

    def ids(self, prefix, metadata):
        replay = None if self.replay_layers is None else self.replay_layers.replay_batch
        if (prefix.endswith('.swa_cache') and replay is not None
                and metadata is replay.forward_context.attn_metadata):
            return self.swa_replay_by_prefix.get(prefix)
        return self.by_prefix.get(prefix)

    def ready(self, prefix):
        slot = self.receive_slot_by_prefix.get(prefix)
        return slot is not None and self.received.get(slot) == prefix

    def _invalidate_prepared_kv(self, slot):
        source = self.prepared_kv_source
        if source is not None and self.receive_slot_by_prefix.get(source.prefix) == slot:
            # The storage address can be reused by a newer transfer.
            self.prepared_kv_source = None

    def finish_transfer(self, prefix):
        slot = self.receive_slot_by_prefix.get(prefix)
        if slot is not None:
            # All ranks use the same logical slot keys. An owner may keep
            # its own page, but it must match the peers' collective decision.
            self._invalidate_prepared_kv(slot)
            self.received[slot] = prefix

    def source_written(self, prefix):
        slot = self.receive_slot_by_prefix.get(prefix)
        if slot is not None:
            self._invalidate_prepared_kv(slot)
            if self.received.get(slot) == prefix:
                del self.received[slot]


_active = ContextVar('hcu_layer_split_prefill_pages', default=None)


def active_prefill_pages():
    return _active.get()


@contextmanager
def prefill_pages_scope(pages):
    token = _active.set(pages)
    try:
        yield
    finally:
        _active.reset(token)
