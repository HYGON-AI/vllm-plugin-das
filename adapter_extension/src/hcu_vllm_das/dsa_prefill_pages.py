# SPDX-License-Identifier: Apache-2.0
"""Host page plans and receive-slot validity for newly admitted LayerSplit prefills."""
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


def _has_pending_kv_transfer(output):
    metadata = getattr(output, 'kv_connector_metadata', None)
    if metadata is None:
        return False
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorMetadata,
    )

    # Mooncake attaches an empty metadata record to every scheduler step.
    # Empty send lists only register producer events; no pages are published.
    return (type(metadata) is not MooncakeConnectorMetadata
            or bool(metadata.reqs_to_recv
                    or any(blocks for _, blocks in metadata.reqs_to_send.values())
                    or metadata.reqs_not_processed))


def _fresh_prefill_requests(output):
    scheduled = output.num_scheduled_tokens
    if (not scheduled or output.scheduled_cached_reqs.req_ids
            or output.scheduled_spec_decode_tokens or output.scheduled_encoder_inputs
            or getattr(output, 'has_sync_kv_loads', False)
            or _has_pending_kv_transfer(output)
            or len(output.scheduled_new_reqs) != len(scheduled)):
        return None
    requests = {req.req_id: req for req in output.scheduled_new_reqs}
    if requests.keys() != scheduled.keys():
        return None
    for rid, count in scheduled.items():
        req = requests[rid]
        if (type(count) is not int or count <= 0 or type(req.num_computed_tokens) is not int
                or req.num_computed_tokens < 0
                or req.replay_start or req.prompt_token_ids is None
                or req.mm_features or req.num_computed_tokens + count > len(req.prompt_token_ids)):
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


def fresh_prefill_page_ids(output, groups):
    """Exact global page union for newly admitted text prefills, including prefix hits."""
    requests = _fresh_prefill_requests(output)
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


def fresh_swa_prefill_page_ids(output, groups, *, replay_window=None, keep_prompt_rows=False):
    """Global SWA page unions for full, first replay and later replay views.

    PCP partitions scheduled rows into contiguous segments. Together they read
    the suffix plus at most window-1 preceding cached rows. At the replay cut, the first layer already wrote
    the full KV and reads the kept tail plus its history. Later layers only
    wrote the tail, and Core floors their reads at the replay boundary.
    """
    requests = _fresh_prefill_requests(output)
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
            params = req.sampling_params
            keep = keep_prompt_rows or (params is not None and (
                params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None))
            drop = 0 if keep else max(0, count - replay_window)
            trimmed |= drop > 0
            tail_start = start + drop
            # All subranges use coordinates already validated by the full view.
            halo_page = max(0, tail_start - window + 1) // group.block_size
            first_replay.update(active[halo_page - first_page:])
            # Core clamps the later replay floor only for trimmed requests.
            later_replay.update(active[tail_start // group.block_size - first_page:] if drop else active)
        # At the cut, Core can retain zero-query PCP segments after another
        # request's first live prefill row. Their gather still includes the
        # old window halo. Keep native selection at this one layer for batches
        # where that can happen. Later replay floors those empty spans to zero.
        first_is_exact = replay_window is not None and (
            not trimmed or (len(requests) == 1
                            and all(req.num_computed_tokens == 0 for req in requests.values())))
        result[group.slot] = (
            tuple(sorted(full)),
            tuple(sorted(first_replay)) if first_is_exact else None,
            tuple(sorted(later_replay)) if replay_window is not None else None,
        )
    return result


@dataclass
class PrefillPages:
    by_prefix: dict
    group_by_prefix: dict[str, int]
    received: dict[int, str] = field(default_factory=dict)
    swa_replay_by_prefix: dict = field(default_factory=dict)
    replay_layers: object | None = None

    complete_prompts: bool = False
    local_swa_write: tuple[str, object] | None = None
    swa_history_by_prefix: dict = field(default_factory=dict)
    replay_reads_history: bool = False
    has_cached_prefix: bool = False
    mirrored_cut: tuple[str, object] | None = None

    def mirrored_first_replay(self, prefix, metadata):
        if self.mirrored_cut is None:
            return False
        stored_prefix, replay = self.mirrored_cut
        return stored_prefix == prefix and metadata is replay.forward_context.attn_metadata

    def can_fill_swa(self, prefix, metadata):
        # Only independent SWA pools with known fresh pages are registered.
        # The replay cut reads a halo written by the separate full-batch KV
        # pass. Its compact insert alone cannot populate that halo.
        if not self.complete_prompts or prefix not in self.by_prefix or not prefix.endswith('.swa_cache'):
            return False
        layers = self.replay_layers
        replay = None if layers is None else layers.replay_batch
        if replay is not None and metadata is replay.forward_context.attn_metadata:
            if self.mirrored_first_replay(prefix, metadata):
                return True
            return (not self.replay_reads_history and prefix != layers.first_swa_prefix
                    and prefix in self.swa_replay_by_prefix)
        return True

    def local_write_history(self, prefix, metadata):
        replay = None if self.replay_layers is None else self.replay_layers.replay_batch
        if replay is not None and metadata is replay.forward_context.attn_metadata:
            return None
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
        group = self.group_by_prefix.get(prefix)
        return group is not None and self.received.get(group) == prefix

    def finish_transfer(self, prefix):
        group = self.group_by_prefix.get(prefix)
        if group is not None:
            # Remote main KV and index K can share the same receive area on
            # some ranks. All ranks must make the SAME collective decision.
            self.received[group] = prefix

    def source_written(self, prefix):
        group = self.group_by_prefix.get(prefix)
        if group is not None and self.received.get(group) == prefix:
            del self.received[group]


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
