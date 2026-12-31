# SPDX-License-Identifier: Apache-2.0
"""Select the V4.1 PCP manager and prepare pages when Layer Split is enabled."""
from functools import cache

import torch

from .dsa_cache_pools import indexer_receive_slot
from .dsa_prefill_pages import (
    FirstSwaReplay,
    PageGroup,
    PrefillPages,
    active_prefill_pages,
    fresh_prefill_page_ids,
    fresh_swa_prefill_page_ids,
    is_layer_split_mooncake_producer,
    prefill_pages_scope,
    prefill_requests,
)

_UNKNOWN_REPLAY = object()
_MIN_COMM_OVERLAP_TOKENS = 16_384


def _matches(config):
    from .dsa_cache_layer_split import split_config

    return split_config(config) is not None


def _multimodal_pcp(config):
    from .v41_pcp import is_v41, validate_multimodal_pcp_width
    from .v41_pcp_activation import pcp_enabled_for

    model = config.model_config
    if (config.parallel_config.prefill_context_parallel_size <= 1
            or not is_v41(model.hf_config)
            or not getattr(model, 'supports_multimodal_inputs', False)
            or not pcp_enabled_for(config)):
        return False
    validate_multimodal_pcp_width(config)
    return True


def _page_groups(cache_config, block_sizes):
    from vllm.v1.kv_cache_interface import get_kv_cache_spec_sliding_window

    from .dsa_cache_layer_split import _source_block_sizes, _transport_regions

    # The independent planner assigns a disjoint page range to each group
    # and separates main and indexer receive slots within the group.
    # Only use this shortcut with the registered independent layout.
    groups = []
    if not _transport_regions:
        return ()
    for slot, group in enumerate(cache_config.kv_cache_groups):
        names = tuple(name for name in group.layer_names if name in _source_block_sizes)
        if not names:
            continue
        swa = tuple(name for name in names if name.endswith('.swa_cache'))
        # Don't plan a mixed group: SWA would not have the same page extents.
        if (swa and swa != names) or any(name not in _transport_regions for name in names):
            return ()
        size = block_sizes[slot]
        count = _transport_regions[names[0]][2]
        if any(_source_block_sizes[name] != size or _transport_regions[name][2] != count
               for name in names):
            return ()
        window = get_kv_cache_spec_sliding_window(group.kv_cache_spec) if swa else None
        if swa and not window:
            continue
        groups.append(PageGroup(slot, size, count, names, window))
    return tuple(groups)


def _upload(ids, device):
    return torch.tensor(ids, dtype=torch.int64, pin_memory=device.type == 'cuda').to(
        device, non_blocking=True)


def _upload_page_lists(page_lists, device):
    # All page IDs are known on the host. Copy them once, then share immutable
    # contiguous views across the layers that use each list.
    offsets = {}
    packed = []
    for ids in page_lists:
        if ids is not None and ids not in offsets:
            offsets[ids] = len(packed)
            packed.extend(ids)
    if not offsets:
        return {}
    storage = _upload(packed, device)
    return {ids: storage.narrow(0, offset, len(ids)) for ids, offset in offsets.items()}


def _add_swa_pages(pages, groups, batch, model_state, device, *,
                   send_only_mooncake=False, requests=None):
    if not groups:
        return
    if requests is None:
        requests = prefill_requests(batch, send_only_mooncake=send_only_mooncake)
    if requests is None:
        return
    if model_state is None or not hasattr(model_state, 'decoder_replay_layers'):
        return
    replay = model_state.decoder_replay_layers
    if replay is not None and not all(hasattr(replay, name) for name in
                                      ('window', 'first_swa_prefix', 'replay_batch')):
        return
    keep_prompt_rows = (replay is not None and
                        model_state.vllm_config.aux_output_config.enable_return_routed_experts)
    plan = fresh_swa_prefill_page_ids(
        batch, groups,
        requests=requests,
        replay_window=replay.window if replay is not None else None,
        keep_prompt_rows=keep_prompt_rows,
    )
    if plan is None:
        return
    cached = [req for req in requests.values() if req.num_computed_tokens]
    pages.replay_layers = replay
    for group in groups:
        full, first_replay, later_replay = plan[group.slot]
        # The native all-gather writes the suffix on every rank. Only pages
        # intersecting the preceding window still need the owner's contents.
        history = set()
        replay_history = set()
        for req in cached:
            start = req.num_computed_tokens
            first = max(0, start - group.sliding_window + 1) // group.block_size
            stop = (start + group.block_size - 1) // group.block_size
            previous = req.block_ids[group.slot][first:stop]
            history.update(previous)
            if replay is not None and (
                batch.num_scheduled_tokens[req.req_id] <= replay.window
                or keep_prompt_rows or req.keep_prompt_rows
            ):
                replay_history.update(previous)
        history = tuple(sorted(history)) if history else None
        replay_history = tuple(sorted(replay_history)) if replay_history else None
        uploaded = _upload_page_lists(
            (full, first_replay, later_replay, history, replay_history), device
        )
        history_ids = uploaded.get(history)
        for prefix in group.prefixes:
            pages.swa_history_by_prefix[prefix] = history_ids
            pages.by_prefix[prefix] = uploaded[full]
            if replay is not None:
                ids = first_replay if prefix == replay.first_swa_prefix else later_replay
                if ids is not None:
                    pages.swa_replay_by_prefix[prefix] = uploaded[ids]
                    if prefix != replay.first_swa_prefix:
                        pages.swa_replay_history_by_prefix[prefix] = uploaded.get(replay_history)
                elif prefix == replay.first_swa_prefix:
                    if pages.complete_prompts:
                        # The full plan covers the first replay's zero-query halos.
                        pages.swa_replay_by_prefix[prefix] = uploaded[full]
                    else:
                        pages.first_swa_replay = FirstSwaReplay(group, requests, keep_prompt_rows)


class _MultimodalPCPRunnerMixin:
    @property
    def pcp_manager_cls(self):
        from .dsv41.pcp_replay import multimodal_pcp_manager_cls

        base = super().pcp_manager_cls
        if (getattr(self, 'supports_mm_inputs', False)
                or getattr(self.model_config, 'supports_multimodal_inputs', False)):
            return multimodal_pcp_manager_cls(base)
        return base


class LayerSplitPrefillRunnerMixin(_MultimodalPCPRunnerMixin):
    def _configure_prefill_comm_overlap(self, pages, scheduled_tokens):
        # All PCP ranks make the same decision from the global batch size.
        if scheduled_tokens < _MIN_COMM_OVERLAP_TOKENS or self.device.type != 'cuda':
            return
        options = self.vllm_config.additional_config or {}
        gather = options.get('hcu_dsv41_pcp_kv_allgather_overlap', True)
        if type(gather) is not bool:
            raise ValueError('hcu_dsv41_pcp_kv_allgather_overlap must be a boolean')
        if not gather:
            return
        stream = getattr(self, '_hcu_prefill_comm_stream', None)
        if stream is None:
            stream = torch.cuda.Stream(device=self.device)
            self._hcu_prefill_comm_stream = stream
        pages.kv_allgather_stream = stream

    @property
    def pcp_manager_cls(self):
        from .dsv41.pcp_replay import (
            WindowBalancedPCPManager,
            supports_balanced_replay,
        )

        if supports_balanced_replay(self.vllm_config):
            return WindowBalancedPCPManager
        return super().pcp_manager_cls

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        batch = super().prepare_inputs(scheduler_output, batch_req_state, batch_desc, num_active_loras)
        pages = active_prefill_pages()
        plan = None if pages is None else pages.first_swa_replay
        if plan is None or batch.pcp is None or not batch_req_state.is_prefilling_np.all():
            return batch

        req_ids = batch_req_state.req_ids
        computed = self.req_states.num_computed_tokens_np[batch_req_state.idx_mapping_np]
        if any(int(start) != plan.requests[rid].num_computed_tokens
               for rid, start in zip(req_ids, computed, strict=True)):
            return batch

        from vllm.v1.attention.backend import max_decode_query_len

        # Use Core's batch order and the same partitioner that just built this
        # rank's input. All ranks derive the same union without a collective.
        manager = self.pcp_manager
        lengths = batch_req_state.num_scheduled_tokens
        chunks = (manager._iter_rank_chunks(rank, lengths, batch_req_state.is_prefilling_np)
                  for rank in range(manager.pcp_world_size))
        ids = plan.page_ids(req_ids, lengths, chunks, max_decode_query_len(self.vllm_config))
        if ids is not None:
            pages.swa_replay_by_prefix[pages.replay_layers.first_swa_prefix] = _upload(ids, self.device)
        return batch

    def execute_model(self, scheduler_output, intermediate_tensors=None, *args, **kwargs):
        pages = None
        # Core passes dummy_run as a keyword. Positional optional arguments
        # are conservatively left to the normal transport path.
        real_forward = (not args and not kwargs.get('dummy_run', False)
                        and not kwargs.get('is_profile', False))
        if (real_forward
                and self.kv_cache_config is not None and self.pcp_manager is not None
                and self.block_tables is not None
                and not self.block_tables.redirect_writes_to_null_block):
            if not getattr(self, '_hcu_prefill_affinity_checked', False):
                from .dsv41.prefill_affinity import bind_runner

                bind_runner(self)
                self._hcu_prefill_affinity_checked = True
            groups = getattr(self, '_hcu_layer_split_page_groups', None)
            if groups is None:
                groups = _page_groups(self.kv_cache_config, self.block_tables.block_sizes)
                self._hcu_layer_split_page_groups = groups
            main_groups = tuple(group for group in groups if group.sliding_window is None)
            swa_groups = tuple(group for group in groups if group.sliding_window is not None)
            metadata = getattr(scheduler_output, 'kv_connector_metadata', None)
            send_only_mooncake = metadata is not None and is_layer_split_mooncake_producer(self.vllm_config)
            requests = (prefill_requests(scheduler_output, send_only_mooncake=send_only_mooncake)
                        if groups and (metadata is None or send_only_mooncake) else None)
            plan = (fresh_prefill_page_ids(scheduler_output, main_groups, requests=requests)
                    if requests is not None else None)
            if plan is not None:
                by_prefix, receive_slots = {}, {}
                main_ids = _upload_page_lists(plan.values(), self.device)
                for group in main_groups:
                    ids = main_ids[plan[group.slot]]
                    for prefix in group.prefixes:
                        by_prefix[prefix] = ids
                        receive_slots[prefix] = (group.slot, indexer_receive_slot(prefix))
                # Plans for continued chunks cover reads and allow later replay
                # layers to mirror KV written in the current forward.
                fresh = not scheduler_output.scheduled_cached_reqs.req_ids
                complete = fresh and all(
                    req.num_computed_tokens + scheduler_output.num_scheduled_tokens[req.req_id] == req.prompt_len
                    for req in requests.values())
                pages = PrefillPages(
                    by_prefix, receive_slots, complete_prompts=complete,
                    has_cached_prefix=fresh and any(req.num_computed_tokens > 0
                                                    for req in requests.values()),
                    transport_only=not fresh)
                _add_swa_pages(pages, swa_groups, scheduler_output,
                               getattr(self, 'model_state', None), self.device, requests=requests)
                self._configure_prefill_comm_overlap(
                    pages, scheduler_output.total_num_scheduled_tokens
                )
        # The native replay view is rebuilt from the same physical block
        # tables and retains a subset of the original queries. Its global
        # main/index reads use the full plan; SWA uses its narrower read extent.
        # The scope never reaches sample_tokens()/dSpark draft execution.
        with prefill_pages_scope(pages):
            result = super().execute_model(scheduler_output, intermediate_tensors, *args, **kwargs)
        if real_forward:
            connector = getattr(getattr(self, 'kv_connector', None), 'kv_connector', None)
            record = getattr(connector, 'record_l3_forward', None)
            if record is not None:
                state = self.execute_model_state
                mode = None
                if state is not None and state.attn_metadata is not None:
                    # Core uses None for a model that explicitly disables
                    # replay. A missing attribute cannot confirm the mode.
                    replay = getattr(self.model_state, 'decoder_replay_layers', _UNKNOWN_REPLAY)
                    batch = None if replay is None else getattr(replay, 'replay_batch', _UNKNOWN_REPLAY)
                    if batch is not _UNKNOWN_REPLAY:
                        mode = 'full' if batch is None else 'trimmed'
                record(scheduler_output, mode)
        return result


@cache
def layer_split_prefill_runner_cls(base):
    class LayerSplitPrefillRunner(LayerSplitPrefillRunnerMixin, base):
        pass

    return LayerSplitPrefillRunner


@cache
def _multimodal_runner_cls(base):
    class MultimodalPCPRunner(_MultimodalPCPRunnerMixin, base):
        pass

    return MultimodalPCPRunner


def wrap_profile_runner(base, config, device):
    if _matches(config):
        base = layer_split_prefill_runner_cls(base)
    elif _multimodal_pcp(config):
        base = _multimodal_runner_cls(base)
    return base(config, device)


def _needs_prefill_runner(config):
    from .dsv41.profile_worker import w4a8_profile_selected

    return _matches(config) or _multimodal_pcp(config) or w4a8_profile_selected(config)


def _create(config, device):
    from .dsv41.profile_worker import w4a8_profile_selected

    if w4a8_profile_selected(config):
        from .dsv41.w4a8_profile import W4A8PcpProfileRunner

        return wrap_profile_runner(W4A8PcpProfileRunner, config, device)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    return wrap_profile_runner(GPUModelRunner, config, device)


def install():
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

    # Compose profiling and Layer Split in one factory, leaving the Adapter
    # Worker in place for its post-load hooks and KV-cache localization.
    register_model_runner_factory('das-hcu-v41-layer-split-prefill',
                                  matches=_needs_prefill_runner, create=_create)
