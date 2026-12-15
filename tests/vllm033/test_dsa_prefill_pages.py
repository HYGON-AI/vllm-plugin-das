# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from hcu_vllm_das.dsa_prefill_pages import (
    FirstSwaReplay,
    PageGroup,
    PrefillRequest,
    PrefillPages,
    active_prefill_pages,
    fresh_prefill_page_ids,
    fresh_swa_prefill_page_ids,
    prefill_pages_scope,
    prefill_requests,
)


SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (*SOURCES, 24, 28, 32, 36)


def main(layer):
    return f'model.layers.{layer}.attn'


def index(layer):
    return main(layer) + '.indexer.k_cache'


def output(*requests):
    return NS(
        num_scheduled_tokens={req.req_id: req.scheduled for req in requests},
        total_num_scheduled_tokens=sum(req.scheduled for req in requests),
        scheduled_cached_reqs=NS(req_ids=[]),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        scheduled_new_reqs=list(requests),
    )


def request(rid='a', scheduled=65, blocks=(8, 2, 6)):
    return NS(req_id=rid, scheduled=scheduled, prompt_token_ids=[1] * 96,
              block_ids=([10], [9], list(blocks)), num_computed_tokens=0,
              mm_features=[], replay_start=0, sampling_params=None)


def test_fresh_prefill_unions_request_pages_at_the_scheduler_group_index():
    batch = output(request(), request('b', 64, (3, 7)), request('c', 33, (8, 9)))
    groups = (PageGroup(2, 64, 16, (main(2), index(2))),)
    assert fresh_prefill_page_ids(batch, groups) == {2: (2, 3, 8)}


@pytest.mark.parametrize('attr,value', [
    ('num_computed_tokens', -1), ('num_computed_tokens', 32), ('replay_start', 1), ('mm_features', [object()]),
    ('scheduled', 97), ('block_ids', ([1], [1], [5, 0])),
    ('block_ids', ([1], [1], [5, 16])), ('block_ids', ([1], [1], [5])),
])
def test_inexact_or_incompatible_page_plan_uses_the_native_path(attr, value):
    req = request()
    setattr(req, attr, value)
    assert fresh_prefill_page_ids(output(req), (PageGroup(2, 64, 16, (main(2),)),)) is None


@pytest.mark.parametrize('attr,value', [
    ('scheduled_cached_reqs', NS(req_ids=['cached'])),
    ('scheduled_spec_decode_tokens', {'a': [1]}),
    ('scheduled_encoder_inputs', {'a': [0]}), ('has_sync_kv_loads', True),
    ('kv_connector_metadata', object()),
])
def test_mixed_decode_prefix_transfer_and_draft_are_not_fresh_prefills(attr, value):
    batch = output(request())
    setattr(batch, attr, value)
    assert fresh_prefill_page_ids(batch, (PageGroup(2, 64, 16, (main(2),)),)) is None


@pytest.mark.parametrize("activity,expected", [
    ("empty", True),
    ("send_placeholder", True),
    ("send_pages", False),
    ("receive", False),
    ("unfinished", False),
])
def test_mooncake_page_plan_requires_no_active_transfer(activity, expected):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorMetadata,
    )

    batch = output(request())
    metadata = MooncakeConnectorMetadata()
    if activity == "send_placeholder":
        metadata.reqs_to_send["a"] = ("transfer", [])
    elif activity == "send_pages":
        metadata.reqs_to_send["a"] = ("transfer", [[8]])
    elif activity == "receive":
        metadata.reqs_to_recv["engine"]["a"] = object()
    elif activity == "unfinished":
        metadata.reqs_not_processed.add("transfer")
    batch.kv_connector_metadata = metadata
    groups = (PageGroup(2, 64, 16, (main(2),)),)
    assert (fresh_prefill_page_ids(batch, groups) is not None) is expected


@pytest.mark.parametrize("lengths,rotate", [
    ([4096, 4106], True),
    ([4096, 4106, 4116], True),
    ([4096, 4106, 4116, 4126], True),
    ([4096, 1023], False),
    ([4096, 4096, 4096, 4096, 4096], False),
])
def test_pcp4_cached_replay_rotates_only_complete_tail_windows(lengths, rotate):
    import numpy as np

    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    manager = object.__new__(WindowBalancedPCPManager)
    manager.pcp_world_size = 4
    manager.dcp_world_size = 1
    scheduled = np.array(lengths)
    prefilling = np.ones(len(lengths), dtype=bool)
    plan = PrefillPages({}, {}, complete_prompts=True, has_cached_prefix=True)
    with prefill_pages_scope(plan):
        assert bool(manager._rotate_replay(scheduled, prefilling)) is rotate
        chunks = [
            list(manager._iter_rank_chunks(rank, scheduled, prefilling))
            for rank in range(4)
        ]
    if rotate:
        for req_index, length in enumerate(lengths):
            intervals = sorted((start, start + count)
                               for rank in chunks for req, start, count in rank
                               if req == req_index)
            assert intervals[0][0] == 0 and intervals[-1][1] == length
            assert all(left[1] == right[0] for left, right in zip(intervals, intervals[1:]))
        for rank in chunks:
            kept = sum(max(0, start + count - max(start, lengths[req] - 128))
                       for req, start, count in rank)
            assert kept in (0, 128)


@pytest.mark.parametrize("request_count,rotates", [(1, False), (4, True),
                                                   (8, True), (9, False)])
def test_pcp4_cold_replay_preserves_core_chunks_and_bounds_tail(request_count, rotates):
    import numpy as np
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    manager = object.__new__(WindowBalancedPCPManager)
    manager.pcp_world_size = 4
    manager.dcp_world_size = 1
    lengths = np.full(request_count, 4096)
    prefilling = np.ones(request_count, dtype=bool)
    original = [
        list(PCPManager._iter_rank_chunks(manager, rank, lengths, prefilling))
        for rank in range(4)
    ]
    with prefill_pages_scope(PrefillPages({}, {}, complete_prompts=True)):
        assert bool(manager._rotate_replay(lengths, prefilling)) is rotates
        chunks = [
            list(manager._iter_rank_chunks(rank, lengths, prefilling))
            for rank in range(4)
        ]
    assert sorted(chunk for rank in chunks for chunk in rank) == sorted(
        chunk for rank in original for chunk in rank
    )
    if not rotates:
        assert chunks == original
    else:
        for rank in chunks:
            kept_rows = sum(max(0, start + count - max(start, lengths[req] - 128))
                            for req, start, count in rank)
            assert kept_rows <= 256


@pytest.mark.parametrize("lengths,complete_cached,rotate", [
    ([6656, 6656, 6656, 6656, 6144], False, True),
    ([13312, 13312, 6144], False, True),
    ([6656, 1024], False, True),
    ([512, 6656, 6656, 6656, 6656, 5632], False, True),
    ([5120, 6656, 6656, 6656, 6656, 1024], False, True),
    ([6656, 6656, 128], False, True),
    ([6656, 1024, 1536], False, False),
    ([6656, 112], False, False),
    ([6656, 4097], False, False),
    ([5120] * 6, True, True),
    ([5120] * 8, True, True),
    ([6656] * 4, True, True),
    ([5120] * 9, True, False),
    ([5121] * 6, True, False),
    ([5120, 4096], True, False),
])
def test_pcp8_prefill_balances_replay_with_native_chunk_boundaries(lengths, complete_cached, rotate):
    import numpy as np
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    manager = object.__new__(WindowBalancedPCPManager)
    manager.pcp_world_size = 8
    manager.dcp_world_size = 1
    scheduled = np.array(lengths)
    prefilling = np.ones(len(lengths), dtype=bool)
    native = [
        list(PCPManager._iter_rank_chunks(manager, rank, scheduled, prefilling))
        for rank in range(8)
    ]
    pages = PrefillPages({}, {}, complete_prompts=complete_cached,
                         has_cached_prefix=complete_cached, transport_only=not complete_cached)
    with prefill_pages_scope(pages):
        assert bool(manager._rotate_replay(scheduled, prefilling)) is rotate
        chunks = [
            list(manager._iter_rank_chunks(rank, scheduled, prefilling))
            for rank in range(8)
        ]
    assert sorted(chunk for rank in chunks for chunk in rank) == sorted(
        chunk for rank in native for chunk in rank
    )
    for actual, original in zip(chunks, native):
        assert sum(count for _, _, count in actual) == sum(count for _, _, count in original)
    if rotate:
        tails = [
            sum(max(0, start + count - max(start, lengths[req] - manager.window))
                for req, start, count in rank)
            for rank in chunks
        ]
        assert sum(tails) == len(lengths) * manager.window
        if min(lengths) < 16 * manager.window:
            assert max(tails) <= 2 * manager.window
        else:
            assert max(tails) == manager.window
    else:
        assert chunks == native



@pytest.mark.parametrize("length,reqs,balanced", [
    (5120, 1, False), (6656, 2, False), (10912, 2, False),
    (10928, 2, True), (13312, 1, True), (13312, 2, True),
])
def test_pcp8_token_budget_limited_cached_batches_split_each_tail(length, reqs, balanced):
    import numpy as np

    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    pcp = object.__new__(WindowBalancedPCPManager)
    pcp.pcp_world_size, pcp.dcp_world_size = 8, 1
    pcp._max_num_tokens = 32768
    lengths = np.full(reqs, length)
    prefilling = np.ones(reqs, dtype=bool)
    with prefill_pages_scope(PrefillPages({}, {}, complete_prompts=True, has_cached_prefix=True)):
        assert bool(pcp._balanced(lengths, prefilling)) == balanced
        if not balanced:
            return
        peers = [list(pcp._iter_rank_chunks(rank, lengths, prefilling)) for rank in range(8)]
    for request in range(reqs):
        intervals = sorted((start, start + count)
                           for chunks in peers for req, start, count in chunks if req == request)
        assert intervals[0][0] == 0 and intervals[-1][1] == length
        assert all(left[1] == right[0] for left, right in zip(intervals, intervals[1:]))
        for chunks in peers:
            local = [count for req, _, count in chunks if req == request]
            assert len(local) == 2 and sum(local) == length // 8
            assert local[-1] == pcp.window // 8


@pytest.mark.parametrize("global_rows,local_rows,projection_rows", [
    (256, 32, 256),
    (13440, 1680, None),
])
def test_pcp8_cached_tail_keeps_input_gemm_extent_only_when_trimmed(
    monkeypatch, global_rows, local_rows, projection_rows,
):
    import torch
    from vllm.forward_context import BatchDescriptor
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedModelState

    model = object.__new__(WindowBalancedModelState)
    context = NS(additional_kwargs={}, batch_descriptor=BatchDescriptor(num_tokens=global_rows))
    replay = NS(rows=torch.arange(local_rows), forward_context=context, num_padded=global_rows)
    model.decoder_replay_layers = NS(window=128, replay_batch=None)

    def core_prepare(self, input_batch):
        self.decoder_replay_layers.replay_batch = replay

    monkeypatch.setattr(DeepseekV41ModelState, "_prepare_replay_batch", core_prepare)
    batch = NS(_hcu_equal_replay_window=128, _hcu_cached_replay_projection_rows=256)
    model._prepare_replay_batch(batch)
    assert replay.num_padded == context.batch_descriptor.num_tokens == local_rows
    assert getattr(replay, "hcu_projection_rows", None) == projection_rows


def test_scope_cleans_up_after_a_failed_forward_and_supports_nested_calls():
    plan = PrefillPages({}, {})
    with pytest.raises(RuntimeError, match='forward failed'), prefill_pages_scope(plan):
        assert active_prefill_pages() is plan
        with prefill_pages_scope(None):
            assert active_prefill_pages() is None
        assert active_prefill_pages() is plan
        raise RuntimeError('forward failed')
    assert active_prefill_pages() is None


@pytest.mark.parametrize('alias_index,expected', [
    (True, [2, 8, 14, 20, 24, 28, 32, 36]), (False, [2, 8, 14, 20]),
])
def test_dsv41_reindex_layers_must_rebroadcast_only_if_they_clobber_main(alias_index, expected):
    groups = {main(i): (2, False) for i in SOURCES}
    groups.update({index(i): (2, not alias_index) for i in SOURCES})
    plan = PrefillPages({}, groups)
    transfers = []
    for layer in range(2, 40):
        source = max(i for i in SOURCES if i <= layer)
        if layer == source:
            plan.source_written(main(source))
        if layer in INDEX_SOURCES:
            plan.finish_transfer(index(source))
        if not plan.ready(main(source)):
            plan.finish_transfer(main(source))
            transfers.append(layer)
        assert plan.ready(main(source))
    assert transfers == expected


def test_planned_transfer_reuses_receiver_until_indexer_overwrites_or_source_rewrites(monkeypatch):
    import torch
    from hcu_vllm_das import dsa_cache_layer_split as runtime

    source, indexer, swa = main(14), index(14), main(16) + '.swa_cache'
    owners = torch.zeros(256, dtype=torch.uint8)
    receivers = torch.zeros_like(owners)
    owner = owners[:24].view(6, 4)
    reverse = receivers[:24].view(6, 4)
    device_ids = torch.tensor([1, 4], dtype=torch.int64)
    plan_owner = PrefillPages({source: device_ids, indexer: device_ids, swa: device_ids},
                              {source: (2, False), indexer: (2, False)})
    plan_receiver = PrefillPages(dict(plan_owner.by_prefix), dict(plan_owner.receive_slot_by_prefix))
    state = NS(rank_in_group=0, packets=[], cursor=0)

    def broadcast(wire, src):
        assert src == 0
        if state.rank_in_group == 0:
            state.packets.append(wire.clone())
        else:
            wire.copy_(state.packets[state.cursor])
            state.cursor += 1

    group = NS(device_group=object(), broadcast=broadcast)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(runtime, '_transport_regions', {prefix: (32, 224, 6)
                                                        for prefix in (source, indexer, swa)})
    monkeypatch.setattr(runtime, 'get_forward_context',
                        lambda: NS(attn_metadata={source: object(), indexer: object(), swa: object()}))
    monkeypatch.setattr(runtime, 'get_pcp_group', lambda: group)
    monkeypatch.setattr(runtime, '_live_block_ids', Mock(side_effect=AssertionError('read back')))
    monkeypatch.setattr(runtime.dist, 'all_reduce', Mock(side_effect=AssertionError('bitmap')))

    def run(prefix, value, num_after, rewrite=False):
        owner.fill_(value)
        for rank, cache, plan in [(0, owner, plan_owner), (1, reverse, plan_receiver)]:
            group.rank_in_group = state.rank_in_group = rank
            with prefill_pages_scope(plan):
                if rewrite:
                    plan.source_written(prefix)
                runtime.broadcast_kv_source_cache(prefix, 0, cache)
        assert len(state.packets) == state.cursor == num_after

    run(source, 12, 1)
    assert reverse[:, 0].tolist() == [0, 12, 0, 0, 12, 0]
    # Switching to a replay view doesn't rebind the globally planned pages.
    plan_owner.finish_transfer(swa)
    plan_receiver.finish_transfer(swa)
    run(source, 12, 1)
    run(indexer, 45, 2)  # The indexer uses the same scratch bytes on receivers.
    assert reverse[:, 0].tolist() == [0, 45, 0, 0, 45, 0]
    run(source, 12, 3)
    run(source, 67, 4, rewrite=True)
    assert reverse[:, 0].tolist() == [0, 67, 0, 0, 67, 0]
    run(swa, 21, 5)
    run(swa, 22, 6)
    assert reverse[:, 0].tolist() == [0, 22, 0, 0, 22, 0]


def test_schedule_plan_equals_legacy_union_with_zero_query_ranks(monkeypatch):
    import torch
    from hcu_vllm_das import dsa_cache_layer_split as runtime

    prefix, k_prefix = main(14), index(14)
    monkeypatch.setattr(runtime, '_source_block_sizes', {prefix: 64, k_prefix: 64})
    a, b = request(), request('b', 64, (3, 7, 9))
    # PCP locally compacts rows. Ranks can see different subsets (including
    # none), while the scheduler's page coordinates are global.
    selected = {name: set() for name in (prefix, k_prefix)}
    for rows in [(a,), (), (b,), (a, b), (), (b,), (), (a,)]:
        table = torch.tensor([r.block_ids[2] for r in rows]) if rows else None
        main_meta = NS(num_reqs=len(rows), block_table=table)
        index_meta = NS(block_table=table, num_decodes=0, num_prefills=len(rows),
                        num_decode_tokens=0, num_prefill_tokens=sum(r.scheduled for r in rows),
                        seq_lens=torch.tensor([r.scheduled for r in rows]))
        metadata = {prefix: main_meta, k_prefix: index_meta}
        for name, page_ids in selected.items():
            page_ids.update(runtime._live_block_ids(metadata, name, 16))
    groups = (PageGroup(2, 64, 16, (prefix, k_prefix)),)
    planned = fresh_prefill_page_ids(output(a, b), groups)
    assert selected[prefix] == selected[k_prefix] == set(planned[2])


def test_continued_prefill_plans_main_and_swa_from_full_block_tables():
    batch = output(request(scheduled=64, blocks=(8, 2, 6)))
    batch.scheduled_cached_reqs.req_ids = ['continuing']
    batch.num_scheduled_tokens['continuing'] = 47
    # The previous step stopped within the second page. Earlier keys and the
    # newly allocated third page are all supplied by the scheduler snapshot.
    batch.hcu_prefill_continuations = (
        PrefillRequest('continuing', 95, 142, ((10,), (9,), (12, 13, 14)), False),
    )
    main_group = PageGroup(2, 64, 16, (main(2), index(2)))
    swa_group = PageGroup(2, 64, 16, (main(2) + '.swa_cache',), 16)
    assert fresh_prefill_page_ids(batch, (main_group,)) == {2: (8, 12, 13, 14)}
    assert fresh_swa_prefill_page_ids(batch, (swa_group,)) == {
        2: ((8, 13, 14), None, None),
    }
    batch.num_scheduled_tokens['continuing'] = 48
    assert fresh_prefill_page_ids(batch, (main_group,)) is None


@pytest.mark.parametrize('tokens, options, enabled', [
    (16_383, {}, False),
    (16_384, {}, True),
    (16_384, {'hcu_dsv41_pcp_kv_allgather_overlap': False}, False),
])
def test_kv_allgather_overlap_requires_a_large_global_batch(
    monkeypatch, tokens, options, enabled,
):
    import torch
    from hcu_vllm_das.dsa_prefill_runner import LayerSplitPrefillRunnerMixin

    stream = object()
    monkeypatch.setattr(torch.cuda, 'Stream', lambda *, device: stream)
    runner = NS(vllm_config=NS(additional_config=options), device=torch.device('cuda'))
    pages = PrefillPages({}, {})
    LayerSplitPrefillRunnerMixin._configure_prefill_comm_overlap(runner, pages, tokens)

    assert pages.kv_allgather_stream is (stream if enabled else None)


def test_runner_scopes_plan_to_real_prefill_and_preserves_worker_arguments(monkeypatch):
    import torch
    from hcu_vllm_das import dsa_prefill_runner as runner

    marker = object()
    groups = (PageGroup(2, 64, 16, (main(2), index(2))),)
    monkeypatch.setattr(runner, '_page_groups', lambda *args: groups)

    class Core:
        device = torch.device('cpu')
        pcp_manager = object()
        kv_cache_config = object()
        block_tables = NS(block_sizes=[32, 32, 64], redirect_writes_to_null_block=False)

        def execute_model(self, batch, intermediate_tensors, **kwargs):
            assert intermediate_tensors is marker
            return active_prefill_pages()

    value = runner.layer_split_prefill_runner_cls(Core)()
    plan = value.execute_model(output(request()), marker)
    assert plan.by_prefix[main(2)] is plan.by_prefix[index(2)]
    assert plan.by_prefix[main(2)].tolist() == [2, 8]
    assert active_prefill_pages() is None
    assert value.execute_model(output(request()), marker, dummy_run=True) is None
    assert value.execute_model(output(request()), marker).received == {}


@pytest.mark.parametrize('mode,eligible', [
    ('empty', True), ('send', True), ('receive', False), ('sync_load', False),
    ('l3_load', False), ('unfinished', False), ('consumer', False),
    ('different_connector', False), ('unknown_metadata', False),
])
def test_mooncake_producer_preserves_swa_and_separate_main_receive_slot(monkeypatch, mode, eligible):
    import torch
    from hcu_vllm_das import dsa_prefill_runner as runner
    from hcu_vllm_das import mooncake_layer_split as mooncake

    main_kv, index_k = main(2), index(2)
    swa = main(2) + '.swa_cache'
    groups = (PageGroup(2, 64, 16, (main_kv, index_k)), PageGroup(2, 64, 16, (swa,), 128))
    monkeypatch.setattr(runner, '_page_groups', lambda *args: groups)

    class Core:
        device = torch.device('cpu')
        pcp_manager = object()
        kv_cache_config = object()
        block_tables = NS(block_sizes=[32, 32, 64], redirect_writes_to_null_block=False)
        model_state = NS(decoder_replay_layers=None)

        def execute_model(self, batch, intermediate_tensors):
            return active_prefill_pages()

    metadata = mooncake.core.MooncakeConnectorMetadata()
    if mode == 'send':
        metadata.reqs_to_send['completed'] = ('transfer', [[1, 2]])
    if mode == 'receive':
        metadata.reqs_to_recv['remote']['a'] = object()
    if mode == 'l3_load':
        metadata.hcu_l3_loads = {'a': object()}
    if mode == 'unfinished':
        metadata.reqs_not_processed.add('transfer')
    req = request()
    req.prompt_token_ids = req.prompt_token_ids[:req.scheduled]
    batch = output(req)
    batch.kv_connector_metadata = object() if mode == 'unknown_metadata' else metadata
    batch.has_sync_kv_loads = mode == 'sync_load'
    value = runner.layer_split_prefill_runner_cls(Core)()
    value.vllm_config = NS(kv_transfer_config=NS(
        kv_role='kv_consumer' if mode == 'consumer' else 'kv_producer',
        kv_connector='MooncakeConnector' if mode == 'different_connector' else mooncake.CONNECTOR,
        kv_connector_module_path=mooncake.MODULE,
    ))
    plan = value.execute_model(batch)
    if eligible:
        assert all(plan.by_prefix[name].tolist() == [2, 8] for name in (main_kv, index_k, swa))
        assert plan.can_fill_swa(swa, {})
        plan.finish_transfer(main_kv)
        plan.finish_transfer(index_k)
        assert plan.ready(main_kv)
    else:
        assert plan is None
    assert active_prefill_pages() is None


def swa_request(rid, length, offset, *, prompt_logprobs=False, block_size=64):
    num_pages = (length + block_size - 1) // block_size
    blocks = list(range(offset + num_pages, offset, -1))
    req = request(rid, length, blocks)
    req.prompt_token_ids = [1] * length
    if prompt_logprobs:
        req.sampling_params = NS(prompt_logprobs=0, prompt_logprob_token_ids=None)
    return req


@pytest.mark.parametrize('lengths,keep', [
    ((32768,), False), ((257,), False), ((129,), False), ((128,), False),
    ((17,), False), ((3,), False), ((257, 513, 17), False),
    ((1536, 6656, 6656, 6656, 6656, 4608), False),
    ((6656, 6656, 6656, 6656, 6144), False),
    ((129, 256, 9), True),
])
@pytest.mark.parametrize('size', [32, 64])
@pytest.mark.parametrize('pcp_size', [4, 8])
@pytest.mark.parametrize('continuation', [False, True])
def test_swa_plans_match_old_reads_across_native_pcp_partitions(
        monkeypatch, lengths, keep, size, pcp_size, continuation):
    import numpy as np
    import torch
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills
    from hcu_vllm_das import dsa_cache_layer_split as runtime
    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    window, num_blocks = 128, 4096
    name = main(2) + '.swa_cache'
    group = PageGroup(2, size, num_blocks, (name,), window)
    lengths = np.array(lengths)
    starts = [513 if continuation and i == 0 else 0 for i in range(len(lengths))]
    reqs = [swa_request(str(i), int(n) + starts[i], 600 * i,
                        prompt_logprobs=keep and i == 0, block_size=size)
            for i, n in enumerate(lengths)]
    for req, length, start in zip(reqs, lengths, starts, strict=True):
        req.scheduled = int(length)
        req.num_computed_tokens = start
    batch = output(*reqs)
    if continuation:
        req = batch.scheduled_new_reqs.pop(0)
        batch.scheduled_cached_reqs.req_ids = [req.req_id]
        batch.hcu_prefill_continuations = (PrefillRequest(
            req.req_id, req.num_computed_tokens, len(req.prompt_token_ids),
            req.block_ids, req.sampling_params is not None),)
    plans = fresh_swa_prefill_page_ids(batch, (group,), replay_window=window)[2]
    monkeypatch.setattr(runtime, '_source_block_sizes', {name: size})
    pcp = object.__new__(WindowBalancedPCPManager)
    pcp.pcp_world_size, pcp.dcp_world_size, pcp.shard_decode_requests = pcp_size, 1, True
    with prefill_pages_scope(PrefillPages({}, {}, transport_only=continuation)):
        rank_chunks = [
            list(pcp._iter_rank_chunks(rank, lengths, np.ones(len(reqs), dtype=bool)))
            for rank in range(pcp.pcp_world_size)
        ]
    for mode, planned in zip(('full', 'first', 'later'), plans):
        selected = set()
        for chunks in rank_chunks:
            segments = sorted(chunks)
            if not segments:
                continue
            ends, queries, floors, tables = [], [], [], []
            for req_idx, start, amount in segments:
                req = reqs[req_idx]
                start += req.num_computed_tokens
                end = start + amount
                cut = (req.num_computed_tokens + req.scheduled - window
                       if mode != 'full' and req.scheduled > window
                       and req.sampling_params is None else 0)
                queries.append(max(0, end - max(start, cut)))
                ends.append(end)
                floors.append(cut if mode == 'later' else 0)
                row = req.block_ids[2]
                tables.append(row + [0] * (max(len(r.block_ids[2]) for r in reqs) - len(row)))
            if not sum(queries):
                continue
            common = NS(max_query_len=max(n for _, _, n in segments), num_reqs=len(ends),
                        num_actual_tokens=sum(queries),
                        query_start_loc_cpu=torch.tensor([0, *np.cumsum(queries)]))
            ndec, npref, d_tokens, p_tokens = split_decodes_and_prefills(common, decode_threshold=6)
            # CPU equivalent of the native causal decode slots and Triton gather
            # lengths. Use the legacy extractor to determine actual physical IDs.
            rows = []
            for table, end, q, floor in zip(tables[:ndec], ends[:ndec], queries[:ndec], floors):
                for pos in range(end - q, end):
                    rows.append([table[t // size] * size + t % size
                                 for t in range(max(floor, pos - window + 1), pos + 1)])
            decode = torch.tensor([r + [-1] * (window - len(r)) for r in rows], dtype=torch.int64)
            gathers = [q + min(max(0, end - q - floor), window - 1)
                       for end, q, floor in zip(ends[ndec:], queries[ndec:], floors[ndec:])]
            meta = NS(block_size=size, block_table=torch.tensor(tables), num_prefills=npref,
                      num_decodes=ndec, num_prefill_tokens=p_tokens, num_decode_tokens=d_tokens,
                      decode_swa_indices=decode, decode_swa_lens=torch.tensor(list(map(len, rows))),
                      prefill_seq_lens=torch.tensor(ends[ndec:]), prefill_gather_lens=torch.tensor(gathers))
            selected.update(runtime._live_block_ids({name: meta}, name, num_blocks))
        if planned is None:
            assert mode == 'first' and (len(reqs) > 1 or continuation)
            requests = prefill_requests(batch)
            planned = FirstSwaReplay(group, requests, False).page_ids(
                [req.req_id for req in reqs], lengths, rank_chunks, 6)
            assert selected <= set(plans[0])
        assert set(planned) == selected


def test_packed_page_lists_preserve_ids_in_one_upload(monkeypatch):
    import torch
    from hcu_vllm_das import dsa_prefill_runner as runner

    upload = Mock(wraps=runner._upload)
    monkeypatch.setattr(runner, '_upload', upload)
    device = torch.device('cpu')
    lists = [(7, 11), None, (), (3, 7), (7, 11)]
    views = runner._upload_page_lists(lists, device)
    upload.assert_called_once_with([7, 11, 3, 7], device)
    assert {ids: view.tolist() for ids, view in views.items()} == {
        (7, 11): [7, 11], (): [], (3, 7): [3, 7]}
    assert views[(3, 7)].is_contiguous()
    assert views[(3, 7)].storage_offset() == 2
    assert views[(3, 7)].untyped_storage().data_ptr() == views[(7, 11)].untyped_storage().data_ptr()


def test_swa_plan_selects_actual_replay_context():
    import torch
    from hcu_vllm_das.dsa_prefill_runner import _add_swa_pages

    cut, later = (main(i) + '.swa_cache' for i in (20, 21))
    group = PageGroup(2, 64, 64, (cut, later), 128)
    batch = output(swa_request('a', 513, 0))
    replay_meta = {}
    layers = NS(window=128, first_swa_prefix=cut, replay_batch=None)
    state = NS(decoder_replay_layers=layers,
               vllm_config=NS(aux_output_config=NS(enable_return_routed_experts=False)))
    main_ids = torch.tensor([8])
    plan = PrefillPages({main(2): main_ids}, {main(2): (0, False)})
    _add_swa_pages(plan, (group,), batch, state, torch.device('cpu'))
    assert plan.ids(cut, replay_meta) is plan.ids(later, {})
    assert plan.ids(cut, replay_meta).numel() == 9
    layers.replay_batch = NS(forward_context=NS(attn_metadata=replay_meta))
    assert plan.ids(cut, replay_meta).tolist() == [1, 2, 3, 4, 5]
    assert plan.ids(later, replay_meta).tolist() == [1, 2, 3]
    assert plan.ids(main(2), replay_meta) is main_ids
    assert plan.ids(cut, {}).numel() == 9

    mixed = PrefillPages({}, {}, complete_prompts=True)
    _add_swa_pages(mixed, (group,), output(*batch.scheduled_new_reqs, swa_request('b', 16, 20)),
                   state, torch.device('cpu'))
    assert mixed.ids(cut, replay_meta) is mixed.ids(cut, {})
    assert mixed.ids(later, replay_meta).tolist() == [1, 2, 3, 21]


@pytest.mark.parametrize("computed_matches", [True, False])
def test_continued_swa_first_replay_is_refined_after_pcp_partition(monkeypatch, computed_matches):
    import numpy as np
    import torch

    from vllm.v1.attention import backend
    from hcu_vllm_das import dsa_prefill_runner as runner
    from hcu_vllm_das.dsv41.pcp_replay import WindowBalancedPCPManager

    cut = main(20) + '.swa_cache'
    group = PageGroup(2, 64, 8192, (cut,), 128)
    lengths = np.array([6656, 6656, 6656, 6656, 6144])
    start = 58880
    reqs = [swa_request(str(i), start + int(length), 1100 * i)
            for i, length in enumerate(lengths)]
    for req, length in zip(reqs, lengths, strict=True):
        req.num_computed_tokens = start
        req.scheduled = int(length)
    batch = output(*reqs)
    batch.scheduled_new_reqs.clear()
    batch.scheduled_cached_reqs.req_ids = [req.req_id for req in reqs]
    batch.hcu_prefill_continuations = tuple(
        PrefillRequest(req.req_id, start, len(req.prompt_token_ids), req.block_ids, False)
        for req in reqs
    )
    replay_meta = {}
    layers = NS(window=128, first_swa_prefix=cut,
                replay_batch=NS(forward_context=NS(attn_metadata=replay_meta)))
    config = NS(aux_output_config=NS(enable_return_routed_experts=False))
    state = NS(decoder_replay_layers=layers, vllm_config=config)
    plan = PrefillPages({}, {}, transport_only=True)
    device = torch.device('cpu')
    runner._add_swa_pages(plan, (group,), batch, state, device)
    assert plan.first_swa_replay is not None
    assert plan.ids(cut, replay_meta) is None

    pcp = object.__new__(WindowBalancedPCPManager)
    pcp.pcp_world_size, pcp.dcp_world_size, pcp.shard_decode_requests = 8, 1, True
    computed = np.full(len(reqs), start)
    if not computed_matches:
        computed[0] += 1
    prepared = NS(pcp=object())

    class Core:
        def prepare_inputs(self, *args):
            return prepared

    worker = runner.layer_split_prefill_runner_cls(Core)()
    worker.pcp_manager, worker.device, worker.vllm_config = pcp, device, config
    worker.req_states = NS(num_computed_tokens_np=computed)
    requests = NS(req_ids=[req.req_id for req in reqs],
                  num_scheduled_tokens=lengths, idx_mapping_np=np.arange(len(reqs)),
                  is_prefilling_np=np.ones(len(reqs), dtype=bool))
    monkeypatch.setattr(backend, 'max_decode_query_len', lambda _: 6)
    with prefill_pages_scope(plan):
        assert worker.prepare_inputs(batch, requests, None, 0) is prepared

    ids = plan.ids(cut, replay_meta)
    if computed_matches:
        assert set(ids.tolist()) < set(plan.ids(cut, {}).tolist())
    else:
        assert ids is None


def test_fresh_swa_scratch_is_valid_only_for_the_insert_and_its_reader():
    from types import SimpleNamespace
    from hcu_vllm_das.dsa_prefill_pages import PrefillPages

    cut, later = 'model.layers.20.attn.swa_cache', 'model.layers.21.attn.swa_cache'
    full_meta, replay_meta = {}, {}
    replay = SimpleNamespace(forward_context=SimpleNamespace(attn_metadata=replay_meta))
    plan = PrefillPages({cut: (1,), later: (2,)}, {},
                        swa_replay_by_prefix={cut: (1,), later: (2,)},
                        replay_layers=SimpleNamespace(first_swa_prefix=cut, replay_batch=replay),
                        complete_prompts=True)
    assert not plan.can_fill_swa(cut, full_meta)
    assert not plan.can_fill_swa(later, replay_meta)
    plan.swa_history_by_prefix[cut] = None
    plan.swa_replay_history_by_prefix[later] = None
    assert plan.can_fill_swa(cut, full_meta)
    assert not plan.can_fill_swa(cut, replay_meta)
    assert plan.can_fill_swa(later, replay_meta)
    assert not plan.can_fill_swa('unplanned.swa_cache', full_meta)
    plan.complete_prompts = False
    assert plan.can_fill_swa(cut, full_meta)
    assert plan.can_fill_swa(later, replay_meta)
    for prefix, meta in ((cut, replay_meta), (later, full_meta)):
        plan.local_swa_write = (later, replay_meta)
        assert not plan.take_local_swa(prefix, meta)
    plan.local_swa_write = (later, replay_meta)
    assert plan.take_local_swa(later, replay_meta)
    assert not plan.take_local_swa(later, replay_meta)


@pytest.mark.parametrize('count,keep', [(320, False), (64, False), (320, True)])
@pytest.mark.parametrize('continued', [False, True])
def test_prefix_hit_swa_transfers_only_missing_history(count, keep, continued):
    import torch
    from hcu_vllm_das.dsa_prefill_runner import _add_swa_pages

    cut, later = (main(i) + '.swa_cache' for i in (20, 21))
    window, start, size = 128, 513, 64
    req = swa_request('hit', start + count, 0, prompt_logprobs=keep)
    req.num_computed_tokens, req.scheduled = start, count
    ids = req.block_ids[2]
    batch = output(req)
    if continued:
        batch.scheduled_new_reqs.clear()
        batch.scheduled_cached_reqs.req_ids = [req.req_id]
        batch.hcu_prefill_continuations = (
            PrefillRequest(req.req_id, start, len(req.prompt_token_ids), req.block_ids, keep),
        )
    group = PageGroup(2, size, 64, (cut, later), window)
    assert set(fresh_prefill_page_ids(batch, (group,))[2]) == set(ids)
    # Old SWA pages may have been freed. The planner must never transfer them.
    ids[:(start-window+1)//size] = [0] * ((start-window+1)//size)
    plan = PrefillPages({}, {}, complete_prompts=not continued, transport_only=continued)
    layers = NS(window=window, first_swa_prefix=cut, replay_batch=None)
    state = NS(decoder_replay_layers=layers,
               vllm_config=NS(aux_output_config=NS(enable_return_routed_experts=False)))
    _add_swa_pages(plan, (group,), batch, state, torch.device('cpu'))
    meta = {}
    def blocks(first, stop):
        return {ids[pos // size] for pos in range(first, stop)}
    assert set(plan.ids(cut, meta).tolist()) == blocks(start-window+1, start+count)
    assert plan.can_fill_swa(cut, meta)
    assert set(plan.local_write_history(cut, meta).tolist()) == blocks(start-window+1, start)
    layers.replay_batch = NS(forward_context=NS(attn_metadata=meta))
    trimmed = count > window and not keep
    assert plan.can_fill_swa(later, meta)
    assert not plan.can_fill_swa(cut, meta)
    replay_history = plan.local_write_history(later, meta)
    if trimmed:
        assert replay_history is None
    else:
        assert set(replay_history.tolist()) == blocks(start-window+1, start)
    floor = start + count - window if trimmed else start-window+1
    assert set(plan.ids(later, meta).tolist()) == blocks(floor, start+count)


def test_mirrored_cut_is_scoped_to_the_exact_replay_metadata():
    cut = main(20) + '.swa_cache'
    later = main(21) + '.swa_cache'
    replay_meta = {}
    replay = NS(forward_context=NS(attn_metadata=replay_meta))
    plan = PrefillPages({cut: (), later: ()}, {}, complete_prompts=True,
                        replay_layers=NS(first_swa_prefix=cut, replay_batch=replay),
                        swa_history_by_prefix={cut: None})
    assert not plan.can_fill_swa(cut, replay_meta)
    plan.mirrored_cut = (cut, replay)
    assert plan.mirrored_first_replay(cut, replay_meta)
    assert plan.can_fill_swa(cut, replay_meta)
    assert not plan.mirrored_first_replay(cut, {})
    assert not plan.mirrored_first_replay(later, replay_meta)
    plan.mirrored_cut = None
    assert not plan.can_fill_swa(cut, replay_meta)


def test_empty_replay_edges_preserve_each_live_kernel_query_extent():
    from hcu_vllm_das.dsv41.prefill_workspace import trim_empty_edges

    plan = [(0, 3, 960, 1100), (3, 5, 2048, 2240), (5, 8, 1920, 2130)]
    offsets = [30, 30, 48, 48, 48, 48, 59, 59, 64]
    assert trim_empty_edges(plan, offsets) == [(1, 2, 960, 1100), (5, 8, 1920, 2130)]


def test_prepared_kv_reuses_only_same_table_and_lengths(monkeypatch):
    import torch
    from hcu_vllm_das.dsv41 import prefill_workspace as workspace

    calls = []
    def gather(out, cache, lengths, counts, table, block, offset, fnuz, maximum):
        calls.append((tuple(lengths.tolist()), counts is None))
        if counts is None:
            out[:, :maximum].fill_(len(calls))
        else:
            out[:, offset:].fill_(15)

    monkeypatch.setattr(workspace.rocm, 'dequantize_and_gather_k_cache', gather)
    table = torch.tensor([[1, 2]], dtype=torch.int32)
    cache = torch.empty(1)
    source = workspace._Source('layer', cache, {})
    output = torch.zeros(1, 18, 512, dtype=torch.bfloat16)

    def read(length, current_table):
        state = workspace._ChunkReads(source, (length,), 1)
        state.chunks = [(0, 1, length, 18)]
        token = workspace._scope.set(state)
        try:
            seq = torch.tensor([length], dtype=torch.int32)
            workspace._gather(output, cache, seq, None, current_table, 8, 0, False, length)
            workspace._gather(output, cache, seq, seq, current_table, 8, length)
            return state.buffer
        finally:
            workspace._scope.reset(token)

    first = read(16, table)
    assert read(16, table) is first
    assert torch.all(first[:, :16] == 1) and torch.all(first[:, 16:] == 15)
    assert read(16, table.clone()) is not first
    assert read(8, table) is not first
    assert sum(compressed for _, compressed in calls) == 3
    assert not output.any()



def test_mixed_swa_replay_broadcasts_only_history_of_the_untrimmed_request():
    import torch
    from hcu_vllm_das.dsa_prefill_runner import _add_swa_pages

    cut, later = (main(i) + '.swa_cache' for i in (20, 21))
    start, window, size = 513, 128, 64
    long = swa_request('long', start + 320, 0)
    short = swa_request('short', start + 64, 32)
    for req, count in ((long, 320), (short, 64)):
        req.num_computed_tokens, req.scheduled = start, count
    batch = output(long, short)
    batch.scheduled_new_reqs.clear()
    batch.scheduled_cached_reqs.req_ids = [long.req_id, short.req_id]
    batch.hcu_prefill_continuations = tuple(
        PrefillRequest(req.req_id, start, len(req.prompt_token_ids), req.block_ids, False)
        for req in (long, short)
    )
    layers = NS(window=window, first_swa_prefix=cut, replay_batch=None)
    state = NS(decoder_replay_layers=layers,
               vllm_config=NS(aux_output_config=NS(enable_return_routed_experts=False)))
    pages = PrefillPages({}, {}, transport_only=True)
    group = PageGroup(2, size, 128, (cut, later), window)
    _add_swa_pages(pages, (group,), batch, state, torch.device('cpu'))
    full_meta, replay_meta = {}, {}
    layers.replay_batch = NS(forward_context=NS(attn_metadata=replay_meta))
    first, stop = (start - window + 1) // size, (start + size - 1) // size
    expected = set(short.block_ids[2][first:stop])
    assert pages.can_fill_swa(later, replay_meta)
    assert set(pages.local_write_history(later, replay_meta).tolist()) == expected
    assert set(pages.local_write_history(later, full_meta).tolist()) == (
        expected | set(long.block_ids[2][first:stop])
    )


def test_prepared_kv_rebuilds_after_its_receive_slot_changes(monkeypatch):
    import torch
    from hcu_vllm_das.dsv41 import prefill_workspace as workspace

    prefix, other, swa = main(2), main(3), main(2) + '.swa_cache'
    pages = PrefillPages({}, {prefix: (0, False), other: (0, False), swa: (1, False)},
                         transport_only=True)
    layer = NS(compressed_cache_prefix=prefix, _use_aiter_sparse_mla=False,
               is_kv_source=False, compress_ratio=4)
    metadata = {}
    swa_metadata = NS(num_prefill_tokens=1, num_decodes=0,
                      prefill_seq_lens_cpu=torch.tensor([1]),
                      query_start_loc_cpu=torch.tensor([0, 1]))
    compressed = torch.ones(1)
    observed = []

    def native(_layer, _q, _positions, source, *_args):
        prepared = workspace._scope.get().source
        observed.append(prepared.buffers.setdefault('test', source.clone()).item())

    def read():
        return workspace.try_prepared_prefill(
            layer, None, None, compressed, None, None, metadata, swa_metadata, None,
        )

    monkeypatch.setattr(workspace, '_native_reader', lambda: native)
    monkeypatch.setattr(workspace, 'get_forward_context', lambda: NS(attn_metadata=metadata))
    with prefill_pages_scope(pages):
        assert not read()
        pages.finish_transfer(prefix)
        assert read()
        original = pages.prepared_kv_source
        pages.finish_transfer(swa)
        assert read() and pages.prepared_kv_source is original

        pages.source_written(prefix)
        compressed.fill_(2)
        assert not read()
        pages.finish_transfer(prefix)
        assert read() and pages.prepared_kv_source is not original

        pages.finish_transfer(other)
        compressed.fill_(3)
        assert not read()
        pages.finish_transfer(prefix)
        assert read()

    assert observed == [1, 1, 2, 3]
