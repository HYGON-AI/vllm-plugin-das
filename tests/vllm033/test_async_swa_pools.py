# SPDX-License-Identifier: Apache-2.0
"""Physical SWA pages with two in-flight PCP prefill batches."""

import pickle
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from test_dsa_cache_pools import _budget_plans, request, setup
from test_spf_port import scheduler_for_plan
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config, get_kv_cache_capacity
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from hcu_vllm_das import dsa_cache_pools as pools
from hcu_vllm_das.dsa_cache_scheduler import install_independent_pools
from hcu_vllm_das.mooncake_layer_split import CONNECTOR, MODULE


def async_groups(*, dcp_sharded=True):
    cfg, _, original = setup(replay=True)
    cfg.max_in_flight_tokens = 65536
    cfg.use_v2_model_runner = True
    cfg.model_config.original_max_model_len = cfg.model_config.max_model_len = 204800
    cfg.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    cfg.scheduler_config.max_num_batched_tokens = 32768
    cfg.scheduler_config.async_scheduling = True
    cfg.scheduler_config.enable_chunked_prefill = True
    cfg.scheduler_config.max_num_seqs = 256
    cfg.num_lookahead_tokens = 5
    cfg.kv_transfer_config = NS(kv_role='kv_producer', kv_connector=CONNECTOR,
                                kv_connector_module_path=MODULE)
    cfg.speculative_config = NS(method='dspark', num_speculative_tokens=5,
                                draft_model_config=NS(enforce_eager=True,
                                                      hf_config=NS(model_type='deepseek_v41')))
    groups = []
    for group in original.kv_cache_groups:
        specs = {
            name: replace(spec, block_size=32, dcp_sharded=dcp_sharded)
            if isinstance(spec, SlidingWindowMLASpec) else spec
            for name, spec in pools._specs(group)
        }
        groups.append(replace(group, kv_cache_spec=type(group.kv_cache_spec).from_specs(specs)))
    return cfg, groups


@pytest.mark.parametrize('dcp_sharded', [False, True])
def test_async_swa_budget_boundaries_and_rank_views(dcp_sharded):
    cfg, groups = async_groups(dcp_sharded=dcp_sharded)
    sizing = pools._sizing(cfg, groups)
    original = replace(sizing, async_swa=())
    assert sum(d - s for d, (s, _) in zip(sizing.demands, sizing.async_swa)) == 1024
    assert sizing.layout(1) == original.layout(1)
    assert sizing.layout(2) == original.layout(2)
    for bundles in (1, 2, 3, 4, 5, 6, 20, 30):
        layout = sizing.layout(bundles)
        blocks = bundles * sizing.units
        assert sizing.blocks_for_budget(layout.total_bytes) == blocks
        assert sizing.blocks_for_budget(layout.total_bytes - 1) == blocks - sizing.units
        plan = pools.materialize(cfg, groups, blocks, 0)
        assert plan.pool_blocks == layout.counts
        assert plan.pool_demands == original.demands
        assert get_kv_cache_capacity(cfg, plan)[1] == bundles
        assert plan.kv_cache_tensors[0].size == layout.total_bytes
        clone = pickle.loads(pickle.dumps(plan))
        for rank in range(8):
            view = pools.localize(cfg, clone, rank)
            assert view.pool_offsets == plan.pool_offsets
            assert view.pool_blocks == plan.pool_blocks
    assert sizing.blocks_for_budget(original.layout(20).total_bytes) > 20 * sizing.units


@pytest.mark.parametrize('fallback', ['sync', 'consumer', 'override', 'no_chunk',
                                       'automatic_length', 'runner', 'third_step', 'dcp'])
def test_other_layouts_keep_native_reservations(fallback):
    cfg, groups = async_groups()
    demands = pools._pool_demands(cfg, groups)
    if fallback == 'sync':
        cfg.scheduler_config.async_scheduling = False
    elif fallback == 'consumer':
        cfg.kv_transfer_config.kv_role = 'kv_consumer'
    elif fallback == 'override':
        cfg.cache_config.num_gpu_blocks_override = 90000
    elif fallback == 'no_chunk':
        cfg.scheduler_config.enable_chunked_prefill = False
    elif fallback == 'automatic_length':
        cfg.model_config.original_max_model_len = -1
    elif fallback == 'runner':
        cfg.use_v2_model_runner = False
    elif fallback == 'third_step':
        cfg.max_in_flight_tokens = 98304
    elif fallback == 'dcp':
        cfg.parallel_config.decode_context_parallel_size = 2
    assert not pools._shared_swa_pages(cfg, groups, demands)
    if fallback == 'consumer':
        with pytest.raises(ValueError, match='producer'):
            pools._sizing(cfg, groups)


def test_async_two_chunks_still_use_native_cap_and_distinct_pages():
    cfg, groups = async_groups()
    sizing = pools._sizing(cfg, groups)
    plan = pools.materialize(cfg, groups, 2 * sizing.units, 0)
    scheduler_plan = generate_scheduler_kv_cache_config([plan])
    manager = KVCacheManager(scheduler_plan, 204800, 64, 8,
                             max_in_flight_tokens=65536, enable_caching=False, pcp_world_size=8)
    install_independent_pools(manager, scheduler_plan)
    index = next(i for i, (_, peak) in enumerate(sizing.async_swa) if peak)
    swa = manager.coordinator.single_type_managers[index]
    assert swa.max_admission_blocks_per_request == sizing.demands[index]
    free = swa.block_pool.get_num_free_blocks()
    req = request('long', 204800)
    assert manager.allocate_slots(req, 32768, full_sequence_must_fit=True) is not None
    before = tuple(manager.get_block_ids('long')[index])
    req.num_computed_tokens = req.num_in_flight_tokens = 32768
    assert manager.allocate_slots(req, 32768) is not None
    after = tuple(manager.get_block_ids('long')[index])
    assert after[:len(before)] == before
    assert len(set(after)) == len(after) == 2048
    assert manager.allocate_slots(request('next', 32768), 32768) is not None
    assert not set(after).intersection(manager.get_block_ids('next')[index])
    assert manager.allocate_slots(request('overflow', 65536), 32768,
                                  full_sequence_must_fit=True) is None
    assert swa.block_pool.get_num_free_blocks() == free - 3072


@pytest.mark.parametrize('invalid', [None, 0, 1, 'false', 'true'])
def test_async_swa_switch_requires_boolean(invalid):
    cfg, groups = async_groups()
    cfg.additional_config['hcu_async_swa_shared_pages'] = invalid
    with pytest.raises(ValueError, match='hcu_async_swa_shared_pages'):
        pools._sizing(cfg, groups)


@pytest.mark.parametrize('shared, budget, capacity, pages, long_tokens', [
    (False, 1_400_000_000, 3, 6159, 20480),
    (True, 1_400_000_000, 4, 4398, 0),
    (True, 1_600_000_000, 4, 5221, 20480),
])
def test_async_fcfs_swa_layout_switch(monkeypatch, shared, budget, capacity, pages, long_tokens):
    monkeypatch.setenv('VLLM_HCU_DSV41_SLO_SCHEDULING', '0')
    monkeypatch.setenv('AX_TRA155_SPF', '0')
    cfg, groups = async_groups()
    cfg.scheduler_config.max_num_active_seqs = 16
    cfg.additional_config.update(hcu_async_swa_shared_pages=shared, hcu_prefill_batch_wait_ms=0)
    plan, = _budget_plans(cfg, groups, [budget])
    assert get_kv_cache_capacity(cfg, plan)[1] == capacity
    assert plan.kv_cache_tensors[0].size <= budget
    index = next(i for i, g in enumerate(groups)
                 if isinstance(next(iter(pools._specs(g)))[1], SlidingWindowMLASpec))
    assert plan.pool_blocks[index] - 1 == pages
    if not shared:
        assert not pools._sizing(cfg, groups).async_swa
        assert plan.swa_headroom_tokens == 0
        assert pools.materialize(cfg, groups, plan.num_blocks, 0).pool_blocks == plan.pool_blocks
    clone = pickle.loads(pickle.dumps(plan))
    for rank in range(8):
        view = pools.localize(cfg, clone, rank)
        assert view.pool_blocks == plan.pool_blocks
        assert view.pool_offsets == plan.pool_offsets
        assert view.kv_cache_tensors[0].size == plan.kv_cache_tensors[0].size

    # Exercise Core FCFS with local cold prompts and no RDMA peer.
    cfg.kv_transfer_config = None
    cfg.speculative_config.max_num_new_slots_for_drafting = 0
    cfg.speculative_config.num_speculative_tokens_per_batch_size = None
    cfg.speculative_config.use_eagle = lambda: False
    cfg.speculative_config.use_eagle_block_drop = lambda: False
    cfg.speculative_config.needs_eagle_block_drop = lambda: False
    engine = scheduler_for_plan(cfg, plan, asynchronous=True, replay=True)
    engine.scheduler_reserve_full_isl = True
    assert not engine._spf and not engine._prefill_batch_wait
    assert engine.max_num_active_reqs == 16 and engine.num_lookahead_tokens == 5

    def enqueue(key, size):
        req = request(key, size)
        req.max_tokens = req.sampling_params.max_tokens = 1
        engine.add_request(req)

    enqueue('first', 98304)
    previous = None
    for _ in range(3):
        batch = engine.schedule()
        assert batch.num_scheduled_tokens == {'first': 32768}
        if previous is not None:
            engine.update_from_output(previous, ModelRunnerOutput(
                req_ids=['first'], req_id_to_index={'first': 0}, sampled_token_ids=[[]]))
        previous = batch
    enqueue('short', 12288)
    enqueue('long', 98304)
    actual = engine.schedule().num_scheduled_tokens
    assert actual.get('long', 0) == long_tokens
    assert actual['short'] == 12288
    assert sum(actual.values()) == 12288 + long_tokens


def test_async_swa_tail_tracks_physical_slots_and_budget():
    cfg, groups = async_groups()
    cfg.scheduler_config.max_num_active_seqs = 16
    sizing = pools._sizing(cfg, groups)
    index = next(i for i, (_, peak) in enumerate(sizing.async_swa) if peak)
    layout = sizing.layout(4)
    assert layout.counts[index] - 1 == 4197
    assert sizing.blocks_for_budget(layout.total_bytes) == 4 * sizing.units
    assert sizing.blocks_for_budget(layout.total_bytes - 1) == 3 * sizing.units
    raised = sizing.with_compressor_slot_floor(groups, 256)
    assert raised.counts(4)[index] - 1 == 5637
    assert raised.blocks_for_budget(1_400_000_000) == 3 * sizing.units

    # Without an exclusive ring the active limit alone cannot bound
    # the number of tails still awaiting transfer.
    no_ring = [g for g in groups if not pools._is_compressor_pool(g)]
    fallback = pools._sizing(cfg, no_ring)
    index = next(i for i, (_, peak) in enumerate(fallback.async_swa) if peak)
    assert fallback.counts(4)[index] - 1 == 5637


def _prefill_manager(plan):
    scheduler_plan = generate_scheduler_kv_cache_config([plan])
    manager = KVCacheManager(scheduler_plan, 204800, 64, 8,
                             max_in_flight_tokens=65536, enable_caching=False, pcp_world_size=8)
    install_independent_pools(manager, scheduler_plan)

    def prompt(key, length):
        req = request(key, length)
        req.max_tokens = req.sampling_params.max_tokens = 1
        return req

    def submit(req, count):
        assert manager.allocate_slots(
            req, count, num_lookahead_tokens=5,
            full_sequence_must_fit=req.status == RequestStatus.WAITING,
        ) is not None
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens += count
        req.num_in_flight_tokens += count
        if req.num_computed_tokens == req.num_prompt_tokens:
            req.num_output_placeholders = 1

    return manager, prompt, submit


@pytest.mark.parametrize(('budget', 'extra_pages'), [(1_400_000_000, 201), (1_600_000_000, 1024)])
@pytest.mark.parametrize('short_tokens', [0, 2880, 2912, 4096])
def test_short_first_in_next_batch(budget, extra_pages, short_tokens):
    cfg, groups = async_groups()
    cfg.scheduler_config.max_num_active_seqs = 16
    sizing = pools._sizing(cfg, groups)
    plan, other = _budget_plans(cfg, groups, [budget, budget * 2])
    assert plan.pool_blocks == other.pool_blocks
    assert plan.num_blocks == 4 * sizing.units
    assert get_kv_cache_capacity(cfg, plan)[1] == 4
    assert plan.kv_cache_tensors[0].size <= budget
    index = next(i for i, (_, peak) in enumerate(sizing.async_swa) if peak)
    assert plan.pool_blocks[index] - sizing.counts(4)[index] == extra_pages
    assert plan.swa_headroom_tokens == extra_pages * 32
    manager, prompt, submit = _prefill_manager(plan)
    first = prompt('first', 98304)
    submit(first, 32768)
    submit(first, 32768)
    first.num_in_flight_tokens -= 32768
    submit(first, 32768)
    first.num_in_flight_tokens -= 32768
    # The previous prompt still holds its last two chunks. SPF admits
    # the short prompt before checking the new long prompt's full input.
    if short_tokens:
        submit(prompt('short', short_tokens), short_tokens)
    submit(prompt('next', 98304), 32768 - short_tokens)


@pytest.mark.parametrize('bundles', [2, 4, 30])
def test_no_growth_without_spare_bytes_or_when_already_covered(bundles):
    cfg, groups = async_groups()
    cfg.scheduler_config.max_num_active_seqs = 16
    sizing = pools._sizing(cfg, groups)
    base = sizing.layout(bundles)
    # Two bundles already hit the native cap. Thirty already cover
    # the next mixed batch. Four have no spare bytes at the boundary.
    budget = base.total_bytes if bundles == 4 else sizing.layout(bundles + 1).total_bytes - 1
    plan, = _budget_plans(cfg, groups, [budget])
    assert plan.num_blocks == bundles * sizing.units
    assert plan.swa_headroom_tokens == 0
    assert plan.pool_blocks == base.counts


def test_swa_headroom_is_shared_across_pools_and_workers():
    cfg, groups = async_groups()
    cfg.scheduler_config.max_num_active_seqs = 16
    group, spec = next((g, s) for g in groups for _, s in pools._specs(g)
                       if isinstance(s, SlidingWindowMLASpec))
    draft = {'model.layers.40.attn.swa_cache': replace(spec, block_size=64, is_draft=True)}
    groups.append(replace(group, layer_names=list(draft), is_eagle_group=True,
                          kv_cache_spec=type(group.kv_cache_spec).from_specs(draft)))
    sizing = pools._sizing(cfg, groups)
    expected = replace(sizing, swa_headroom_tokens=6432).layout(4)
    budget = expected.total_bytes
    exact, = _budget_plans(cfg, groups, [budget])
    assert exact.swa_headroom_tokens == 6432
    assert exact.pool_blocks == expected.counts
    assert exact.wire_bytes == expected.wire_bytes
    clone = pickle.loads(pickle.dumps(exact))
    for rank in range(8):
        view = pools.localize(cfg, clone, rank)
        assert view.pool_blocks == exact.pool_blocks
        assert view.pool_offsets == exact.pool_offsets
        assert view.kv_cache_tensors[0].size == budget
    for plan in _budget_plans(cfg, groups, [budget, budget - 1]):
        assert plan.num_blocks == exact.num_blocks
        assert plan.swa_headroom_tokens < 6432
        assert plan.kv_cache_tensors[0].size < budget


@pytest.mark.parametrize(('bundles', 'shorts', 'handoffs'), [
    (3, 1, 0), (4, 11, 0), (30, 11, 0), (4, 11, 3),
])
def test_mixed_final_batch_leaves_full_admission_room(bundles, shorts, handoffs):
    cfg, groups = async_groups()
    if handoffs:
        cfg.scheduler_config.max_num_active_seqs = 16
    sizing = pools._sizing(cfg, groups)
    budget = 1_400_000_000 if handoffs else sizing.layout(bundles).total_bytes
    blocks = sizing.blocks_for_budget(budget)
    plan = pools.materialize(cfg, groups, blocks, 0)
    assert plan.kv_cache_tensors[0].size <= budget
    assert get_kv_cache_capacity(cfg, plan)[1] == bundles
    manager, prompt, submit = _prefill_manager(plan)
    held = {}
    for i in range(handoffs):
        req = prompt(f'held-{i}', 1024)
        submit(req, 1024)
        req.num_in_flight_tokens = req.num_output_placeholders = 0
        req.status = RequestStatus.FINISHED_LENGTH_CAPPED
        manager.remove_skipped_blocks(req.request_id, 1024, 1024)
        held[req.request_id] = (req, tuple(map(tuple, manager.get_block_ids(req.request_id))))

    tail = 32768 - 1024 * shorts
    first = prompt('first', 65536 + tail)
    submit(first, 32768)
    submit(first, 32768)
    first.num_in_flight_tokens -= 32768
    submit(first, tail)
    for i in range(shorts):
        submit(prompt(f'short-{i}', 1024), 1024)
    # Only batch three remains in flight. None of its final outputs have
    # retired, so the long prompt and every short prompt still hold pages.
    first.num_in_flight_tokens -= 32768
    for i, (_, floor) in enumerate(sizing.async_swa):
        if floor:
            pool = manager.coordinator.single_type_managers[i].block_pool
            assert pool.get_num_free_blocks() >= sizing.demands[i]
    submit(prompt('next', 98304), 32768)
    if handoffs:
        # Three transfers, a mixed batch of twelve and the new prompt
        # together occupy all sixteen compressor slots.
        overflow = prompt('overflow', 1024)
        assert manager.allocate_slots(overflow, 1024) is None
        for rid, (_, pages) in held.items():
            assert tuple(map(tuple, manager.get_block_ids(rid))) == pages
        manager.free(held['held-0'][0])
        submit(overflow, 1024)


def test_small_pool_admits_next_long_prompt_before_final_output():
    cfg, groups = async_groups()
    sizing = pools._sizing(cfg, groups)
    plan = pools.materialize(cfg, groups, 2 * sizing.units, 0)
    scheduler_plan = generate_scheduler_kv_cache_config([plan])
    manager = KVCacheManager(scheduler_plan, 204800, 64, 8,
                             max_in_flight_tokens=65536, enable_caching=False, pcp_world_size=8)
    install_independent_pools(manager, scheduler_plan)
    index = next(i for i, (_, peak) in enumerate(sizing.async_swa) if peak)
    first, second = request('first', 65536), request('second', 65536)
    for req in (first, second):
        req.max_tokens = req.sampling_params.max_tokens = 1
    for chunk in range(2):
        assert manager.allocate_slots(first, 32768, num_lookahead_tokens=5,
                                      full_sequence_must_fit=chunk == 0) is not None
        first.status = RequestStatus.RUNNING
        first.num_computed_tokens += 32768
        first.num_in_flight_tokens += 32768
    # Only the first chunk retired. Core skips the pending final output
    # without recycling the first chunk's window during this scheduling pass.
    first.num_in_flight_tokens -= 32768
    first.num_output_placeholders = 1
    held = tuple(manager.get_block_ids('first')[index])
    assert len(held) == 2049
    assert manager.allocate_slots(second, 32768, num_lookahead_tokens=5,
                                  full_sequence_must_fit=True) is not None
    assert tuple(manager.get_block_ids('first')[index]) == held
    assert set(held).isdisjoint(manager.get_block_ids('second')[index])


def test_thirty_max_length_producer_handoffs_fit_the_sync_budget():
    cfg, groups = async_groups()
    sizing = pools._sizing(cfg, groups)
    cfg.scheduler_config.async_scheduling = False
    cfg.max_in_flight_tokens = 32768
    sync = pools._sizing(cfg, groups)
    cfg.scheduler_config.async_scheduling = True
    cfg.max_in_flight_tokens = 65536
    budget = sync.layout(30).total_bytes
    blocks = sizing.blocks_for_budget(budget)
    plan = pools.materialize(cfg, groups, blocks, 0)
    assert plan.kv_cache_tensors[0].size <= budget
    assert plan.pool_blocks == sync.layout(30).counts
    assert get_kv_cache_capacity(cfg, plan) == (6144000, 30)
    scheduler_plan = generate_scheduler_kv_cache_config([plan])
    manager = KVCacheManager(scheduler_plan, 204800, 64, 8,
                             max_in_flight_tokens=65536, enable_caching=False, pcp_world_size=8)
    install_independent_pools(manager, scheduler_plan)
    before = manager.block_pool.get_num_free_blocks()
    held = []
    for i in range(30):
        req = request(str(i), 204800)
        while req.num_computed_tokens < 204800:
            n = min(32768, 204800 - req.num_computed_tokens)
            assert manager.allocate_slots(
                req, n, full_sequence_must_fit=not req.num_computed_tokens,
                num_lookahead_tokens=5 if n < 32768 else 0,
            ) is not None
            req.num_computed_tokens += n
            # One earlier chunk retires only after the next one was submitted.
            req.num_in_flight_tokens = n
        req.num_in_flight_tokens = 0
        # Mirror the scheduler's pre-handoff recycle. Keep every main cache
        # allocation and live window pinned until all 30 transfers are ready.
        manager.remove_skipped_blocks(req.request_id, 204800, 204800)
        held.append(req)
    assert manager.allocate_slots(request('overflow', 204800), 32768,
                                  full_sequence_must_fit=True) is None
    for req in held:
        manager.free(req)
    assert manager.block_pool.get_num_free_blocks() == before
