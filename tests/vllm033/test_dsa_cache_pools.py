"""Independent pool regression against the installed Core, with GPU hidden."""
import copy
import pickle
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from hcu_vllm_das import dsa_cache_pools as pools
from hcu_vllm_das import dsa_cache_layout as placement
from hcu_vllm_das import dsa_cache_layer_split as runtime
from hcu_vllm_das.dsa_cache_scheduler import install_independent_pools
from test_swa_cache_layer_split import config, real_groups
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity, generate_scheduler_kv_cache_config
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import utils
from vllm.v1.request import Request
from vllm.sampling_params import SamplingParams


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(runtime, '_transport_regions', {})


def setup(replay=False, budget=256 * 1024**2):
    cfg = config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    cfg.model_config.max_model_len = 16384
    cfg.model_config.original_max_model_len = 65536
    cfg.num_prefill_lookahead_tokens = 0
    cfg.max_in_flight_tokens = 16384
    cfg.cache_config.swa_bounded_replay = replay
    gs = real_groups()
    if replay:
        gs = [replace(g, kv_cache_spec=replace(g.kv_cache_spec,
            kv_cache_specs={n: replace(s, bounded_replay=True) if n.endswith('.swa_cache') else s
                            for n, s in placement._specs(g)})) for g in gs]
    merged = pools.merge_swa_groups(gs)
    plan = pools.materialize(cfg, merged, budget // pools.unit_cost(cfg, merged), 0)
    return cfg, gs, plan


@pytest.mark.parametrize('replay', [False, True])
def test_real_schema_budget_capacity_and_serialization(replay):
    cfg, original, plan = setup(replay)
    assert len(original) == 9 and len(plan.kv_cache_groups) == 3
    assert {n: s for g in original for n, s in placement._specs(g)} == {
        n: s for g in plan.kv_cache_groups for n, s in placement._specs(g)}
    budget = 256 * 1024**2
    assert plan.kv_cache_tensors[0].size <= budget
    native = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        cfg, original, budget // 116928)
    assert native.needs_kv_cache_zeroing
    assert not plan.needs_kv_cache_zeroing
    assert not generate_scheduler_kv_cache_config([plan]).needs_kv_cache_zeroing
    assert get_kv_cache_capacity(cfg, plan)[0] > get_kv_cache_capacity(cfg, native)[0]
    for clone in (copy.deepcopy(plan), pickle.loads(pickle.dumps(plan)), replace(plan)):
        assert clone.pool_blocks == plan.pool_blocks
        assert clone.num_blocks_of(clone.kv_cache_tensors[0]) == plan.pool_blocks[0]
    again = pools.materialize(cfg, plan.kv_cache_groups, plan.num_blocks, 7)
    assert again.num_blocks == plan.num_blocks
    assert again.pool_offsets == plan.pool_offsets
    assert again.pool_blocks == plan.pool_blocks
    with pytest.raises(ValueError, match='one maximum-length'):
        pools.materialize(cfg, plan.kv_cache_groups, sum(plan.pool_demands) - 1, 0)


@pytest.mark.parametrize('rank', range(8))
def test_native_views_isolate_groups_and_persistent_owners(rank):
    cfg, _, plan = setup(budget=80 * 1024**2)
    local = pools.localize(cfg, plan, rank)
    with patch.object(utils.current_platform, 'is_rocm', return_value=False):
        views = utils.allocate_kv_cache(local, torch.device('cpu'), KVCacheLayout.BLHNC)
    names = [next(iter(g.layer_names)) for g in local.kv_cache_groups]
    for i, name in enumerate(names):
        views[name][1].fill_(i + 1)
    for i, name in enumerate(names):
        assert (views[name][1] == i + 1).all()
    owned = [n for n in views if placement._owner(n, (2, 8, 14, 20), 8) in (rank, None)]
    for n in owned:
        views[n][1].fill_(17)
    for n in views:
        if n not in owned:
            views[n][1].fill_(91)
    assert all((views[n][1] == 17).all() for n in owned)
    for n, view in views.items():
        assert view.shape[0] == local.pool_blocks[local.layer_pool[n]]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('width', [4, 8])
def test_indexer_receive_cannot_clobber_main_with_a_shared_logical_pool(width):
    cfg, _, plan = setup()
    cfg.parallel_config.prefill_context_parallel_size = width
    groups = plan.kv_cache_groups
    offsets, pitches, costs, _ = pools.pool_geometry(cfg, groups)
    shared_pool_ranks = set()
    for rank in range(width):
        for group_id, group in enumerate(groups):
            remote = [name for name in group.layer_names if placement._owner(
                name, (2, 8, 14, 20), width) not in (rank, None)]
            main = [name for name in remote if not pools.indexer_receive_slot(name)]
            index = [name for name in remote if pools.indexer_receive_slot(name)]
            if main and index:
                shared_pool_ranks.add(rank)
                assert len({offsets[rank][name] for name in main}) == 1
                assert len({offsets[rank][name] for name in index}) == 1
                assert max(offsets[rank][name] + pitches[name] for name in main) <= offsets[rank][index[0]]
                assert max(offsets[rank][name] + pitches[name] for name in index) <= costs[group_id]
    assert shared_pool_ranks == set(range(width))


def manager_for(plan, caching=False, pcp=1):
    scheduler_plan = generate_scheduler_kv_cache_config([plan])
    manager = KVCacheManager(scheduler_plan, 16384, 64, 8,
        max_in_flight_tokens=16384, enable_caching=caching, pcp_world_size=pcp)
    install_independent_pools(manager, scheduler_plan)
    return manager


def request(name, length):
    return Request(request_id=name, prompt_token_ids=[1] * length,
                   sampling_params=SamplingParams(max_tokens=16), pooling_params=None)


def test_real_manager_atomic_exhaustion_and_deferred_free():
    _, _, plan = setup()
    manager = manager_for(plan)
    initial = manager.block_pool.get_num_free_blocks()
    req = request('a', 4096)
    assert manager.allocate_slots(req, 4096) is not None
    assert manager.usage > 0
    # Empty the state pool while the other pools still have space.
    state_pool = manager.coordinator.single_type_managers[-1].block_pool
    held = state_pool.get_new_blocks(state_pool.get_num_free_blocks())
    before = [p.get_num_free_blocks() for p in manager.block_pool.pools]
    assert manager.allocate_slots(request('b', 128), 128) is None
    assert before == [p.get_num_free_blocks() for p in manager.block_pool.pools]
    state_pool.free_blocks(held)
    blocks = manager.coordinator.pop_blocks_for_free('a')
    manager.block_pool.free_blocks(reversed(blocks))
    assert manager.block_pool.get_num_free_blocks() == initial
    assert manager.usage == 0


@pytest.mark.parametrize('active_limit, slots', [(None, 64), (16, 16)])
def test_w4a8_short_requests_fill_batch_when_only_two_full_contexts_fit(active_limit, slots):
    cfg, _, plan = setup()
    cfg.model_config.max_model_len = 1048576
    cfg.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    cfg.scheduler_config.max_num_seqs = 64
    cfg.scheduler_config.max_num_active_seqs = active_limit
    groups = plan.kv_cache_groups
    demand = sum(pools.pool_geometry(cfg, groups)[3])
    plan = pools.materialize(cfg, groups, 2 * demand, 0)
    assert plan.pool_blocks[-1] == slots + 1
    assert plan.kv_cache_tensors[0].size <= plan.num_blocks * pools.unit_cost(cfg, groups)
    assert get_kv_cache_capacity(cfg, plan)[1] == 2
    planned, = _budget_plans(cfg, groups, [plan.kv_cache_tensors[0].size])
    assert planned.pool_blocks == plan.pool_blocks
    assert planned.compressor_slot_floor is None
    manager = manager_for(plan, pcp=8)
    for index in range(8):
        req = request(f'short-{index}', 4096)
        assert manager.allocate_slots(req, 4096) is not None


def test_pcp8_swa_pool_admits_all_lookahead_slots_for_full_cold_batch():
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec

    cfg, _, old = setup(replay=True)
    cfg.max_in_flight_tokens = 32768
    cfg.model_config.max_model_len = 1048576
    cfg.scheduler_config.max_num_seqs = 256
    cfg.scheduler_config.max_num_batched_tokens = 32768
    cfg.num_lookahead_tokens = 5
    groups = []
    for group in old.kv_cache_groups:
        specs = {
            name: replace(spec, block_size=32, dcp_sharded=False)
            if isinstance(spec, SlidingWindowMLASpec) else spec
            for name, spec in placement._specs(group)
        }
        groups.append(replace(group, kv_cache_spec=type(group.kv_cache_spec).from_specs(specs)))
    demand = sum(pools.pool_geometry(cfg, groups)[3])
    legacy = pools.materialize(cfg, groups, demand, 0)
    cfg.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    cfg.speculative_config = NS(
        method='dspark', num_speculative_tokens=5,
        draft_model_config=NS(enforce_eager=True, hf_config=NS(model_type='deepseek_v41')),
    )
    cost = pools.unit_cost(cfg, groups)
    plan = pools.materialize(cfg, groups, demand, 0)
    assert plan.pool_demands == legacy.pool_demands
    assert plan.kv_cache_tensors[0].size <= demand * cost
    assert get_kv_cache_capacity(cfg, plan)[1] == 1
    def build_manager(case):
        scheduler_plan = generate_scheduler_kv_cache_config([case])
        manager = KVCacheManager(
            scheduler_plan, 1048576, 64, 8,
            max_in_flight_tokens=32768, enable_caching=False, pcp_world_size=8,
        )
        install_independent_pools(manager, scheduler_plan)
        return manager

    for case, expected in ((legacy, 7), (plan, 8)):
        manager = build_manager(case)
        admitted = [
            manager.allocate_slots(request(f'cold-{index}', 4096), 4096, num_lookahead_tokens=5)
            for index in range(8)
        ]
        assert sum(slots is not None for slots in admitted) == expected

    for case in (legacy, plan):
        manager = build_manager(case)
        for index in range(6):
            admitted = manager.allocate_slots(
                request(f'cached-{index}', 51200), 5120,
                num_external_computed_tokens=46080, num_lookahead_tokens=5,
            )
            assert admitted is not None
        admitted = manager.allocate_slots(
            request('partial', 51200), 2048,
            num_external_computed_tokens=46080, num_lookahead_tokens=5,
        )
        assert admitted is None


@pytest.mark.parametrize('active_limit, slots', [(None, 32), (8, 8)])
def test_compressor_slots_admit_short_requests_beyond_full_context_capacity(
        active_limit, slots):
    cfg, _, original = setup()
    cfg.scheduler_config.max_num_active_seqs = active_limit
    groups = original.kv_cache_groups
    units = sum(original.pool_demands)
    # Use the budget for exactly one full-context reservation bundle.
    budget = units * pools.unit_cost(cfg, groups)
    plan = pools.materialize(cfg, groups, units, 0)
    assert plan.kv_cache_tensors[0].size <= budget
    assert plan.pool_blocks[-1] == slots + 1  # includes the null page
    assert pools.materialize(cfg, groups, units * 40, 0).pool_blocks[-1] == 41
    manager = manager_for(plan)
    admitted = [request(f'short-{i}', 32) for i in range(slots)]
    for req in admitted:
        assert manager.allocate_slots(req, 32, full_sequence_must_fit=True) is not None
    extra = request('extra', 32)
    assert manager.allocate_slots(extra, 32, full_sequence_must_fit=True) is None
    manager.free(admitted.pop())
    assert manager.allocate_slots(extra, 32, full_sequence_must_fit=True) is not None
    for req in [*admitted, extra]:
        manager.free(req)
    assert manager.usage == 0


def test_reported_capacity_is_backed_by_native_admission():
    cfg, _, plan = setup()
    manager = manager_for(plan)
    tokens, concurrent = get_kv_cache_capacity(cfg, plan)
    assert concurrent == int(concurrent)
    admitted = []
    for i in range(int(concurrent)):
        req = request(f'full-{i}', 16384)
        assert manager.allocate_slots(req, 16384, full_sequence_must_fit=True) is not None
        admitted.append(req)
    assert manager.take_new_block_ids() == []
    assert manager.take_kv_cache_block_copies() == ([], [])
    assert tokens == sum(req.num_tokens for req in admitted)
    assert manager.allocate_slots(request('overflow', 16384), 16384) is None
    for req in admitted:
        manager.free(req)
    assert manager.usage == 0


@pytest.mark.parametrize('replay', [False, True])
def test_chunked_request_recycling_and_reuse(replay):
    _, _, plan = setup(replay)
    manager = manager_for(plan)
    initial = manager.block_pool.get_num_free_blocks()
    req = request('chunks', 12288)
    for end in range(1024, 12289, 1024):
        assert manager.allocate_slots(req, 1024) is not None
        req.num_computed_tokens = end
        manager.coordinator.new_step_starts()
    manager.free(req)
    assert manager.block_pool.get_num_free_blocks() == initial
    req2 = request('reuse', 128)
    assert manager.allocate_slots(req2, 128) is not None
    manager.free(req2)
    assert manager.block_pool.get_num_free_blocks() == initial


def test_builder_selects_sync_async_and_leaves_off_unchanged(monkeypatch):
    cfg, _, _ = setup()
    for asynchronous in (False, True):
        cfg.scheduler_config.scheduler_cls = None
        cfg.scheduler_config.async_scheduling = asynchronous
        assert placement.builder_for_config(cfg).endswith('IndependentDSACacheBuilder')
        assert cfg.scheduler_config.scheduler_cls.endswith(
            'IndependentAsyncScheduler' if asynchronous else 'IndependentScheduler')
    cfg.scheduler_config.scheduler_cls = 'foreign.Scheduler'
    with pytest.raises(ValueError, match='foreign scheduler'):
        placement.builder_for_config(cfg)
    cfg.additional_config = {}
    assert placement.builder_for_config(cfg) is None
    assert cfg.scheduler_config.scheduler_cls == 'foreign.Scheduler'


def scheduler_for(asynchronous, replay, caching=False):
    from vllm.config import CacheConfig, SchedulerConfig, ObservabilityConfig
    from hcu_vllm_das.dsa_cache_scheduler import IndependentScheduler, IndependentAsyncScheduler
    cfg, _, plan = setup(replay)
    cfg.scheduler_config = SchedulerConfig(max_num_seqs=32, max_num_batched_tokens=8192,
                                          max_model_len=16384, is_encoder_decoder=False,
                                          async_scheduling=asynchronous)
    cfg.cache_config = CacheConfig(block_size=64, enable_prefix_caching=caching,
                                  swa_bounded_replay=replay)
    cfg.cache_config.num_gpu_blocks = plan.num_blocks
    cfg.observability_config = ObservabilityConfig()
    cfg.parallel_config.data_parallel_index = 0
    cfg.model_config.uses_mrope = False
    cfg.model_config.is_encoder_decoder = False
    cfg.model_config.runner_type = 'generate'
    cfg.model_config.is_diffusion = False
    cfg.model_config.supports_multimodal_inputs = False
    cfg.model_config.return_sampling_mask = False
    cfg.lora_config = cfg.kv_events_config = cfg.ec_transfer_config = None
    cfg.is_mm_encoder_only = False
    cfg.ec_manager_config = NS(get_encoder_cache_manager_obj=lambda: None)
    cfg.aux_output_config = NS(enabled=False)
    cfg.num_speculative_tokens = cfg.num_lookahead_tokens = cfg.num_hash_lookahead_tokens = 0
    cfg.use_v2_model_runner = True
    cfg.max_concurrent_batches = 2 if asynchronous else 1
    cls = IndependentAsyncScheduler if asynchronous else IndependentScheduler
    scheduler = cls(cfg, generate_scheduler_kv_cache_config([plan]), NS(), 64, 8)
    return scheduler


@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('replay', [False, True])
def test_native_scheduler_constructor_and_first_request(asynchronous, replay):
    scheduler = scheduler_for(asynchronous, replay)
    assert len(scheduler.kv_cache_manager.block_pool.pools) == 3
    assert scheduler.prefix_replay_tokens == (128 if replay else 0)
    req = request('scheduler', 128)
    scheduler.add_request(req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[req.request_id] == 128
    assert not output.new_block_ids_to_zero and not output.kv_cache_block_copies


@pytest.mark.parametrize('asynchronous', [False, True])
def test_native_scheduler_rewinds_swa_after_main_prefix_hit(asynchronous):
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.utils.hashing import sha256
    init_none_hash(sha256)
    hasher = get_request_block_hasher(8, sha256)
    scheduler = scheduler_for(asynchronous, True, caching=True)
    manager = scheduler.kv_cache_manager
    seed = request('seed', 512)
    seed.block_hashes = hasher(seed)
    assert manager.allocate_slots(seed, 512) is not None
    manager.free(seed)
    req = request('replay-hit', 512)
    req.block_hashes = hasher(req)
    _, hit_tokens, _ = manager.get_computed_blocks(req)
    assert hit_tokens == 448
    scheduler.add_request(req)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[req.request_id] == 512 - hit_tokens + 128


@pytest.mark.parametrize('load_failed', [True, False], ids=['failed', 'succeeded'])
def test_async_l3_pages_publish_only_after_successful_load(load_failed):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hasher = get_request_block_hasher(8, sha256)
    scheduler = scheduler_for(False, True, caching=True)
    manager = scheduler.kv_cache_manager
    scheduler.recompute_kv_load_failures = True
    scheduler.connector = NS(
        update_connector_output=lambda _: None,
        get_loaded_kv_cache_group_ids=lambda _: scheduler.prefix_replay_group_ids,
    )
    initial_free = manager.block_pool.get_num_free_blocks()

    req = request('l3-restore', 513)
    probe = request('same-prefix', 513)
    req.block_hashes = hasher(req)
    probe.block_hashes = hasher(probe)
    scheduler.requests[req.request_id] = req

    # The scheduler uses this allocation mode for an asynchronous L3 hit.
    assert manager.allocate_slots(
        req, 0, num_external_computed_tokens=512, delay_cache_blocks=True,
    ) is not None
    req.num_computed_tokens = 512
    req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    assert manager.block_pool.get_num_free_blocks() < initial_free
    assert not scheduler._handle_blocked_waiting_request(req)
    assert manager.get_computed_blocks(probe)[1] == 0

    # Model the aggregate acknowledgment when any worker's L3 read failed.
    output = KVConnectorOutput(
        finished_recving={req.request_id},
        failed_recving={req.request_id} if load_failed else set(),
    )
    assert not scheduler._handle_failed_recving(output.failed_recving)
    scheduler._update_from_kv_xfer_finished(output)
    assert scheduler._handle_blocked_waiting_request(req)
    if load_failed:
        assert req.num_computed_tokens == 0
        assert manager.block_pool.get_num_free_blocks() == initial_free
        assert manager.get_computed_blocks(probe)[1] == 0
    else:
        assert req.num_computed_tokens == 512
        assert manager.get_computed_blocks(probe)[1] == 512


@pytest.mark.parametrize('prompt_len', [512, 513], ids=['same-prompt', 'one-new-token'])
@pytest.mark.parametrize('local_tokens', [0, 448], ids=['cold-gpu', 'mixed-local-and-l3'])
def test_l3_restores_bounded_replay_window_before_native_scheduler_resumes(local_tokens, prompt_len):
    from hcu_vllm_das.dsv41.mooncake_l3 import PrefixLayout, SchedulerStore
    from hcu_vllm_das.mooncake_layer_split import HcuLayerSplitMooncakeConnector
    from test_dsv41_mooncake_l3 import MemoryStore, record_prefill
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hasher = get_request_block_hasher(8, sha256)
    scheduler = scheduler_for(False, True, caching=True)
    manager = scheduler.kv_cache_manager
    plan = scheduler.kv_cache_config
    layout = PrefixLayout.from_cache_config('bounded-replay', plan, (2, 8, 14, 20), 8)
    store = MemoryStore()
    l3 = SchedulerStore(layout, 8, store)
    (swa_group,) = scheduler.prefix_replay_group_ids
    assert swa_group not in plan.prefix_cacheable_group_ids

    seed = request('store-seed', 512)
    seed.block_hashes = hasher(seed)
    assert manager.allocate_slots(seed, 512) is not None
    seed.num_computed_tokens = 512
    record_prefill(l3, seed.request_id, 512)
    assert l3.save_finished(seed, manager.get_blocks(seed.request_id).get_block_ids(), False)
    pages = l3.saves[seed.request_id].for_replay_mode('full').pages
    store.objects = {page.key: [] for page in pages}
    manager.free(seed)
    assert manager.reset_prefix_cache()
    if local_tokens:
        local = request('local-seed', local_tokens)
        local.block_hashes = hasher(local)
        assert manager.allocate_slots(local, local_tokens) is not None
        manager.free(local)

    req = request('restore', prompt_len)
    req.block_hashes = hasher(req)
    assert manager.get_computed_blocks(req)[1] == local_tokens
    # Even a short L3 extension must restore SWA pages before the local
    # boundary, since bounded replay does not cache those pages on the GPU.
    missing = next(page for page in pages if page.component.group_id == swa_group)
    del store.objects[missing.key]
    assert missing.index * missing.component.block_size == 384
    assert l3.lookup(req, local_tokens) == (0, False)
    store.objects[missing.key] = []

    connector = HcuLayerSplitMooncakeConnector.__new__(HcuLayerSplitMooncakeConnector)
    connector._l3_layout = layout
    connector.get_num_new_matched_tokens = l3.lookup
    connector.update_state_after_alloc = l3.load_after_alloc
    connector.build_connector_meta = l3.record_scheduled_forward
    connector.update_connector_output = l3.update_load_results
    connector.on_new_request = lambda _: None
    scheduler.connector = connector
    scheduler.add_request(req)
    output = scheduler.schedule()
    assert layout.has_compressor_state
    if prompt_len == 512:
        # The stored prompt cannot be resumed at 511 without CR2's open row.
        assert not l3.loads
        (scheduled,) = output.scheduled_new_reqs
        assert scheduled.num_computed_tokens == (320 if local_tokens else 0)
        assert output.num_scheduled_tokens[req.request_id] == 512 - scheduled.num_computed_tokens
        return
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == prompt_len - 1
    job = l3.loads[req.request_id]
    assert {page.index for page in job.pages if page.component.group_id == swa_group} == {12, 13, 14, 15}
    assert all(job.block_ids[swa_group][index] > 0 for index in (12, 13, 14, 15))
    scheduler._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={req.request_id}))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[req.request_id] == 1
    assert req.replay_start == 0
    assert l3.last_forward[req.request_id] == (512, 513)


def test_prefix_cache_hit_uses_each_pool_and_reset():
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.utils.hashing import sha256
    init_none_hash(sha256)
    _, _, plan = setup(replay=True)
    manager = manager_for(plan, caching=True)
    hasher = get_request_block_hasher(8, sha256)
    req = request('prefix', 512)
    req.block_hashes = hasher(req)
    assert manager.allocate_slots(req, 512) is not None
    manager.free(req)
    other = request('prefix2', 512)
    other.block_hashes = hasher(other)
    hit, tokens, *_ = manager.get_computed_blocks(other)
    assert tokens > 0
    assert manager.allocate_slots(other, 512 - tokens, num_new_computed_tokens=tokens,
                                  new_computed_blocks=hit) is not None
    manager.free(other)
    assert manager.reset_prefix_cache()
    assert manager.get_computed_blocks(request('cold', 512))[1] == 0


def test_independent_pools_gloo_transport_preserves_other_pools(tmp_path):
    import torch.multiprocessing as mp
    from test_swa_cache_layer_split import _swa_peer
    mp.spawn(_swa_peer, args=((tmp_path / 'independent_gloo').as_uri(), True),
             nprocs=2, join=True)


@pytest.fixture
def exact_core_planner(monkeypatch):
    from hcu_vllm_das import dsa_cache_planning as pool_planning
    from vllm.v1.core import kv_cache_planning as planning
    from vllm.v1.engine import core

    native = pool_planning._native_plan
    monkeypatch.setattr(planning, 'get_kv_cache_configs', native)
    monkeypatch.setattr(core, 'get_kv_cache_configs', native)
    pool_planning.install_budget_planner()
    assert core.get_kv_cache_configs is planning.get_kv_cache_configs is pool_planning._plan
    return core.get_kv_cache_configs


@pytest.mark.parametrize('override', [None, 1540])
def test_core_planning_cross_rank_minimum_and_override(override, exact_core_planner):
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups
    cfg, _, plan = setup()
    cfg.cache_config.num_gpu_blocks_override = override
    groups = plan.kv_cache_groups
    specs = {n: s for g in groups for n, s in placement._specs(g)}
    budgets = [256 * 1024**2 + i * 1024**2 for i in range(8)]
    with patch('vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder',
               return_value=pools.IndependentDSACacheBuilder()):
        groups = get_global_kv_cache_groups(cfg, [specs] * 8)
        assert len(groups) == 3
        plans = exact_core_planner(cfg, [specs] * 8, budgets, groups)
    assert len({p.num_blocks for p in plans}) == 1
    assert len({p.pool_blocks for p in plans}) == 1
    for p, budget in zip(plans, budgets):
        limit = budget if override is None else override * pools.unit_cost(cfg, groups)
        assert p.kv_cache_tensors[0].size <= limit
        if override is not None:
            assert p.num_blocks == override // sum(p.pool_demands) * sum(p.pool_demands)
            assert p.compressor_slot_floor is None


def test_compressor_reserve_is_charged_once_against_the_pcp8_budget(exact_core_planner):
    cfg, _, plan = setup()
    groups = plan.kv_cache_groups
    specs = {n: s for g in groups for n, s in placement._specs(g)}
    budget = 4 * 1024**3
    units = sum(plan.pool_demands)
    assert pools.materialize(cfg, groups, 55 * units, 0).kv_cache_tensors[0].size == 4215717888
    budgets = [budget + rank * 1024**2 for rank in range(8)]
    with patch('vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder',
               return_value=pools.IndependentDSACacheBuilder()):
        plans = exact_core_planner(cfg, [specs] * 8, budgets, groups)
    assert {result.num_blocks for result in plans} == {56 * units}
    assert all(result.kv_cache_tensors[0].size <= budget for result in plans)
    assert pools.materialize(cfg, groups, 57 * units, 0).kv_cache_tensors[0].size > budget


@pytest.mark.parametrize(('active_limit', 'affordable_slots', 'expected_slots'), [
    (None, 32, 32),
    (None, 48, 48),
    (None, 128, 128),
    (48, 128, 48),
])
def test_compressor_slots_use_budget_left_after_full_context_bundles(
        active_limit, affordable_slots, expected_slots, exact_core_planner):
    cfg, _, old_plan = setup()
    cfg.model_config.max_model_len = 1048576
    cfg.scheduler_config.max_num_active_seqs = active_limit
    groups = old_plan.kv_cache_groups
    specs = {name: spec for group in groups for name, spec in placement._specs(group)}
    sizing = pools._sizing(cfg, groups)
    bundles = 8
    budget = sizing.with_compressor_slot_floor(groups, affordable_slots).layout(bundles).total_bytes
    assert sizing.blocks_for_budget(budget) == bundles * sizing.units

    with patch('vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder',
               return_value=pools.IndependentDSACacheBuilder()):
        plans = exact_core_planner(cfg, [specs] * 8,
                                   [budget + rank * 1024**2 for rank in range(8)], groups)
    expected_pages = sizing.counts(bundles)[:-1] + (expected_slots + 1,)
    assert {plan.pool_blocks for plan in plans} == {expected_pages}
    assert {plan.num_blocks for plan in plans} == {bundles * sizing.units}
    assert all(plan.kv_cache_tensors[0].size <= budget for plan in plans)

    plan = pickle.loads(pickle.dumps(plans[0]))
    local = pools.localize(cfg, plan, rank=7)
    assert local.pool_blocks == expected_pages
    assert local.kv_cache_tensors[0].size == plan.kv_cache_tensors[0].size
    if expected_slots > 32:
        manager = manager_for(local)
        for i in range(39):
            assert manager.allocate_slots(request(f'agent-{i}', 32), 32) is not None


def test_core_auto_fit_fits_actual_backing(exact_core_planner):
    cfg, _, plan = setup()
    cfg.model_config.original_max_model_len = -1
    cfg.device_config = NS(device_type='cpu')
    groups = plan.kv_cache_groups
    specs = {n: s for g in groups for n, s in placement._specs(g)}
    budget = 40 * 1024**2
    with patch('vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder',
               return_value=pools.IndependentDSACacheBuilder()):
        result, = exact_core_planner(cfg, [specs], [budget], groups)
    assert 0 < cfg.model_config.max_model_len < 16384
    assert result.kv_cache_tensors[0].size <= budget
    assert get_kv_cache_capacity(cfg, result)[0] >= cfg.model_config.max_model_len


def test_pd_destination_rejects_out_of_pool_ids():
    from test_mooncake_layer_split import bare_worker
    _, _, plan = setup()
    worker = bare_worker()
    worker.kv_cache_config = plan
    worker._validate_destination_ids([[1], [1], [1]])
    with pytest.raises(ValueError, match='count mismatch'):
        worker._validate_destination_ids([[1]])
    with pytest.raises(ValueError, match='exceeds'):
        worker._validate_destination_ids([[1], [1], [plan.pool_blocks[2]]])


def test_reject_global_id_jit_warmup_and_mixed_precision_pool():
    cfg, _, plan = setup()
    cfg.kernel_config = NS(enable_jit_warmup=True)
    with pytest.raises(ValueError, match='JIT warmup disabled'):
        pools.materialize(cfg, plan.kv_cache_groups, plan.num_blocks, 0)
    cfg.kernel_config.enable_jit_warmup = False
    groups = copy.deepcopy(plan.kv_cache_groups)
    specs = groups[1].kv_cache_spec.kv_cache_specs
    name = next(iter(specs))
    specs[name] = replace(specs[name], dtype=torch.int8)
    with pytest.raises(ValueError, match='mixed precisions'):
        pools.materialize(cfg, groups, plan.num_blocks, 0)


def test_pd_different_groups_native_byte_transfer():
    import asyncio
    import ctypes
    from test_mooncake_layer_split import bare_worker
    from hcu_vllm_das import mooncake_layer_split as m
    async def run():
        cfg, original, plan = setup(budget=80 * 1024**2)
        dst_plan = DefaultKVCacheConfigBuilder().get_kv_cache_config_from_groups(cfg, original, 24)
        with patch.object(utils.current_platform, 'is_rocm', return_value=False):
            dst = utils.allocate_kv_cache(dst_plan, torch.device('cpu'), KVCacheLayout.BLHNC)
        dst_regions, dst_manifest = m.describe_caches(dst_plan, dst)
        dst_blocks = [[i * 2 + 1, i * 2 + 2] for i in range(8)] + [[17]]
        src_blocks = [[1, 3], [1, 3], [1]]
        storage = next(iter(dst.values())).untyped_storage()
        storage.fill_(173)
        touched = torch.zeros(storage.nbytes(), dtype=torch.bool)
        expected = {}
        registrations = []
        for rank in range(8):
            local_plan = pools.materialize(cfg, plan.kv_cache_groups, plan.num_blocks, rank)
            with patch.object(utils.current_platform, 'is_rocm', return_value=False):
                src = utils.allocate_kv_cache(local_plan, torch.device('cpu'), KVCacheLayout.BLHNC)
            regions, manifest = m.describe_caches(local_plan, src)
            worker = bare_worker()
            worker.kv_cache_config, worker._manifest = local_plan, manifest
            worker._regions = [r for r in regions if m.transfer_owner(r.layer_name, (2,8,14,20), 8, True) == rank]
            worker._get_sender_transfer_plan = lambda **kw: (True, 0, 0, kw['local_kv_block_len'])
            registrations.append(dict(protocol=m.PROTOCOL, engine_id='p', pcp_rank=rank,
                pcp_size=8, split=True, source_ids=[2,8,14,20], addr=f'tcp://localhost:{1000+rank}',
                sends=[r.layer_name for r in worker._regions], manifest=manifest))
            for idx, r in enumerate(worker._regions):
                for block in src_blocks[r.group_index]:
                    src[r.layer_name][block].fill_(19 + idx + rank)
                    expected[r.layer_name] = src[r.layer_name][block].clone()
            meta = m.core.MooncakeXferMetadata(remote_hostname='localhost', remote_port=1,
                remote_tp_size=1, remote_tp_rank=0, req_blocks={'d': ('x', dst_blocks)},
                kv_caches_base_addr=[r.base_addr for r in dst_regions],
                block_lens=[r.block_len for r in dst_regions], kv_block_lens=[r.kv_block_len for r in dst_regions],
                registered_layer_names=[r.layer_name for r in dst_regions],
                registered_layer_indices=[r.layer_index for r in dst_regions],
                registered_group_indices=[r.group_index for r in dst_regions],
                registered_shared_group_ids=[[] for _ in dst_regions],
                registered_row_offsets=[-1 for _ in dst_regions], layout_id=1)
            local, remote, error = worker._prepare_transfer_regions(meta)
            assert error is None
            send = m.core.SendBlockMeta('p', 'x', src_blocks, asyncio.Event())
            worker.reqs_need_send = {'x': send}
            a, b, sizes, errors, error = await worker._build_transfer_params([('d', send)], meta, local, remote)
            assert not errors and error is None
            compact = copy.copy(meta)
            compact.kv_caches_base_addr = compact.block_lens = compact.kv_block_lens = []
            compact.registered_group_indices = compact.registered_layer_names = []
            cached_local, cached_remote = worker._lookup_peer_layout(compact)
            repeat = await worker._build_transfer_params([('d', send)], compact, cached_local, cached_remote)
            assert repeat == (a, b, sizes, errors, error)
            assert send.local_block_ids is src_blocks and meta.req_blocks['d'][1] is dst_blocks
            for source, target, size in zip(a, b, sizes):
                begin = target - storage.data_ptr()
                assert not touched[begin:begin+size].any()
                touched[begin:begin+size] = True
                ctypes.memmove(target, source, size)
        assert len(m.validate_peers(dict(protocol=m.PROTOCOL, workers=registrations), dst_manifest)[1]) == 8
        with pytest.raises(ValueError, match='owner-aware'):
            m.validate_peers(dict(protocol='hcu-v41-pcp-owners-v2', workers=registrations), dst_manifest)
        for r in dst_regions:
            for block in dst_blocks[r.group_index]:
                assert torch.equal(dst[r.layer_name][block], expected[r.layer_name])
        raw = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
        assert torch.all(raw[~touched] == 173)
    asyncio.run(run())


def _bounded_pool_case(length, draft):
    from test_dspark_pcp import dspark_config
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec, UniformTypeKVCacheSpecs

    cfg = dspark_config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    cfg.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    cfg.model_config.max_model_len = length
    cfg.max_in_flight_tokens = cfg.scheduler_config.max_num_batched_tokens
    cfg.scheduler_config.max_num_seqs = 256
    cfg.num_lookahead_tokens = 5 if draft else 0
    if not draft:
        cfg.speculative_config = None
        cfg.num_prefill_lookahead_tokens = 0
    groups = pools.merge_swa_groups(real_groups())
    if draft:
        swa = next(s for g in groups for name, s in placement._specs(g)
                   if name.endswith('.swa_cache'))
        specs = {f'model.layers.{i}.attn.swa_cache': replace(
            swa, is_draft=True, extra_retained_tokens=5) for i in range(40, 43)}
        groups.append(KVCacheGroupSpec(list(specs), UniformTypeKVCacheSpecs.from_specs(specs),
                                      is_eagle_group=True))
    return cfg, groups


def _budget_plans(cfg, groups, budgets):
    from vllm.v1.core import kv_cache_planning as planning
    specs = {n: s for group in groups for n, s in placement._specs(group)}
    placement.builder_for_config(cfg)
    with patch('vllm.v1.core.kv_cache_config_builder.get_kv_cache_config_builder',
               return_value=pools.IndependentDSACacheBuilder()):
        return planning.get_kv_cache_configs(
            vllm_config=cfg, kv_cache_specs=[specs] * len(budgets),
            available_memory=budgets, global_kv_cache_groups=groups,
        )


@pytest.mark.parametrize('draft', [False, True])
def test_largest_affordable_pool_layout_and_cross_rank_replan(draft):
    cfg, groups = _bounded_pool_case(16384, draft)
    budget = 8 * 1024**3
    one, = _budget_plans(cfg, groups, [budget])
    units = sum(one.pool_demands)
    assert one.kv_cache_tensors[0].size <= budget
    larger = pools.materialize(cfg, groups, one.num_blocks + units, 0)
    assert larger.kv_cache_tensors[0].size > budget

    # Boundary within one byte of the next bundle, in both worker orders.
    boundary = larger.kv_cache_tensors[0].size
    for budgets in ([boundary - 1, boundary], [boundary, boundary - 1]):
        for plan in _budget_plans(cfg, groups, budgets):
            assert plan.num_blocks == one.num_blocks
            assert plan.pool_blocks == one.pool_blocks
            assert plan.wire_bytes == one.wire_bytes
    exact, = _budget_plans(cfg, groups, [boundary])
    assert exact.num_blocks == one.num_blocks + units


def test_engine_uses_exact_plan_through_platform_builder(monkeypatch):
    from vllm.platforms import current_platform
    from vllm.v1.engine import core as engine

    cfg, fixture = _bounded_pool_case(16384, True)
    cfg.speculative_config.use_eagle_block_drop = lambda: False  # DSpark retains the block.
    specs = {name: spec for group in fixture for name, spec in placement._specs(group)}
    monkeypatch.setattr(current_platform, 'get_kv_cache_config_builder_cls', placement.builder_for_config)
    groups = engine.get_global_kv_cache_groups(cfg, [specs] * 2)
    budget = 8 * 1024**3
    a, b = engine.get_kv_cache_configs(cfg, [specs] * 2, [budget * 2, budget], groups)
    assert a.pool_blocks == b.pool_blocks
    assert a.kv_cache_tensors[0].size <= budget
    bigger = pools.materialize(cfg, groups, b.num_blocks + sum(b.pool_demands), 0)
    assert bigger.kv_cache_tensors[0].size > budget


def test_exact_minimum_budget_and_logical_block_override():
    cfg, groups = _bounded_pool_case(16384, True)
    cfg.device_config = NS(device_type='cpu')
    units = sum(pools.pool_geometry(cfg, groups)[3])
    minimum = pools.materialize(cfg, groups, units, 0).kv_cache_tensors[0].size
    plan, = _budget_plans(cfg, groups, [minimum])
    assert plan.num_blocks == units
    with pytest.raises(ValueError, match='To serve at least one request'):
        _budget_plans(cfg, groups, [minimum - 1])

    cfg.cache_config.num_gpu_blocks_override = 2 * units - 1
    plan, = _budget_plans(cfg, groups, [1])
    assert plan.num_blocks == units
    cfg.cache_config.num_gpu_blocks_override = units - 1
    with pytest.raises(ValueError, match='logical blocks'):
        _budget_plans(cfg, groups, [minimum])


def test_budget_auto_fit_uses_physical_bytes():
    cfg, groups = _bounded_pool_case(16384, True)
    cfg.model_config.max_model_len = 8192
    units = sum(pools.pool_geometry(cfg, groups)[3])
    budget = pools.materialize(cfg, groups, units, 0).kv_cache_tensors[0].size
    cfg.model_config.max_model_len = 16384
    cfg.model_config.original_max_model_len = -1
    plan, = _budget_plans(cfg, groups, [budget])
    assert 8192 <= cfg.model_config.max_model_len < 16384
    assert plan.kv_cache_tensors[0].size == budget
    cfg.model_config.max_model_len += 1
    units = sum(pools.pool_geometry(cfg, groups)[3])
    assert pools.materialize(cfg, groups, units, 0).kv_cache_tensors[0].size > budget


def test_small_budget_swa_broadcast_prefill_then_decode(monkeypatch):
    from test_swa_cache_layer_split import swa_meta
    from hcu_vllm_das.v41_pcp_layer_split import LayerSplitAttentionMixin

    cfg, groups = _bounded_pool_case(256, True)
    units = sum(pools.pool_geometry(cfg, groups)[3])
    plan = pools.materialize(cfg, groups, units, rank=0)
    name = next(n for g in groups if not g.is_eagle_group for n in g.layer_names
                if n.endswith('.swa_cache'))
    rank = (runtime.swa_cache_owner_rank(name, 8) + 1) % 8
    local = pools.localize(cfg, plan, rank)
    with patch.object(utils.current_platform, 'is_rocm', return_value=False):
        cache = utils.allocate_kv_cache(local, torch.device('cpu'), KVCacheLayout.BLHNC)[name]
    cache.zero_()
    last = cache.shape[0] - 1
    assert last > units
    layer = NS(swa_cache_layer=NS(prefix=name, kv_cache=cache))
    context = NS(attn_metadata={name: swa_meta([1], end=32, gather=32)})
    peer = NS(rank_in_group=rank, device_group=None, broadcast=lambda wire, src: wire.fill_(17))
    monkeypatch.setattr(runtime, '_state', (8, (2, 8, 14, 20), rank))
    monkeypatch.setattr(runtime, '_source_block_sizes', {name: 32})
    monkeypatch.setattr(runtime, 'get_forward_context', lambda: context)
    monkeypatch.setattr(runtime, 'get_pcp_group', lambda: peer)
    monkeypatch.setattr(runtime.dist, 'all_reduce', lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    LayerSplitAttentionMixin._broadcast_swa_cache(layer)
    assert torch.all(cache[1] == 17) and torch.all(cache[last] == 0)
    decode = swa_meta(decode=True)
    decode.decode_swa_indices = torch.tensor([[last * 32]])
    decode.decode_swa_lens = torch.tensor([1])
    context.attn_metadata = {name: decode}
    peer.broadcast = lambda wire, src: wire.fill_(29)
    LayerSplitAttentionMixin._broadcast_swa_cache(layer)
    assert torch.all(cache[last] == 29) and torch.all(cache[1] == 17)
    assert not cache[0].count_nonzero()
