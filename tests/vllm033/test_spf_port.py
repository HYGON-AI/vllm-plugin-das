# SPDX-License-Identifier: Apache-2.0
"""PCP8 prefill admission and continuation regression tests."""
from types import SimpleNamespace as Obj
from unittest.mock import patch

import pytest
from test_dsa_cache_pools import (
    NS, config, generate_scheduler_kv_cache_config, placement, pools,
    real_groups, replace,
)
from test_spf import submit
from vllm.v1.request import RequestStatus

from hcu_vllm_das import dsa_cache_scheduler as plugin


def big_setup(replay=False, budget=2048 * 1024**2):
    cfg = config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    cfg.model_config.max_model_len = 131072
    cfg.model_config.original_max_model_len = 131072
    cfg.num_prefill_lookahead_tokens = 0
    cfg.max_in_flight_tokens = 131072
    cfg.cache_config.swa_bounded_replay = replay
    gs = real_groups()
    if replay:
        gs = [replace(g, kv_cache_spec=replace(g.kv_cache_spec,
            kv_cache_specs={n: replace(s, bounded_replay=True) if n.endswith('.swa_cache') else s
                            for n, s in placement._specs(g)})) for g in gs]
    merged = pools.merge_swa_groups(gs)
    plan = pools.materialize(cfg, merged, budget // pools.unit_cost(cfg, merged), 0)
    return cfg, gs, plan


def big_scheduler(asynchronous, replay, caching=False):
    cfg, _, plan = big_setup(replay)
    cfg.scheduler_config.max_num_seqs = 32
    return scheduler_for_plan(cfg, plan, asynchronous, replay, caching)


def scheduler_for_plan(cfg, plan, asynchronous, replay, caching=False, *, hash_block_size=8):
    from vllm.config import CacheConfig, SchedulerConfig, ObservabilityConfig
    from hcu_vllm_das.dsa_cache_scheduler import IndependentScheduler, IndependentAsyncScheduler
    cfg.scheduler_config = SchedulerConfig(
        max_num_seqs=cfg.scheduler_config.max_num_seqs,
        max_num_active_seqs=getattr(cfg.scheduler_config, 'max_num_active_seqs', None),
        max_num_batched_tokens=32768, max_model_len=cfg.model_config.max_model_len,
        is_encoder_decoder=False, async_scheduling=asynchronous)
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
    cfg.num_speculative_tokens = getattr(cfg.speculative_config, 'num_speculative_tokens', 0)
    cfg.num_lookahead_tokens = getattr(cfg, 'num_lookahead_tokens', 0)
    cfg.num_hash_lookahead_tokens = 0
    cfg.use_v2_model_runner = True
    cfg.max_concurrent_batches = 2 if asynchronous else 1
    cls = IndependentAsyncScheduler if asynchronous else IndependentScheduler
    return cls(cfg, generate_scheduler_kv_cache_config([plan]), NS(), 64, hash_block_size)


def add_waiter(engine, key, size, age):
    submit(engine, key, size)
    engine._spf_arrivals[key] = (size, 0, plugin.time.monotonic() - age)


def make_engine():
    engine = big_scheduler(False, False)
    engine._spf = True
    engine._spf_medium = True
    engine._spf_max_wait = 90
    submit(engine, "long", 120000)
    assert engine.schedule().num_scheduled_tokens == {"long": 32768}
    return engine


def test_complete_medium_during_continuation():
    engine = make_engine()
    add_waiter(engine, "mid", 20480, 10)
    add_waiter(engine, "small", 1024, 2)
    original = engine.scheduler_config
    got = engine.schedule().num_scheduled_tokens
    assert got == {"long": 11264, "small": 1024, "mid": 20480}
    assert sum(got.values()) == 32768
    assert engine.requests["mid"].num_computed_tokens == 20480
    assert engine._spf_running_limit is None
    assert engine.scheduler_config is original
    assert engine._spf_next_medium == engine.current_step + 2
    engine.finish_requests(["mid", "small"], RequestStatus.FINISHED_STOPPED)
    add_waiter(engine, "next", 20480, 10)
    for _ in range(2):
        assert engine.schedule().num_scheduled_tokens == {"long": 32768}
    assert engine.schedule().num_scheduled_tokens["long"] == 10432


def test_restores_on_medium_exception():
    engine = make_engine()
    add_waiter(engine, "mid", 20480, 10)
    add_waiter(engine, "large", 36000, 35)
    before = tuple(engine.waiting)
    with patch.object(plugin.Scheduler, "schedule", side_effect=RuntimeError("interrupt")):
        with pytest.raises(RuntimeError, match="interrupt"):
            engine.schedule()
    assert tuple(engine.waiting) == before
    assert engine._spf_running_limit is None
    assert engine.scheduler_config.long_prefill_token_threshold == 0


@pytest.mark.parametrize("age, charge, expected", [
    (5.99, 20480, False), (6, 20480, True),
    (20, 16384, False), (6, 16385, True),
    (6, 28672, True), (6, 28673, False),
])
def test_medium_age_and_space(age, charge, expected):
    job = (charge, charge, Obj(request_id="m"))
    arrivals = {"m": (charge, 0, 10 - age)}
    plan = plugin._medium_slot([job], arrivals, 32768, 0, 64, 10, 6)
    assert (plan is not None) == expected
    if plan:
        assert plan[1] >= 4096 and plan[1] % 64 == 0


def test_medium_lookahead_and_order():
    sizes = [1280, 2112, 19008, 24832, 28544]
    jobs = [(n, n + 261, Obj(request_id=i)) for i, n in enumerate(sizes)]
    arrivals = {i: (sizes[i], 0, t) for i, t in enumerate([19, 18, 8, 3, 0])}
    reqs, cap, reserved = plugin._medium_slot(jobs, arrivals, 32768, 5, 64, 20, 6)
    assert [r.request_id for r in reqs] == [0, 3]
    assert cap + reserved + 5 <= 32768 and cap >= 4096 and cap % 64 == 0


@pytest.mark.parametrize("age, misses, medium, order, long_tokens", [
    (31, 0, 27649, ["tiny", "medium", "long"], 4095),
    # Once aged, reserve at least 4K for the long waiter. A single extra
    # token on the medium job rounds its charge up to another cache page.
    (91, 0, 27648, ["tiny", "medium", "long"], 4096),
    (91, 0, 27649, ["tiny", "long"], 31744),
    (91, 1, 19000, ["long"], 32768),
    (91, 2, 19000, ["long"], 32768),
])
def test_long_waiter_aging_and_retry(age, misses, medium, order, long_tokens):
    engine = big_scheduler(False, False)
    engine._spf = True
    engine._spf_max_wait = 90
    add_waiter(engine, "tiny", 1024, 1)
    add_waiter(engine, "medium", medium, 2)
    add_waiter(engine, "long", 70000, age)
    if misses:
        engine._spf_aged_misses["long"] = misses
    out = engine.schedule().num_scheduled_tokens
    assert list(out) == order
    assert out["long"] == long_tokens
    assert sum(out.values()) == 32768
    assert not engine._spf_aged_misses


def test_oldest_protection_beats_medium_slot():
    engine = make_engine()
    add_waiter(engine, "mid", 20480, 15)
    add_waiter(engine, "aged", 65536, 94)
    assert engine.schedule().num_scheduled_tokens == {"long": 32768}


def test_last_admission_slot_kept_for_medium():
    engine = make_engine()
    engine.max_num_active_reqs = 2
    add_waiter(engine, "mid", 20480, 15)
    add_waiter(engine, "tiny", 512, 1)
    assert engine.schedule().num_scheduled_tokens == {"long": 12288, "mid": 20480}
