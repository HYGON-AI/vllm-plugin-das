# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_vllm_das import dsa_cache_scheduler as sched


@pytest.fixture
def scheduler():
    obj = object.__new__(sched.IndependentScheduler)
    obj.running = []
    obj.waiting = [SimpleNamespace(num_prompt_tokens=4096)]
    obj.kv_holding_waiting = []
    obj.deferred_waiting = set()
    obj._pause_state = sched.PauseState.UNPAUSED
    obj._prefill_batch_wait = 0.030
    obj._prefill_deadline = None
    obj.max_num_running_reqs = 128
    obj.max_num_scheduled_tokens = 32768
    return obj


def test_wait_expires_from_first_arrival(scheduler):
    with patch.object(sched.time, "monotonic", side_effect=[100, 100.015, 100.031]):
        assert scheduler._should_wait_for_prefill()
        assert scheduler._prefill_deadline == 100.030
        assert scheduler._should_wait_for_prefill()
        assert not scheduler._should_wait_for_prefill()


def test_full_token_budget_runs_immediately(scheduler):
    scheduler.waiting *= 8
    assert not scheduler._should_wait_for_prefill()


@pytest.mark.parametrize(("field", "value"), [
    ("running", [1]), ("waiting", []), ("kv_holding_waiting", [1]),
    ("deferred_waiting", {1}), ("_pause_state", sched.PauseState.PAUSED_NEW),
    ("max_num_running_reqs", 1),
])
def test_active_or_paused_work_bypasses_wait(scheduler, field, value):
    setattr(scheduler, field, value)
    assert not scheduler._should_wait_for_prefill()


def test_restore_state_on_error(scheduler):
    def failure(obj, *args):
        assert obj._pause_state == sched.PauseState.PAUSED_NEW
        raise ValueError("test")

    with patch.object(sched.Scheduler, "schedule", failure), pytest.raises(ValueError, match="test"):
        scheduler.schedule()
    assert scheduler._pause_state == sched.PauseState.UNPAUSED


def test_default_preserves_original_scheduling(scheduler):
    scheduler._prefill_batch_wait = 0
    with patch.object(sched.Scheduler, "schedule", return_value="native"):
        assert scheduler.schedule() == "native"
    assert scheduler._prefill_deadline is None


@pytest.fixture
def async_scheduler_config(monkeypatch):
    config = SimpleNamespace(additional_config={})

    def setup(obj):
        obj.vllm_config = config
        obj.kv_cache_manager = object()
        obj.kv_cache_config = object()

    monkeypatch.setattr(sched.AsyncScheduler, "__init__", setup)
    return config


@pytest.mark.parametrize("additional_config", [{}, {"hcu_prefill_batch_wait_ms": 0}])
def test_async_scheduler_accepts_disabled_window(async_scheduler_config, additional_config):
    async_scheduler_config.additional_config = additional_config
    with patch.object(sched, "install_independent_pools") as install:
        scheduler = sched.IndependentAsyncScheduler()
    install.assert_called_once_with(scheduler.kv_cache_manager, scheduler.kv_cache_config)


def test_async_scheduler_rejects_enabled_window(async_scheduler_config):
    async_scheduler_config.additional_config["hcu_prefill_batch_wait_ms"] = 100
    with patch.object(sched, "install_independent_pools") as install:
        with pytest.raises(ValueError, match=r"hcu_prefill_batch_wait_ms.*--no-async-scheduling"):
            sched.IndependentAsyncScheduler()
    install.assert_not_called()


@pytest.mark.parametrize("wait_ms", [-1, True, "100", float("inf"), float("nan"), 10**400])
def test_async_scheduler_validates_window_value(async_scheduler_config, wait_ms):
    async_scheduler_config.additional_config["hcu_prefill_batch_wait_ms"] = wait_ms
    with pytest.raises(ValueError, match="finite, nonnegative number"):
        sched.IndependentAsyncScheduler()


@pytest.mark.parametrize('is_decode', [False, True])
def test_continue_prefill_transmits_full_host_page_table(scheduler, is_decode):
    import pickle

    from vllm.v1.core.sched.output import SchedulerOutput

    req = SimpleNamespace(num_prompt_tokens=65536, replay_start=0, prompt_token_ids=[1],
                          mm_features=[], sampling_params=None)
    scheduler.requests = {'a': req}
    scheduler.use_v2_model_runner = True
    scheduler.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
        kv_transfer_config=None,
    )
    full_ids = ([1, 4, 7], [0, 2, 8])
    scheduler.kv_cache_manager = SimpleNamespace(get_block_ids=lambda rid: full_ids)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens['a'] = 512
    output.scheduled_cached_reqs.req_ids = ['a']
    output.scheduled_cached_reqs.num_computed_tokens = [65024 if not is_decode else 65536]
    output.scheduled_cached_reqs.num_output_tokens = [int(is_decode)]
    output.scheduled_cached_reqs.new_block_ids = [([7], [8])]
    with patch.object(sched.Scheduler, '_update_after_schedule') as update:
        scheduler._update_after_schedule(output)
        update.assert_called_once_with(output)
    transmitted = pickle.loads(pickle.dumps(output))
    snapshot = getattr(transmitted, 'hcu_prefill_continuations', ())
    if is_decode:
        assert not snapshot
    else:
        assert snapshot[0].num_computed_tokens == 65024
        assert snapshot[0].block_ids == ((1, 4, 7), (0, 2, 8))
        full_ids[1][-1] = 99
        assert output.hcu_prefill_continuations == snapshot


@pytest.mark.parametrize(
    ("is_decode", "placeholders", "expect_attached"),
    [
        (False, 0, True),
        (False, 1, False),
        (True, 0, False),
    ],
)
def test_async_scheduler_attaches_prefill_continuations_only_for_pure_prefill(
    is_decode, placeholders, expect_attached
):
    import pickle

    from vllm.v1.core.sched.output import SchedulerOutput

    obj = object.__new__(sched.IndependentAsyncScheduler)
    req = SimpleNamespace(
        num_prompt_tokens=65536,
        replay_start=0,
        prompt_token_ids=[1],
        mm_features=[],
        sampling_params=None,
        num_output_placeholders=placeholders,
    )
    obj.requests = {"a": req}
    obj.use_v2_model_runner = True
    obj.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
        kv_transfer_config=None,
    )
    full_ids = ([1, 4, 7], [0, 2, 8])
    obj.kv_cache_manager = SimpleNamespace(get_block_ids=lambda rid: full_ids)
    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens["a"] = 512
    output.scheduled_cached_reqs.req_ids = ["a"]
    output.scheduled_cached_reqs.num_computed_tokens = [
        65024 if not is_decode else 65536
    ]
    output.scheduled_cached_reqs.num_output_tokens = [int(is_decode)]
    output.scheduled_cached_reqs.new_block_ids = [([7], [8])]
    with patch.object(sched.AsyncScheduler, "_update_after_schedule") as update:
        obj._update_after_schedule(output)
        update.assert_called_once_with(output)
    transmitted = pickle.loads(pickle.dumps(output))
    snapshot = getattr(transmitted, "hcu_prefill_continuations", ())
    if not expect_attached:
        assert not snapshot
    else:
        assert snapshot[0].num_computed_tokens == 65024
        assert snapshot[0].block_ids == ((1, 4, 7), (0, 2, 8))
