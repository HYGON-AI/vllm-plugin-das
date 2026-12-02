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
