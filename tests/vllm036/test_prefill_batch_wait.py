# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_vllm_das import dsa_cache_scheduler as sched
from hcu_vllm_das.environment import DSV41_SLO_SWITCH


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
def scheduler_config(monkeypatch):
    config = SimpleNamespace(additional_config={})

    def setup(obj):
        obj.vllm_config = config
        obj.kv_cache_manager = object()
        obj.kv_cache_config = object()

    monkeypatch.setattr(sched.Scheduler, "__init__", setup)
    monkeypatch.setattr(sched.AsyncScheduler, "__init__", setup)
    return config


@pytest.mark.parametrize("additional_config", [{}, {"hcu_prefill_batch_wait_ms": 0}])
def test_async_scheduler_accepts_disabled_window(scheduler_config, additional_config):
    scheduler_config.additional_config = additional_config
    with patch.object(sched, "install_independent_pools") as install:
        scheduler = sched.IndependentAsyncScheduler()
    install.assert_called_once_with(scheduler.kv_cache_manager, scheduler.kv_cache_config)


def test_async_scheduler_rejects_window_outside_producer(scheduler_config):
    scheduler_config.additional_config["hcu_prefill_batch_wait_ms"] = 100
    with patch.object(sched, "install_independent_pools") as install:
        with pytest.raises(ValueError, match=r"hcu_prefill_batch_wait_ms.*PCP8 LayerSplit"):
            sched.IndependentAsyncScheduler()
    install.assert_not_called()


def test_async_scheduler_installs_wait_only_for_supported_producer(scheduler_config):
    from hcu_vllm_das.mooncake_layer_split import CONNECTOR, MODULE

    cfg = scheduler_config
    cfg.kv_transfer_config = SimpleNamespace(
        kv_role="kv_producer", kv_connector=CONNECTOR, kv_connector_module_path=MODULE)
    cfg.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1)
    cfg.additional_config = {"hcu_prefill_batch_wait_ms": 8}
    with (patch.object(sched, "install_independent_pools"),
          patch.object(sched, "_install_async_prefill_wait") as install,
          patch.object(sched.IndependentAsyncScheduler, "use_v2_model_runner", True, create=True)):
        scheduler = sched.IndependentAsyncScheduler()
        assert scheduler._prefill_batch_wait == pytest.approx(0.008)
        install.assert_called_once_with()
        cfg.parallel_config.pipeline_parallel_size = 2
        with pytest.raises(ValueError, match="PP1"):
            sched.IndependentAsyncScheduler()
        install.assert_called_once_with()


@pytest.fixture
def local_slo_config(scheduler_config, monkeypatch):
    cfg = scheduler_config
    cfg.kv_transfer_config = None
    cfg.additional_config = {"hcu_layer_split": {"enabled": True}}
    cfg.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1,
    )
    cfg.scheduler_config = SimpleNamespace(
        enable_chunked_prefill=True, long_prefill_token_threshold=0, policy="fcfs",
        max_num_batched_tokens=32768,
    )
    monkeypatch.setenv(DSV41_SLO_SWITCH, "1")
    monkeypatch.setattr(sched.IndependentScheduler, "use_v2_model_runner", True, raising=False)
    cls = sched.IndependentAsyncScheduler
    monkeypatch.setattr(cls, "use_v2_model_runner", True, raising=False)
    monkeypatch.setattr(cls, "scheduler_config", cfg.scheduler_config, raising=False)
    monkeypatch.setattr(cls, "need_mamba_block_aligned_split", False, raising=False)
    monkeypatch.setattr(cls, "max_num_scheduled_tokens", 32768, raising=False)
    return cfg


def test_local_layer_split_pcp8_does_not_require_mooncake(local_slo_config):
    cfg = local_slo_config
    cfg.additional_config["hcu_prefill_batch_wait_ms"] = 8
    cls = sched.IndependentAsyncScheduler
    with (patch.object(sched, "install_independent_pools"),
          patch.object(sched, "_install_async_prefill_wait") as install):
        scheduler = cls()
        assert scheduler._spf and scheduler._spf_slo is not None
        assert scheduler._prefill_batch_wait == pytest.approx(0.008)
        cfg.kv_transfer_config = SimpleNamespace(kv_role="kv_consumer")
        with pytest.raises(ValueError, match="LayerSplit"):
            cls()
        install.assert_called_once_with()


@pytest.mark.parametrize(("field", "value"), [
    ("long_prefill_token_threshold", 4096), ("enable_chunked_prefill", False),
    ("policy", "priority"),
])
def test_local_slo_checks_dependencies_without_wait(local_slo_config, field, value):
    setattr(local_slo_config.scheduler_config, field, value)
    with patch.object(sched, "install_independent_pools"), pytest.raises(ValueError, match=field):
        sched.IndependentAsyncScheduler()


def test_local_slo_keeps_explicit_spf_opt_out(local_slo_config, monkeypatch):
    local_slo_config.scheduler_config.long_prefill_token_threshold = 4096
    monkeypatch.setenv("AX_TRA155_SPF", "0")
    with patch.object(sched, "install_independent_pools"):
        scheduler = sched.IndependentAsyncScheduler()
    assert not scheduler._spf and scheduler._spf_slo is None


@pytest.mark.parametrize("cls", [sched.IndependentScheduler, sched.IndependentAsyncScheduler])
@pytest.mark.parametrize(("field", "value"), [
    ("long_prefill_token_threshold", 4096), ("enable_chunked_prefill", False),
    ("policy", "priority"),
])
def test_local_wait_checks_dependencies_without_spf(local_slo_config, monkeypatch, cls, field, value):
    monkeypatch.setenv(DSV41_SLO_SWITCH, "0")
    monkeypatch.setenv("AX_TRA155_SPF", "0")
    local_slo_config.additional_config["hcu_prefill_batch_wait_ms"] = 8
    setattr(local_slo_config.scheduler_config, field, value)
    with patch.object(sched, "install_independent_pools") as install:
        with pytest.raises(ValueError, match=rf"hcu_prefill_batch_wait_ms.*{field}"):
            cls()
        install.assert_not_called()


@pytest.mark.parametrize(("threshold", "wait_ms"), [(0, 8), (4096, 0)])
def test_sync_local_wait_without_spf(local_slo_config, monkeypatch, threshold, wait_ms):
    monkeypatch.setenv(DSV41_SLO_SWITCH, "0")
    monkeypatch.setenv("AX_TRA155_SPF", "0")
    local_slo_config.scheduler_config.long_prefill_token_threshold = threshold
    local_slo_config.additional_config["hcu_prefill_batch_wait_ms"] = wait_ms
    with (patch.object(sched, "install_independent_pools"),
          patch.object(sched, "_install_async_prefill_wait") as install):
        scheduler = sched.IndependentScheduler()
    assert not scheduler._spf and scheduler._spf_slo is None
    assert scheduler._prefill_batch_wait == pytest.approx(wait_ms / 1000)
    install.assert_not_called()


@pytest.mark.parametrize("wait_ms", [-1, True, "100", float("inf"), float("nan"), 10**400])
def test_async_scheduler_validates_window_value(scheduler_config, wait_ms):
    scheduler_config.additional_config["hcu_prefill_batch_wait_ms"] = wait_ms
    with pytest.raises(ValueError, match="finite, nonnegative number"):
        sched.IndependentAsyncScheduler()


@pytest.mark.parametrize('is_decode', [False, True])
@pytest.mark.parametrize('kv_role', [None, 'kv_producer', 'kv_consumer'])
def test_continue_prefill_transmits_full_host_page_table(scheduler, is_decode, kv_role):
    import pickle

    from hcu_vllm_das.mooncake_layer_split import CONNECTOR, MODULE
    from vllm.v1.core.sched.output import SchedulerOutput

    req = SimpleNamespace(num_prompt_tokens=65536, replay_start=0, prompt_token_ids=[1],
                          mm_features=[], sampling_params=None)
    scheduler.requests = {'a': req}
    scheduler.use_v2_model_runner = True
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(quantization="hcu_dsv41_ct_w4a8"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=8),
        kv_transfer_config=(SimpleNamespace(kv_role=kv_role, kv_connector=CONNECTOR,
                                           kv_connector_module_path=MODULE)
                            if kv_role else None),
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
    if is_decode or kv_role == 'kv_consumer':
        assert not snapshot
    else:
        assert snapshot[0].num_computed_tokens == 65024
        assert snapshot[0].block_ids == ((1, 4, 7), (0, 2, 8))
        full_ids[1][-1] = 99
        assert output.hcu_prefill_continuations == snapshot
