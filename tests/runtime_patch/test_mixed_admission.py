# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from vllm_hcu.patch.platform.framework_opt import patch_scheduler as patch


def scheduler(monkeypatch, enable=True):
    class Scheduler:
        def __init__(self):
            setattr(self, patch._MAMBA_BLOCK_SIZE, 1088)
            self.vllm_config = NS(speculative_config=None,
                                  parallel_config=NS(pipeline_parallel_size=1))
            self.num_waiting_for_streaming_input = 0
            self.max_num_running_reqs = 64
            self.max_num_scheduled_tokens = 65536
            self.running = [NS(num_computed_tokens=100, num_prompt_tokens=99)] * 29
            self.waiting = [23040, 14000, 20000]
            self.skipped_waiting = []

        def schedule(self, fail=False):
            if fail:
                raise RuntimeError("test error")
            self.seen = (self.max_num_running_reqs, self.max_num_scheduled_tokens)
            return NS(scheduled_new_reqs=[], total_num_scheduled_tokens=23040 + len(self.running))

    monkeypatch.setenv("VLLM_HCU_MIXED_SINGLE_ADMIT", str(int(enable)))
    patch._install_mixed_admission(Scheduler)
    return Scheduler()


def test_only_admission_changes(monkeypatch):
    sched = scheduler(monkeypatch)
    sched.schedule()
    assert sched.seen == (30, 65536)
    assert sched.max_num_running_reqs == 64
    with pytest.raises(RuntimeError, match="test error"):
        sched.schedule(fail=True)
    assert sched.max_num_running_reqs == 64


@pytest.mark.parametrize("case", ["off", "spec", "pp", "stream", "transfer",
                                  "no_mamba", "idle", "pure_p", "pure_d", "full"])
def test_bypass(monkeypatch, case):
    s = scheduler(monkeypatch, case != "off")
    if case == "spec":
        s.vllm_config.speculative_config = NS()
    elif case == "pp":
        s.vllm_config.parallel_config.pipeline_parallel_size = 2
    elif case == "stream":
        s.num_waiting_for_streaming_input = 1
    elif case == "transfer":
        s.vllm_config.kv_transfer_config = NS()
    elif case == "no_mamba":
        setattr(s, patch._MAMBA_BLOCK_SIZE, None)
    elif case == "idle":
        s.running = []
    elif case == "pure_p":
        s.running = [NS(num_computed_tokens=1024, num_prompt_tokens=20000)]
    elif case == "pure_d":
        s.waiting = []
    elif case == "full":
        s.running = s.running[:1] * 64
    s.schedule()
    assert s.seen == (64, 65536)


def queued(sizes):
    return [NS(num_prompt_tokens=n, status=NS(name="WAITING")) for n in sizes]


@pytest.mark.parametrize("sizes,free,want", [
    ([18001, 300], 10, 1), ([9000, 9001, 1000], 10, 1),
    ([8000, 10000, 1], 10, 2), ([5000, 5000, 4000, 4000], 8, 3),
    ([4000, 4000, 4000], 2, 2), ([4000, 4000], 1, 1),
    ([4000, 0, 8000], 5, 1), ([4000], 5, 1),
])
def test_pack_budget_and_fcfs(monkeypatch, sizes, free, want):
    s = scheduler(monkeypatch)
    s.policy = NS(value='fcfs')
    s.waiting = queued(sizes)
    before = s.waiting.copy()
    assert patch._small_prompt_slots(s, 18000, free) == want
    assert s.waiting == before


@pytest.mark.parametrize("condition", ["priority", "skipped", "partial", "preempted", "off"])
def test_pack_bypass(monkeypatch, condition):
    s = scheduler(monkeypatch)
    s.policy = NS(value='fcfs')
    s.waiting = queued([4000, 6000, 6000])
    if condition == 'priority':
        s.policy.value = 'priority'
    if condition == 'skipped':
        s.skipped_waiting = queued([6000])
    if condition == 'partial':
        s.running.append(NS(num_computed_tokens=1, num_prompt_tokens=20000))
    if condition == 'preempted':
        s.waiting[1].status.name = 'PREEMPTED'
    budget = 0 if condition == 'off' else 18000
    assert patch._small_prompt_slots(s, budget, 8) == 1


def test_pack_in_schedule(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_MIXED_PACK_BUDGET", "18000")
    s = scheduler(monkeypatch)
    s.policy = NS(value='fcfs')
    s.waiting = queued([5000, 6000, 9000])
    s.schedule()
    assert s.seen == (31, 65536)
    assert s.max_num_running_reqs == 64


@pytest.mark.parametrize('head,slots', [
    ([10000, 20000, 4000], 2), ([23000, 23000], 1),
    ([6000, 8000, 14000], 3), ([13000, 18000], 1),
])
def test_pack_30000(monkeypatch, head, slots):
    monkeypatch.setenv('VLLM_HCU_MIXED_PACK_BUDGET', '30000')
    s = scheduler(monkeypatch)
    s.policy = NS(value='fcfs')
    s.waiting = queued(head)
    s.schedule()
    assert s.seen == (29 + slots, 65536)
    assert s.max_num_running_reqs == 64


@pytest.mark.parametrize("tails,slots", [
    ([64], 3), ([1088, 1000], 2), ([4000, 6000], 2), ([4001, 6000], 1),
])
def test_tail_budget(monkeypatch, tails, slots):
    monkeypatch.setenv('VLLM_HCU_MIXED_PACK_BUDGET', '30000')
    s = scheduler(monkeypatch)
    s.policy = NS(value='fcfs')
    s.waiting = queued([10000, 10000, 9000])
    for tail in tails:
        s.running.append(NS(num_computed_tokens=16000, num_prompt_tokens=16000 + tail))
    assert patch._unfinished_prompt_tokens(s) == sum(tails)
    s.schedule()
    assert s.seen == (29 + len(tails) + slots, 65536)
    assert s.max_num_running_reqs == 64


def test_replay_tail(monkeypatch):
    s = scheduler(monkeypatch)
    s.running.append(NS(num_computed_tokens=16000, num_prompt_tokens=16000, num_tokens=17001))
    assert patch._unfinished_prompt_tokens(s) == 1000


@pytest.mark.parametrize("case", [
    "limit", "few", "chunk_off", "protected_mm", "pending", "small", "raise",
])
def test_only_busy_mixed_limits(monkeypatch, case):
    monkeypatch.setenv("VLLM_HCU_MIXED_LIMIT_BLOCKS", "20")
    sched = scheduler(monkeypatch)
    sched.scheduler_config = NS(enable_chunked_prefill=case != "chunk_off",
                                disable_chunked_mm_input=case == "protected_mm")
    if case == "few":
        sched.running = sched.running[:7]
    if case == "pending":
        sched.skipped_waiting = [object()]
    if case == "small":
        sched.max_num_scheduled_tokens = 16384
    old = sched.max_num_scheduled_tokens
    if case == "raise":
        with pytest.raises(RuntimeError):
            sched.schedule(fail=True)
    else:
        sched.schedule()
        assert sched.seen[1] == (20 * 1088 + 64 if case == "limit" else old)
    assert sched.max_num_running_reqs == 64
    assert sched.max_num_scheduled_tokens == old


def test_invalid_mixed_limit(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_MIXED_LIMIT_BLOCKS", "-1")
    with pytest.raises(ValueError, match="mixed step limit"):
        scheduler(monkeypatch)


@pytest.mark.parametrize("actual, expected", [(1216, 21952), (1088, 65536)])
def test_longer_prefix_budget(monkeypatch, actual, expected):
    monkeypatch.setenv("VLLM_HCU_QWEN_PREFIX_PAGE", "1216")
    monkeypatch.setenv("VLLM_HCU_MIXED_LIMIT_BLOCKS", "18")
    sched = scheduler(monkeypatch)
    setattr(sched, patch._MAMBA_BLOCK_SIZE, actual)
    sched.scheduler_config = NS(enable_chunked_prefill=True, disable_chunked_mm_input=False)
    sched.schedule()
    assert sched.seen[1] == expected
    assert sched.max_num_scheduled_tokens == 65536


@pytest.mark.parametrize("mode", ["off", "ok", "too_many", "custom", "spec", "other"])
def test_hybrid_prefix_block(monkeypatch, mode):
    from vllm_hcu.platforms.hcu import HCUPlatform, Platform

    monkeypatch.setenv("VLLM_HCU_QWEN_PREFIX_PAGE", "0" if mode == "off" else "1216")
    c = NS(block_size=64, mamba_cache_mode="align", enable_prefix_caching=True,
           prefix_match_unit=64, user_specified_block_size=mode == "custom",
           user_specified_mamba_block_size=False,
           num_gpu_blocks_override=1053 if mode == "too_many" else 1052)
    arch = "Qwen3_5MoeForConditionalGeneration" if mode != "other" else "other"
    cfg = NS(cache_config=c, model_config=NS(architectures=[arch], use_mla=False, is_hybrid=True),
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
             speculative_config=object() if mode == "spec" else None)
    seen = []

    def upstream(cls, cfg, backend):
        seen.append(cfg.cache_config.block_size)
        cfg.cache_config.mamba_block_size = cfg.cache_config.block_size

    monkeypatch.setattr(Platform, "_align_hybrid_block_size", classmethod(upstream))
    HCUPlatform._align_hybrid_block_size(
        cfg, NS(get_supported_kernel_block_sizes=lambda: [64])
    )
    assert seen == [1216 if mode == "ok" else 64]
