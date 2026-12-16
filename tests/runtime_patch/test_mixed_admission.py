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
            return NS(total_num_scheduled_tokens=23040 + len(self.running))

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
