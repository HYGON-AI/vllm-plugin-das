# SPDX-License-Identifier: Apache-2.0
"""In-process Step5 shutdown and restart with CPU stand-ins for GPU operations."""
import gc
from types import SimpleNamespace as NS
import weakref

import pytest
import torch


def test_indexer_registry_does_not_keep_the_model_alive():
    from vllm_hcu.model_executor.layers import step4_dsa as dsa

    name = "test_step5_shutdown.indexer"
    owner = torch.nn.Module()
    owner.indexer = object.__new__(dsa.Step4Indexer)
    owner.indexer.owner = owner
    owner.indexer.state = torch.empty(1)
    ref = weakref.ref(owner.indexer.state)
    try:
        dsa._INDEXERS[name] = owner.indexer
        gc.collect()
        assert dsa._INDEXERS[name] is owner.indexer
        del owner
        gc.collect()
        assert name not in dsa._INDEXERS
        assert ref() is None
    finally:
        dsa._INDEXERS.pop(name, None)


@pytest.mark.parametrize("failure", [None, "reader", "allocation"])
def test_same_process_restart_releases_only_the_owning_runner(monkeypatch, failure):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm_hcu.model_executor.layers.fused_moe import dp_pipe_output_pool as pool
    from vllm_hcu.model_executor.layers.fused_moe import modular_kernel as kernel
    from vllm_hcu.model_executor.layers.fused_moe import workspace_growth
    from vllm_hcu.v1.hcu_model_runner_v2 import HcuGPUModelRunnerV2

    events, allocations = [], []
    device = torch.device("cuda:0")
    config = NS(model_config=NS(hf_config=NS(model_type="step5")),
                parallel_config=NS(prefill_context_parallel_size=1))

    class Backend:
        def allocate(self, rows, width, dtype):
            if failure == "allocation" and len(allocations) == 1:
                raise RuntimeError("allocation failed")
            tensor = torch.empty(1, dtype=dtype, device="cpu")
            allocations.append(weakref.ref(tensor))
            return tensor

        def synchronize(self):
            assert all(ref() is not None for ref in allocations)
            events.append("sync")

        capturing = staticmethod(lambda: False)
        current_stream = staticmethod(lambda: 1)
        initialized_event = staticmethod(object)
        stream_id = staticmethod(int)
        pointer = staticmethod(id)
        aliases = staticmethod(lambda a, b: a is b)
        prime = finish_profile = staticmethod(lambda *args: None)
        wait = record = staticmethod(lambda *args: None)
        rows = staticmethod(lambda t, n: t)

    def profile(runner):
        with pool.output_lease(device=runner.device, dtype=torch.bfloat16, K=4096,
                               rows=16, sizes=[1] * 16, dbo=False) as lease:
            if failure == "reader":
                raise RuntimeError("reader failed")
            lease.release_after_last_reader(1)

    def runner():
        result = object.__new__(HcuGPUModelRunnerV2)
        result.device, result.vllm_config = device, config
        return result

    monkeypatch.setattr(pool, "_STATES", {})
    monkeypatch.setattr(pool, "_enabled", lambda: True)
    monkeypatch.setattr(pool, "_validate_config", lambda cfg: 262144)
    monkeypatch.setattr(pool, "_reserve_ep64_workspace", lambda *args: None)
    monkeypatch.setattr(pool, "_BACKEND_FACTORY", lambda dev: Backend())
    monkeypatch.setattr(workspace_growth, "reserve_step5_decode_workspace", lambda r: None)
    monkeypatch.setattr(GPUModelRunner, "profile_run", profile)
    monkeypatch.setattr(GPUModelRunner, "shutdown", lambda r: events.append("core"))
    owner, other = runner(), runner()
    if failure:
        with pytest.raises(RuntimeError, match=failure + " failed"):
            owner.profile_run()
    else:
        owner.profile_run()
    side = NS(device=device)
    monkeypatch.setattr(kernel, "_dp_pipe_stream", side)
    monkeypatch.setattr(kernel, "_dp_pipe_pending", (side, None, None, allocations[0](), None))
    other.shutdown()
    assert pool._STATES and all(ref() is not None for ref in allocations)
    assert kernel._dp_pipe_pending is not None
    owner.shutdown()
    gc.collect()
    assert not pool._STATES and all(ref() is None for ref in allocations)
    assert kernel._dp_pipe_pending is kernel._dp_pipe_stream is None
    assert events == ["core", "sync", "core"]
    allocations.clear()
    failure = None
    replacement = runner()
    replacement.profile_run()
    owner.shutdown()
    assert pool._STATES
    replacement.shutdown()
    assert not pool._STATES
