# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for v0.33 prefill EP idle, including two-rank Gloo collectives."""

from contextlib import nullcontext
from datetime import timedelta
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hcu_vllm_das import prefill_dp_activation as activation
from hcu_vllm_das import prefill_ep_idle as idle


def _config():
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text")
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            data_parallel_size=2,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            all2all_backend="allgather_reducescatter",
            enable_dbo=False,
        ),
        speculative_config=SimpleNamespace(method="mtp"),
    )


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, hidden_states, **kwargs):
        self.calls += 1
        return hidden_states * 0.5


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(self, kind="linear_attention", moe=None):
        super().__init__()
        self.layer_type = kind
        if kind == "linear_attention":
            self.linear_attn = _Attention()
        else:
            self.self_attn = _Attention()
        self.mlp = moe or nn.Identity()

    def forward(self, x):
        attention = (
            self.linear_attn
            if self.layer_type == "linear_attention"
            else self.self_attn
        )
        return self.mlp(x + attention(hidden_states=x))


Qwen4ExpDecoderLayer.__module__ = "vllm.models.qwen4_exp.amd.model"


class _Model(nn.Module):
    def __init__(self, layers=None):
        super().__init__()
        self.layers = nn.ModuleList(layers or [Qwen4ExpDecoderLayer()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _runner(draft=None):
    # Exercise upstream's derivation, which may reset eager=False.
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    manager = SimpleNamespace(sentinel="original manager")
    speculator = None
    if draft is not None:
        speculator = SimpleNamespace(
            model=draft,
            prefill_cudagraph_manager=manager,
            decode_cudagraph_manager=manager,
            _build_uniform_batch_dp_sync=lambda *args, **kwargs: (
                DraftModelSpeculator._build_uniform_batch_dp_sync(None, *args, **kwargs)
            ),
        )
    return SimpleNamespace(
        model=_Model([Qwen4ExpDecoderLayer(), Qwen4ExpDecoderLayer("full_attention")]),
        vllm_config=_config(),
        speculator=speculator,
        cudagraph_manager=manager,
        get_draft_model=lambda: draft,
    )


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_PREFILL_EP_IDLE", "1")
    import vllm.forward_context as fc

    context = SimpleNamespace(skip_compiled=False)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)
    return context


def test_explicit_flag_and_master_switch(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_EP_IDLE", raising=False)
    assert not idle.supported_config(_config())
    # Master unset defaults to True, so setting only the child switch enables it.
    monkeypatch.setenv("VLLM_HCU_PREFILL_EP_IDLE", "1")
    assert idle.supported_config(_config())
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert idle.supported_config(_config())
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not idle.supported_config(_config())


@pytest.mark.parametrize("role", [None, "kv_consumer", "kv_both"])
def test_only_dedicated_prefill_producer(enabled, role):
    config = _config()
    config.kv_transfer_config.kv_role = role
    assert not idle.supported_config(config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tensor_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("data_parallel_size", 1),
        ("enable_expert_parallel", False),
        ("all2all_backend", "deepep_high_throughput"),
        ("enable_dbo", True),
    ],
)
def test_unsupported_parallel_configs_do_not_activate(enabled, field, value):
    config = _config()
    setattr(config.parallel_config, field, value)
    assert not idle.supported_config(config)


def test_unsupported_model_and_speculation_do_not_activate(enabled):
    config = _config()
    config.model_config.hf_text_config.model_type = "qwen3_next"
    assert not idle.supported_config(config)
    config = _config()
    config.speculative_config.method = "eagle3"
    assert not idle.supported_config(config)
    config.speculative_config = None
    assert idle.supported_config(config)


def test_zero_values_do_not_mark_real_or_warmup_calls_idle(enabled):
    runner = _runner()
    assert idle.install(runner) == 2
    assert idle.install(runner) == 0
    attention = runner.model.layers[0].linear_attn
    runner.model(torch.zeros(4, 3))
    assert attention.calls == 1
    x = torch.ones(4, 3)
    expected = runner.model(x)
    with idle.online_idle_scope(runner):
        torch.testing.assert_close(runner.model(x), x)
    torch.testing.assert_close(runner.model(x), expected)
    assert attention.calls == 3


def test_target_draft_and_managers_restore_on_nested_scope_and_exception(enabled):
    runner = _runner(_Model())
    idle.install(runner)
    target, draft = runner.model, runner.speculator.model
    manager = runner.cudagraph_manager
    with pytest.raises(RuntimeError, match="model failure"):
        with idle.online_idle_scope(runner):
            proxy = runner.model
            with idle.online_idle_scope(runner):
                assert runner.model is proxy
                assert runner.cudagraph_manager.sentinel == "original manager"
                for model in (runner.model, runner.speculator.model):
                    torch.testing.assert_close(
                        model(torch.ones(4, 2)), torch.ones(4, 2)
                    )
            assert enabled.skip_compiled is False
            raise RuntimeError("model failure")
    assert runner.model is target
    assert runner.speculator.model is draft
    assert runner.cudagraph_manager is manager
    assert runner.speculator.prefill_cudagraph_manager is manager
    assert runner.speculator.decode_cudagraph_manager is manager
    assert not idle._ACTIVE.get()
    assert enabled.skip_compiled is False


def test_skip_compiled_flag_is_scoped_even_if_forward_raises(enabled):
    def fail():
        assert enabled.skip_compiled is True
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        idle._EagerModel(fail)()
    assert enabled.skip_compiled is False
    enabled.skip_compiled = True
    with pytest.raises(RuntimeError, match="forward failed"):
        idle._EagerModel(fail)()
    assert enabled.skip_compiled is True


def test_disabled_install_leaves_model_and_dummy_scope_untouched(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_PREFILL_EP_IDLE", "0")
    runner = _runner()
    model = runner.model
    assert idle.install(runner) == 0
    with idle.online_idle_scope(runner):
        assert runner.model is model
        assert not idle._ACTIVE.get()
        torch.testing.assert_close(model(torch.ones(4, 2)), torch.full((4, 2), 2.25))


def test_post_model_load_binds_worker_instance_preserving_adapter_guard(enabled):
    from hcu_adapter.bridges.vllm_worker import Worker as AdapterWorker

    class_method = AdapterWorker.execute_dummy_batch
    runner = _runner(_Model())
    runner.uniform_decode_query_len = 4
    observed = []
    guard_calls = []

    def dummy_run(num_tokens, *, uniform_decode, randomize_inputs=False):
        assert num_tokens == 4 and uniform_decode
        observed.append(idle._ACTIVE.get())
        runner.model(torch.ones(4, 2))
        runner.speculator.model(torch.ones(4, 2))

    runner._dummy_run = dummy_run
    worker = AdapterWorker.__new__(AdapterWorker)
    worker.model_runner = runner
    worker.vllm_config = runner.vllm_config
    worker._check_graph_dispatch = lambda: guard_calls.append(True)

    load_ctx = SimpleNamespace(worker=worker, vllm_config=runner.vllm_config)
    assert idle.on_post_model_load(load_ctx) == 3
    assert getattr(worker.execute_dummy_batch, idle._WORKER_BOUND, False) is True
    # Re-binding the same worker instance / re-entering post-model-load is idempotent.
    assert idle.bind_worker(worker) is False
    assert idle.on_post_model_load(load_ctx) == 0
    # Adapter Worker class method must remain untouched.
    assert AdapterWorker.execute_dummy_batch is class_method

    worker.execute_dummy_batch()
    assert guard_calls == [True]
    assert runner.model.layers[0].linear_attn.calls == 0
    assert runner.model.layers[1].self_attn.calls == 0
    assert runner.speculator.model.layers[0].linear_attn.calls == 0
    assert observed == [True]

    # Direct _dummy_run (startup profiling / graph capture) must NOT be skipped.
    runner._dummy_run(4, uniform_decode=True)
    assert observed == [True, False]
    assert runner.model.layers[0].linear_attn.calls == 1
    assert runner.speculator.model.layers[0].linear_attn.calls == 1


def test_missing_qwen4_attention_fails_loudly(enabled):
    runner = _runner()
    runner.model = nn.Sequential(nn.Linear(2, 2))
    with pytest.raises(RuntimeError, match="no supported Qwen4Exp attention found"):
        idle.install(runner)


def test_extension_activation_registers_post_model_load_only_when_enabled(monkeypatch):
    from hcu_adapter.bridges import vllm_model_load
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(current_platform, "device_name", "hcu")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_DELAYER", raising=False)
    monkeypatch.delenv("VLLM_HCU_PREFILL_EP_IDLE", raising=False)

    registered = []
    monkeypatch.setattr(
        vllm_model_load,
        "register_post_model_load",
        lambda owner, cb: registered.append((owner, cb)),
    )

    spec = activation.extension_spec()
    assert "prefill-ep-idle" in spec.capabilities

    spec.activate(SimpleNamespace(vllm_version="0.33.0", requested_capabilities=frozenset()))
    assert registered == []

    with pytest.raises(ValueError, match="VLLM_HCU_PREFILL_EP_IDLE=1"):
        spec.activate(
            SimpleNamespace(
                vllm_version="0.33.0",
                requested_capabilities=frozenset({"prefill-ep-idle"}),
            )
        )

    monkeypatch.setenv("VLLM_HCU_PREFILL_EP_IDLE", "1")
    spec.activate(
        SimpleNamespace(
            vllm_version="0.33.0",
            requested_capabilities=frozenset({"prefill-ep-idle"}),
        )
    )
    assert registered == [("das-hcu-prefill-ep-idle", idle.on_post_model_load)]


class _GraphManager:
    def __init__(self, eager=False):
        self.eager = eager

    def dispatch(
        self,
        num_reqs,
        num_tokens,
        uniform_token_count,
        num_active_loras,
        max_query_len=None,
        num_ubatches=1,
    ):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE if self.eager else CUDAGraphMode.FULL,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            uniform_token_count=uniform_token_count,
            max_query_len=max_query_len,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )


class _DistributedMoE(nn.Module):
    def __init__(self, rank, expert_scale=None):
        super().__init__()
        self.rank = rank
        self.expert_scale = (rank + 2) if expert_scale is None else expert_scale
        self.counts = []
        self.routes = []
        self.events = []
        self.peer_tokens_served = 0

    def forward(self, x):
        import torch.distributed as dist

        local_routes = (x[:, 0] >= 0).to(torch.int64)
        self.routes.append(local_routes.tolist())
        max_tokens = max(self.counts)
        padded_x = torch.zeros(max_tokens, x.shape[1], dtype=x.dtype)
        padded_x[: x.shape[0]] = x
        padded_r = torch.full((max_tokens,), -1, dtype=torch.int64)
        padded_r[: x.shape[0]] = local_routes
        gathered_x = [torch.empty_like(padded_x) for _ in range(2)]
        gathered_r = [torch.empty_like(padded_r) for _ in range(2)]
        dist.all_gather(gathered_x, padded_x)
        dist.all_gather(gathered_r, padded_r)
        self.events.append("all_gather")
        partial = torch.zeros(2, max_tokens, x.shape[1], dtype=x.dtype)
        for src in range(2):
            n = self.counts[src]
            for idx in range(n):
                if gathered_r[src][idx].item() == self.rank:
                    if src != self.rank:
                        self.peer_tokens_served += 1
                    partial[src, idx] = gathered_x[src][idx] * self.expert_scale
        reduced = [torch.empty_like(partial) for _ in range(2)]
        dist.all_gather(reduced, partial)
        self.events.append("reduce_scatter")
        out = torch.zeros_like(x)
        for idx in range(x.shape[0]):
            owner = local_routes[idx].item()
            out[idx] = reduced[owner][self.rank, idx]
        return out


def _distributed_worker(rank, init_path, result_dir):
    import os
    import torch.distributed as dist
    import vllm.forward_context as fc
    from vllm.v1.worker.gpu import dp_utils

    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    os.environ["VLLM_HCU_PREFILL_EP_IDLE"] = "1"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=120),
    )
    dp_utils.get_dp_group = lambda: SimpleNamespace(
        cpu_group=dist.group.WORLD,
        cpu_all_reduce_=lambda tensor: dist.all_reduce(tensor, group=dist.group.WORLD),
    )
    fc.get_forward_context = lambda: SimpleNamespace(skip_compiled=False)
    try:
        results = []
        for optimize in (False, True):
            runner = _runner(_Model([Qwen4ExpDecoderLayer(moe=_DistributedMoE(rank))]))
            runner.model = _Model(
                [
                    Qwen4ExpDecoderLayer(moe=_DistributedMoE(rank)),
                    Qwen4ExpDecoderLayer("full_attention", moe=_DistributedMoE(rank)),
                ]
            )
            runner.cudagraph_manager = _GraphManager(eager=not optimize)
            runner.speculator.prefill_cudagraph_manager = _GraphManager()
            runner.speculator.decode_cudagraph_manager = _GraphManager()
            if optimize:
                idle.install(runner)
            target, draft = runner.model, runner.speculator.model
            outputs, modes = [], []
            with idle.online_idle_scope(runner) if rank == 1 else nullcontext():
                counts = [5, 4]
                desc, sync = dp_utils.dispatch_cg_and_sync_dp(
                    runner.cudagraph_manager, rank + 1, counts[rank], None, 2, rank
                )
                modes.append(desc.cg_mode.name)
                assert sync.num_tokens_across_dp.tolist() == counts
                for layer in target.layers:
                    layer.mlp.counts = counts
                x = torch.arange(counts[rank], dtype=torch.float64)[:, None] - 2
                outputs.append(runner.model(x).tolist())
                for step in range(3):
                    if step == 0:
                        manager = runner.speculator.prefill_cudagraph_manager
                        draft_sync, tokens, uniform = sync, counts[rank], None
                    else:
                        manager = runner.speculator.decode_cudagraph_manager
                        draft_sync, tokens = (
                            runner.speculator._build_uniform_batch_dp_sync(
                                sync, rank + 1
                            )
                        )
                        uniform = 1
                    desc, agreed = dp_utils.dispatch_cg_and_sync_dp(
                        manager,
                        rank + 1,
                        tokens,
                        uniform,
                        2,
                        rank,
                        dp_sync_state=draft_sync,
                    )
                    modes.append(desc.cg_mode.name)
                    draft.layers[0].mlp.counts = agreed.num_tokens_across_dp.tolist()
                    x = torch.arange(tokens, dtype=torch.float64)[:, None] - 2
                    outputs.append(runner.speculator.model(x).tolist())
                expected = (
                    ["NONE"] * 4 if optimize else ["NONE", "NONE", "FULL", "FULL"]
                )
                assert modes == expected
            layers = [*target.layers, *draft.layers]
            results.append(
                {
                    "outputs": outputs,
                    "routes": [layer.mlp.routes for layer in layers],
                    "events": [layer.mlp.events for layer in layers],
                    "attention_calls": sum(
                        (
                            layer.linear_attn
                            if layer.layer_type == "linear_attention"
                            else layer.self_attn
                        ).calls
                        for layer in layers
                    ),
                    "peer_tokens": sum(layer.mlp.peer_tokens_served for layer in layers),
                }
            )
        baseline, optimized = results
        assert baseline["events"] == optimized["events"]
        if rank == 0:
            assert baseline["outputs"] == optimized["outputs"]
            assert baseline["routes"] == optimized["routes"]
            assert optimized["attention_calls"] == baseline["attention_calls"] == 5
        else:
            assert baseline["attention_calls"] == 5
            assert optimized["attention_calls"] == 0
            assert optimized["peer_tokens"] > 0

        # Verify requesting rank consumes actual remote expert outputs rather
        # than recomputing locally: mutating rank 1's scale across (3, 0, 4500)
        # must yield outputs (6.0, 0.0, 9000.0) on rank 0 for routed token 2.0.
        for remote_scale, expected_val in ((3, 6.0), (0, 0.0), (4500, 9000.0)):
            moe = _DistributedMoE(
                rank, expert_scale=remote_scale if rank == 1 else 2
            )
            mut_runner = _runner()
            mut_runner.model = _Model([Qwen4ExpDecoderLayer(moe=moe)])
            mut_runner.cudagraph_manager = _GraphManager(eager=False)
            idle.install(mut_runner)
            with idle.online_idle_scope(mut_runner) if rank == 1 else nullcontext():
                moe.counts = [1, 1]
                # Token value 2.0 routes to rank 1 (since x[:, 0] >= 0).
                mut_x = (
                    torch.tensor([[2.0]], dtype=torch.float64)
                    if rank == 0
                    else torch.tensor([[-1.0]], dtype=torch.float64)
                )
                mut_out = mut_runner.model(mut_x)
            if rank == 0:
                assert mut_out.shape == (1, 1)
                if remote_scale == 3:
                    val_3 = mut_out.item()
                elif remote_scale == 0:
                    val_0 = mut_out.item()
                elif remote_scale == 4500:
                    val_4500 = mut_out.item()
            else:
                assert moe.peer_tokens_served == 1
        if rank == 0:
            assert val_0 < val_3 < val_4500
            assert abs((val_3 - val_0) * 1500.0 - (val_4500 - val_0)) < 1e-6
        Path(result_dir, f"rank{rank}.json").write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


def test_two_rank_real_routes_outputs_and_target_mtp_collective_order(
    enabled, tmp_path
):
    from torch.multiprocessing import spawn

    context = spawn(
        _distributed_worker,
        args=(str(tmp_path / "init"), str(tmp_path)),
        nprocs=2,
        join=False,
    )
    # Include spawned interpreter imports and Gloo group teardown.
    deadline = time.monotonic() + 240
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("two-rank EP idle test timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    assert all((tmp_path / f"rank{rank}.json").is_file() for rank in range(2))
