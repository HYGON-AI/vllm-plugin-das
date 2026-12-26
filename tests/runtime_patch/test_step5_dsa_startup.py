# SPDX-License-Identifier: Apache-2.0
"""CPU regression for asymmetric eager Step5 DP startup and KV rebinding."""
from __future__ import annotations

import ast
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.runtime_compat import step5


def _config():
    return NS(
        model_config=NS(hf_config=NS(model_type="step5"), enforce_eager=True),
        parallel_config=NS(
            tensor_parallel_size=4, data_parallel_size=4, enable_expert_parallel=True,
            enable_dbo=False, pipeline_parallel_size=1, prefill_context_parallel_size=1,
            all2all_backend="deepep_low_latency",
        ),
        compilation_config=NS(pass_config=NS(enable_sp=False), static_forward_context={}),
        kv_transfer_config=None, mamba_config=None,
    )


def _runner(version, monkeypatch, config, bind):
    # Execute the actual runner initialization method with CPU cache binding.
    # V2 delegates binding to its upstream base, V1 binds the cache itself.
    filename = "hcu_model_runner_v2.py" if version == 2 else "hcu_model_runner.py"
    path = Path(__file__).parents[2] / "vllm_hcu/v1" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    init = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "initialize_kv_cache")
    noop = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "vllm_hcu.v1.dsa_cache_layer_split", NS(
        install_runtime_layer_split_state=noop, maybe_log_runtime_layer_shard_plan=noop,
        remap_packed_kv_tensor_offsets=noop))
    monkeypatch.setitem(sys.modules, "vllm_hcu.v1.kv_cache", NS(
        use_hcu_flash_kv_cache_allocator=lambda runner: nullcontext()))

    class Base:
        def initialize_kv_cache(self, kv_cache_config, is_profiling=False):
            bind()

    scope = dict(Base=Base, deepcopy=deepcopy, initialize_mamba_ssu_backend=noop,
                 prepare_kernel_block_sizes=noop, has_kv_transfer_group=lambda: False,
                 _uses_global_pcp_batch=lambda cfg: False, is_glm53_pcp=lambda cfg: False,
                 install_glm53_pcp_mtp_sync=noop, is_step5_config=step5.is_step5_config)
    cls = ast.ClassDef(name="Runner", bases=[ast.Name(id="Base", ctx=ast.Load())],
                       keywords=[], body=[init], decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(path), "exec"), scope)
    runner = scope["Runner"]()
    runner.vllm_config, runner.device = config, torch.device("cpu")
    runner.speculative_config, runner.attn_groups = None, []
    runner.may_add_encoder_only_layers_to_kv_cache_config = noop
    runner.maybe_add_kv_sharing_layers_to_kv_cache_groups = noop
    runner.initialize_attn_backend = runner.initialize_metadata_builders = noop
    runner.may_reinitialize_input_batch = runner._init_host_seq_lens = noop
    runner.initialize_kv_cache_tensors = lambda *args: bind()
    return runner


@pytest.mark.parametrize("version", [1, 2])
def test_cold_eager_ep16_single_active_dp_then_switch(monkeypatch, version):
    import vllm.distributed as distributed
    from vllm_hcu.model_executor.layers import step4_dsa as dsa

    config = _config()
    context = config.compilation_config.static_forward_context
    events = []
    group = object()
    monkeypatch.setattr(distributed, "get_ep_group", lambda: NS(cpu_group=group))
    monkeypatch.setattr(torch.distributed, "barrier", lambda group: events.append((rank, group)))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dsa, "_INDEXERS", {})
    monkeypatch.setattr(dsa, "build_plan", lambda *a, **kw: "plan")
    monkeypatch.setattr(dsa, "get_forward_context", lambda: NS(attn_metadata=metadata))
    monkeypatch.setattr(dsa, "DENSE_EQUIV", False)
    md = object.__new__(dsa.Step4DSAMetadata)
    md.num_actual_tokens = 1
    ranks = []

    def bind():
        state.reset_allocation()
        for name, layer in context.items():
            layer.kv_cache = torch.empty((blocks, 1, 16, 64), dtype=torch.uint8)
        return {name: layer.kv_cache for name, layer in context.items()}

    runner = _runner(version, monkeypatch, config, bind)
    for rank in range(16):
        state = dsa.Step4DSAState(2, dsa.Step4DSAGeometry(proxy_dim=32), 4, torch.bfloat16)
        state.schedule = lambda metadata: NS(spec=False)
        state.finish_layer = lambda: None
        for name in ("layer.1", "layer.2"):
            context[name] = NS(layer_name=name)
            indexer = object.__new__(dsa.Step4Indexer)
            indexer.owner, indexer.state = NS(attn=context[name]), state
            indexer.geometry, indexer.slot, indexer.num_kv_groups = state.geometry, 0, 1
            indexer._project = lambda *a: (None,) * 4
            indexer._update_summaries = lambda *a: None
            indexer._score = lambda *a: (None, None, 1)
            dsa._INDEXERS[name] = indexer
        blocks = 1
        initial = len(events)
        runner.initialize_kv_cache(NS(), is_profiling=True)
        assert len(events) == initial and state.summary is None
        # Simulate a temporary profiling allocation, then a real cache rebind.
        state.ensure_allocated(context["layer.1"].kv_cache, runner.device)
        blocks = 5
        runner.initialize_kv_cache(NS())
        assert state.summary is not None
        assert state.summary.shape[1] == blocks * 2
        ranks.append((indexer, state.summary))

    assert events == [(i, group) for i in range(16) for _ in range(2)]
    events.clear()
    for active_dp in (0, 3):
        for rank, (indexer, summary) in enumerate(ranks):
            active = rank // 4 == active_dp
            metadata = md if active else None
            result = indexer.run(torch.ones(1, 4), torch.zeros(1, dtype=torch.long))
            assert result == int(active)
            assert indexer.state.summary is summary
        assert events == []


def test_already_registered_state_keeps_storage_and_collective_order(monkeypatch):
    import vllm.distributed as distributed
    from vllm_hcu.model_executor.layers import step4_dsa as dsa

    config = _config()
    config.kv_transfer_config = NS(kv_connector="MooncakeConnector", kv_role="kv_consumer")
    cache = torch.empty((5, 1, 16, 64), dtype=torch.uint8)
    attn = NS(kv_cache=cache)
    context = config.compilation_config.static_forward_context
    context.update(first=attn, second=attn, stale=NS())
    state = dsa.Step4DSAState(2, dsa.Step4DSAGeometry(proxy_dim=32), 4, torch.bfloat16)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    state.ensure_allocated(cache, cache.device)
    registered = (state.summary, state.pending_key, state.pending_z)
    indexer = NS(owner=NS(attn=attn), state=state)
    stale = NS(owner=NS(attn=NS()), state=None)
    monkeypatch.setattr(dsa, "_INDEXERS", dict(second=indexer, first=indexer, stale=stale))
    calls = []
    original = state.ensure_allocated

    def ensure(bound, device):
        calls.append("ensure")
        original(bound, device)

    monkeypatch.setattr(state, "ensure_allocated", ensure)
    monkeypatch.setattr(distributed, "get_ep_group", lambda: NS(cpu_group="ep"))
    monkeypatch.setattr(torch.distributed, "barrier", lambda group: calls.append(group))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
    step5.initialize_step5_ll_dsa(config, cache.device)
    assert calls == ["ep", "sync", "ensure", "sync", "ep"]
    assert all(a is b for a, b in zip(registered, (state.summary, state.pending_key, state.pending_z)))


def test_other_topologies_do_not_touch_ep_group(monkeypatch):
    import vllm.distributed as distributed

    config = _config()
    config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(distributed, "get_ep_group", lambda: pytest.fail("unexpected EP access"))
    step5.initialize_step5_ll_dsa(config, torch.device("cpu"))


@pytest.mark.parametrize("version", [1, 2])
def test_paged_workspace_rebinds_with_runner_kv_cache(monkeypatch, version):
    config = _config()
    config.parallel_config.data_parallel_size = 2
    config.kv_transfer_config = NS(kv_connector="MooncakeConnector", kv_role="kv_consumer")
    runner = _runner(version, monkeypatch, config, lambda: None)
    refs = []
    for blocks in (64, 128):
        cache = torch.empty((blocks, 4, 64, 384), device="meta")
        runner.kv_caches = [cache]
        runner.initialize_kv_cache(NS())
        refs.append(cache._step5_flat_workspace)
        assert refs[-1]() is runner._step5_flat_workspace
    assert refs[0]() is None
