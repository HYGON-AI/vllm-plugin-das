# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual W4A8 loader decisions without device allocations."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setenv("HCU_DSV41_HUMMING", "auto")
    monkeypatch.delenv("HCU_DSV41_HUMMING_MEGAMOE", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    ep = NS(rank_in_group=1, world_size=8, cpu_group=object())
    monkeypatch.setattr(w4, "get_ep_group", lambda: ep)

    def gather(received, local, *, group):
        assert group is ep.cpu_group
        received[:] = [local] * 8

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    method = object.__new__(w4.HcuDSV41W4A8MegaMoEMethod)
    method._processed = False
    method._failure = None
    method._prefix = "model.layers.0.ffn.experts"
    method.buffer_capacity = 2048
    method.short_capacity = 0
    method.hang_fix = True
    method.descriptorless_extent = 4096
    method._packed = NS(state="loaded", require_complete=Mock())
    method.moe = NS(pcp_size=8, ep_size=8, num_experts=448, experts_per_token=6,
                    hidden_dim=5120, intermediate_size_per_partition=2304)
    method._humming_config = NS()
    device = torch.device("cuda:0")
    layer = NS(apply_router_weight_on_input=False, swiglu_limit=10.0,
               expert_map_manager=NS(num_fused_shared_experts=0),
               w13_weight_shape=torch.tensor([[2304, 5120]]), w2_weight_shape=torch.tensor([[5120, 2304]]),
               w13_weight_packed=NS(device=device, shape=(56, 4608, 640), dtype=torch.int32),
               w2_weight_packed=NS(device=device, shape=(56, 5120, 288), dtype=torch.int32),
               w13_weight_scale=NS(device=device, shape=(56, 4608, 1), dtype=torch.float32),
               w2_weight_scale=NS(device=device, shape=(56, 5120, 1), dtype=torch.float32))
    return method, layer, ep


def test_missing_package_or_incompatible_api(worker, monkeypatch):
    method, layer, ep = worker
    monkeypatch.setattr(w4.humming, "unsupported", lambda *_: None)
    monkeypatch.setattr(w4.humming, "probe_mega", Mock(side_effect=ImportError("missing")))
    assert method._validate_ep_workspace_policy(ep, layer) is None
    assert method._packed.state == "loaded"
    monkeypatch.setenv("HCU_DSV41_HUMMING", "humming")
    with pytest.raises(RuntimeError, match="missing"):
        method._validate_ep_workspace_policy(ep, layer)
    assert method._packed.state == "loaded"


def test_native_never_loads_provider(worker, monkeypatch):
    method, layer, ep = worker
    monkeypatch.setenv("HCU_DSV41_HUMMING", "native")
    monkeypatch.setattr(w4.humming, "probe", lambda *_: pytest.fail("probe"))
    assert method._validate_ep_workspace_policy(ep, layer) is None


def test_mixed_ep_and_packing(worker, monkeypatch):
    method, layer, ep = worker
    provider = object()
    monkeypatch.setattr(w4.humming, "probe", lambda *_, **kwargs: (provider, None))
    assert method._validate_ep_workspace_policy(ep, layer) == (provider, "auto")

    def unavailable(received, local, *, group):
        received[:] = [local] * 8
        received[6] = (local[0], ("auto", "missing HIP library"), None)

    monkeypatch.setattr(torch.distributed, "all_gather_object", unavailable)
    assert method._validate_ep_workspace_policy(ep, layer) is None
    assert method._packed.state == "loaded"


@pytest.mark.parametrize("failure,reason", [
    ("shard", "missing shard"), ("shape", "weight_shape"), ("mode", "must be auto"),
])
def test_preflight_failure_stops_all_ranks_before_packing(worker, monkeypatch, failure, reason):
    method, layer, ep = worker
    monkeypatch.setattr(w4.humming, "probe", lambda *a, **kw: (object(), None))
    monkeypatch.setattr(w4, "_prepare_humming", lambda *a: pytest.fail("packing must not start"))
    policy = (2048, 0, 4096, True)
    proposals = [(policy, ("auto", None), None)] * ep.world_size
    entered = []

    def gather(received, local, *, group):
        assert group is ep.cpu_group
        rank = ep.rank_in_group
        if rank == 5:
            assert reason in local[2]
            proposals[rank] = local
        else:
            assert local == proposals[rank]
        entered.append(rank)
        received[:] = proposals

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    for rank in (5, 0, 1, 2, 3, 4, 6, 7):
        ep.rank_in_group = rank
        with monkeypatch.context() as mp:
            if rank == 5:
                if failure == "shard":
                    mp.setattr(method._packed, "require_complete", Mock(side_effect=RuntimeError("missing shard")))
                elif failure == "shape":
                    mp.setattr(layer, "w2_weight_shape", torch.tensor([[1, 2]]))
                else:
                    mp.setenv("HCU_DSV41_HUMMING_MEGAMOE", "typo")
            with pytest.raises(RuntimeError, match=f"EP rank 5: .*{reason}"):
                method._process_weights(layer)
            assert method._packed.state == "loaded" and not method._processed
    assert sorted(entered) == list(range(ep.world_size))


@pytest.mark.parametrize("reason", ["local", "peer", "success"])
def test_pack_keeps_ct_storage_until_commit(worker, monkeypatch, reason):
    _, _, ep = worker
    x = torch.arange(8, dtype=torch.int32)
    saved = x.clone()
    layer = NS(w13_weight_packed=x, w2_weight_packed=x, w13_weight_scale=x.float(),
               w2_weight_scale=x.float())
    plan = Mock()
    monkeypatch.setattr(w4, "_humming_plan", plan)
    def pack(data):
        data.fill_(42)
        return data

    def check(spec, data, scale, n, k, device):
        scale.zero_()
        if reason == "local" and k == 2304:
            raise RuntimeError("failed W2 pack")

    if reason == "peer":
        def gather(received, local, *, group):
            received[:] = [local] * 8
            received[4] = ("auto", "failed W13 pack", True)
        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    result = w4._prepare_humming(ep, (Mock(), Mock(), pack, check), layer, "auto")
    if reason == "success":
        assert result[0] is plan.return_value
    else:
        assert result is None
        plan.assert_not_called()
    assert torch.equal(layer.w13_weight_packed, saved) and torch.equal(layer.w2_weight_packed, saved)
    assert torch.equal(layer.w13_weight_scale, saved.float())
    assert torch.equal(layer.w2_weight_scale, saved.float())


@pytest.mark.parametrize("mode,error,fallback", [
    ("auto", ValueError, True),
    ("humming", ValueError, False),
    ("auto", AssertionError, False),
    ("auto", AttributeError, False),
])
def test_one_rank_rejects_packed_weight(worker, monkeypatch, mode, error, fallback):
    _, _, ep = worker
    x = torch.arange(8, dtype=torch.int32)
    layer = NS(w13_weight_packed=x, w2_weight_packed=x,
               w13_weight_scale=x.float(), w2_weight_scale=x.float())
    monkeypatch.setattr(w4, "_humming_plan", lambda *_: pytest.fail("IPC must not start"))
    failure = (mode, f"{error.__name__}: invalid W2", error is ValueError)
    votes = [(mode, None, True)] * ep.world_size
    votes[5] = failure
    entered = []

    def gather(received, local, *, group):
        assert group is ep.cpu_group
        assert local == votes[ep.rank_in_group]
        entered.append(ep.rank_in_group)
        received[:] = votes

    def check(spec, data, scale, n, k, device):
        if ep.rank_in_group == 5 and k == 2304:
            raise error("invalid W2")

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    provider = (object(), None, torch.clone, check)
    for rank in range(ep.world_size):
        ep.rank_in_group = rank
        if fallback:
            assert w4._prepare_humming(ep, provider, layer, mode) is None
        else:
            with pytest.raises(RuntimeError, match=f"rank 5: {error.__name__}: invalid W2"):
                w4._prepare_humming(ep, provider, layer, mode)
    assert entered == list(range(ep.world_size))


@pytest.mark.parametrize("live", [0, 2, 4])
def test_replay_enters_every_rank(monkeypatch, live):
    ex = object.__new__(w4._HummingExperts)
    ex.buffer, ex.l1, ex.l2 = Mock(), object(), object()
    ctx = NS(batch_descriptor=NS(num_tokens=4),
             additional_kwargs={"hcu_dsv41_pcp_replay_live_rows": live})
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(w4, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    y = x.clone()
    ex.run(y, x, torch.zeros(4, 6, dtype=torch.long), torch.ones(4, 6))
    ex.buffer.forward.assert_called_once()
    kwargs = ex.buffer.forward.call_args.kwargs
    assert kwargs["x_bf16"].shape[0] == live and kwargs["global_max_tokens"] == 4
    assert kwargs["routed_scale"] == 1 and kwargs["activation_limit"] == 10
    assert y[live:].count_nonzero() == 0


@pytest.mark.parametrize("descriptor,rows,live", [
    (True, 4098, 4098), (True, 4082, 4082), (True, 4098, 0),
    (False, 4098, 4098), (False, 4082, 4082), (False, 0, 0),
])
def test_humming_plan_splits_uneven_pcp8(monkeypatch, descriptor, rows, live):
    # Exercise the provider's real Python forward, replacing only IPC and
    # device launches. Two complete requests of 16383 and 16385 give
    # [4082, 4098, ...] with the same two launches on all PCP8 ranks.
    hip = pytest.importorskip("humming.ops.hip_megamoe")
    spec = hip.MoESpec(8, 448, 6, 5120, 2304, 4096)
    plan = object.__new__(hip.HummingMegaMoEPrefillPlan)
    plan.spec, plan.device = spec, torch.device("meta")
    maximum = Mock(return_value=4098)
    plan.arena = NS(_closed=False, _prefill_graph_captured=False, cu_count=64,
                    all_reduce_int64=maximum)
    calls = []

    def launch(q, scale, ids, weights, w13, w2, *, x_bf16, out, launch_cap, **kwargs):
        n = x_bf16.shape[0]
        assert x_bf16.shape == out.shape == (n, 5120)
        assert ids.shape == weights.shape == (n, 6)
        start = min(len(calls) * 4096, live)
        assert x_bf16.storage_offset() == out.storage_offset() == start * 5120
        assert ids.storage_offset() == weights.storage_offset() == start * 6
        calls.append((launch_cap, n))

    plan._run_single_chunk = launch
    ctx = NS(batch_descriptor=NS(num_tokens=4098) if descriptor else None,
             additional_kwargs={"hcu_dsv41_pcp_replay_live_rows": live})
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(w4, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ex = object.__new__(w4._HummingExperts)
    ex.buffer = plan
    with torch.device("meta"):
        ex.l1 = torch.empty(spec.w13_n32_shape, dtype=torch.int32), torch.empty(56, 4608)
        ex.l2 = torch.empty(spec.w2_n32_shape, dtype=torch.int32), torch.empty(56, 5120)
        x = torch.empty(rows, 5120, dtype=torch.bfloat16)
        ex.run(torch.empty_like(x), x, torch.empty(rows, 6, dtype=torch.long), torch.empty(rows, 6))
    assert calls == [(4096, min(live, 4096)), (2, max(0, live - 4096))]
    if descriptor:
        maximum.assert_not_called()
    else:
        maximum.assert_called_once_with(rows, op_is_max=True)


def test_native_loader_after_failed_admission(worker, monkeypatch):
    method, _, _ = worker
    method.moe.hidden_dim, method.moe.intermediate_size_per_partition = 8, 8
    method.mega = NS(tile256_gate_up=lambda x: x)
    method.get_fused_moe_quant_config = Mock(return_value=object())
    method.experts_cls = Mock(return_value=NS())
    monkeypatch.setattr(w4, "MegaKernel", lambda prepare, experts: experts)
    monkeypatch.setattr(w4, "_layer_buffer", lambda *a: nullcontext(None))
    monkeypatch.setattr(w4, "pack_ct_hipc", lambda x: x.view(torch.int8))
    monkeypatch.setattr(w4, "_prepare_humming", lambda *a: pytest.fail("must not pack"))
    layer = NS(w13_weight_packed=torch.zeros((1, 16, 1), dtype=torch.int32),
               w2_weight_packed=torch.zeros((1, 8, 1), dtype=torch.int32),
               w13_weight_scale=torch.ones(1, 16, 1), w2_weight_scale=torch.ones(1, 8, 1),
               w13_weight_shape=torch.tensor([[8, 8]]), w2_weight_shape=torch.tensor([[8, 8]]),
               apply_router_weight_on_input=False, swiglu_limit=10.0,
               expert_map_manager=NS(num_fused_shared_experts=0))
    method._process_weights(layer)
    assert method._processed and method._packed.state == "ready"
    method.experts_cls.assert_called_once()
