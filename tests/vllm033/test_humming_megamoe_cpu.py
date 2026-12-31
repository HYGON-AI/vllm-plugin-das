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


@pytest.mark.parametrize("global_mode,group_mode,expected", [
    ("native", "humming", False),
    ("auto", "native", False),
    ("auto", "auto", True),
    ("auto", "humming", True),
    ("humming", "native", True),
])
def test_decode_respects_megamoe_backend(monkeypatch, global_mode, group_mode, expected):
    from hcu_vllm_das.quantization.ct_w4a8_method import _use_humming_decode

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_DSV41_HUMMING", global_mode)
    monkeypatch.setenv("HCU_DSV41_HUMMING_MEGAMOE", group_mode)
    cfg, moe = _decode_config()
    cfg.additional_config["hcu_dsv41_humming_decode"] = True
    assert _use_humming_decode(cfg, moe) is expected
    # A native override must bypass Decode-only topology checks as well.
    if not expected:
        cfg.parallel_config.enable_dbo = True
        assert not _use_humming_decode(cfg, moe)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not _use_humming_decode(cfg, moe)


def _decode_config():
    cfg = NS(additional_config={}, parallel_config=NS(
        expert_placement_strategy="linear", enable_dbo=False))
    parallel = NS(tp_size=1, pcp_size=1, dp_size=8, ep_size=8,
                  all2all_backend="deepep_low_latency")
    moe = NS(num_experts=384, moe_parallel_config=parallel)
    return cfg, moe


def test_decode_target_opt_in_and_draft_isolation(monkeypatch):
    from hcu_vllm_das.quantization.ct_w4a8_method import _use_humming_decode

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("HCU_DSV41_HUMMING", raising=False)
    monkeypatch.delenv("HCU_DSV41_HUMMING_MEGAMOE", raising=False)
    cfg, moe = _decode_config()
    assert not _use_humming_decode(cfg, moe)
    cfg.additional_config["hcu_dsv41_humming_decode"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        _use_humming_decode(cfg, moe)
    cfg.additional_config["hcu_dsv41_humming_decode"] = True
    assert _use_humming_decode(cfg, moe)
    assert not _use_humming_decode(cfg, NS(num_experts=128))
    cfg.parallel_config.expert_placement_strategy = "round_robin"
    with pytest.raises(ValueError, match="linear"):
        _use_humming_decode(cfg, moe)
    cfg.parallel_config.expert_placement_strategy = "linear"
    moe.moe_parallel_config.dp_size = 1
    with pytest.raises(ValueError, match="DP8"):
        _use_humming_decode(cfg, moe)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not _use_humming_decode(cfg, moe)


@pytest.mark.parametrize("rows", [0, 1, 6, 12, 18, 120, 144, 252, 256])
def test_decode_graph_keeps_physical_ids_and_enters_empty_rank(monkeypatch, rows):
    from hcu_vllm_das.moe.dsv41_humming_decode import DecodeExperts

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ex = object.__new__(DecodeExperts)
    ex.buffer, ex.l1, ex.l2 = Mock(), object(), object()
    ex.quant_config = NS(gemm1_clamp_limit=10.)
    ex._tuned = True
    ex.short_plan = None
    x = torch.zeros((rows, 5120), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    ids = torch.arange(rows * 6).reshape(rows, 6)
    weights = torch.ones(rows, 6)
    ex.run(out, x, ids, weights)
    from hcu_vllm_das.moe.dsv41_humming_decode import _launch_policy
    ex.buffer.forward.assert_called_once_with(
        x, ids, weights, ex.l1, ex.l2, out=out, activation_limit=10.,
        **_launch_policy(rows))


def test_decode_policy_covers_only_measured_buckets():
    from hcu_vllm_das.moe.dsv41_humming_decode import _launch_policy
    buckets = {6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
               144, 168, 192, 216, 240, 252}
    assert {i for i in range(257) if _launch_policy(i)} == buckets
    assert _launch_policy(6) == _launch_policy(12) == dict(
        tile_bm=16, w13_ctas=512, w2_ctas=512, gather_ctas=256, quant_ctas=192)
    assert _launch_policy(252) == dict(
        tile_bm=64, w13_ctas=1024, w2_ctas=1024, gather_ctas=64, quant_ctas=192)


@pytest.mark.parametrize("rows,capturing,uniform,tuned,short", [
    (6, True, True, True, True),
    (72, True, True, True, False),
    (84, True, True, True, False),
    (96, True, True, True, True),
    (120, True, True, True, True),
    (144, True, True, True, False),
    (0, True, True, True, False),
    (6, False, True, True, False),
    (6, True, False, True, False),
    (6, True, True, False, False),
])
def test_short_plan_only_for_uniform_graphs(monkeypatch, rows, capturing, uniform, tuned, short):
    from hcu_vllm_das.moe import dsv41_humming_decode as decode
    ex = object.__new__(decode.DecodeExperts)
    ex.buffer, ex.short_plan, ex.l1, ex.l2 = Mock(), Mock(), object(), object()
    ex._tuned = tuned
    ex.quant_config = NS(gemm1_clamp_limit=10.)
    sizes = torch.tensor([rows] * 7 + [rows if uniform else 0])
    ctx = NS(dp_metadata=NS(num_tokens_across_dp_cpu=sizes))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(decode, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(decode, "get_forward_context", lambda: ctx)
    ex.run(Mock(), NS(shape=(rows, 5120)), Mock(), Mock())
    assert ex.short_plan.forward.call_count == int(short)
    assert ex.buffer.forward.call_count == int(not short)
    if not tuned:
        assert "tile_bm" not in ex.buffer.forward.call_args.kwargs


def test_decode_plan_shared_and_closed_once(worker, monkeypatch):
    _, _, ep = worker
    ep.device_group, ep.destroy = object(), Mock()
    original = ep.destroy
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    factory, spec = Mock(), object()
    pool = factory.return_value
    pool.get_decode_plan.return_value = NS(device="cuda:0", spec=spec)
    for _ in range(2):
        assert w4._humming_plan(ep, "cuda:0", spec, factory, decode=True) is pool.get_decode_plan.return_value
    with pytest.raises(RuntimeError, match="incompatible"):
        w4._humming_plan(ep, "cuda:0", object(), factory, decode=True)
    pool.get_decode_plan.assert_called_once_with(spec)
    pool.get_prefill_plan.assert_not_called()
    ep.destroy()
    pool.close.assert_called_once_with()
    original.assert_called_once_with()


@pytest.mark.parametrize("copies", [1, 2, 4])
def test_c5_replica_ownership_and_primary_view(copies, monkeypatch):
    from hcu_vllm_das.moe.dsv41_humming_decode import _replicate

    weights = torch.arange(384).reshape(8, 48, 1)
    ep = NS(device_group=object())

    def gather(output, local, *, group):
        assert group is ep.device_group
        assert torch.equal(local, weights[ep.rank_in_group, :copies])
        output.copy_(weights[:, :copies].reshape(-1, 1))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    for rank in range(8):
        ep.rank_in_group = rank
        full = _replicate(ep, weights[rank], copies)
        assert torch.equal(full[:48], weights[rank])
        assert full[48:, 0].tolist() == [
            (rank ^ mask) * 48 + c for c, mask in enumerate((1, 2, 4, 3)[:copies])
        ]


@pytest.mark.parametrize("rows,uniform", [(6, True), (6, False), (12, True), (0, False)])
def test_c5_replicas_only_used_by_synchronized_six_row_graph(rows, uniform, monkeypatch):
    from hcu_vllm_das.moe import dsv41_humming_decode as decode

    ex = object.__new__(decode.DecodeExperts)
    ex.buffer, ex.short_plan, ex.l1, ex.l2 = Mock(), Mock(), object(), object()
    ex.c5 = Mock(), object(), object()
    ex._tuned = True
    ex.quant_config = NS(gemm1_clamp_limit=10.)
    monkeypatch.setattr(decode, "_uniform_graph", lambda _: uniform)
    ids = object()
    ex.run(Mock(), NS(shape=(rows, 5120)), ids, Mock())
    selected = ex.c5[0] if uniform and rows == 6 else ex.short_plan if uniform else ex.buffer
    assert sum(p.forward.call_count for p in (ex.buffer, ex.short_plan, ex.c5[0])) == 1
    args = selected.forward.call_args.args
    assert args[1] is ids
    assert args[3:5] == (ex.c5[1:] if selected is ex.c5[0] else (ex.l1, ex.l2))


@pytest.mark.parametrize("copies,reason", [
    ("invalid", "invalid literal"), ("3", "Expected 0"), ("4", "missing C5"),
])
def test_c5_local_errors_reach_vote(monkeypatch, copies, reason):
    from hcu_vllm_das.moe import dsv41_humming_decode as decode

    ep = NS(world_size=8, cpu_group=object())
    method = NS(_packed=NS(state="loaded"), moe=object())
    layer = NS(w13_weight_packed=NS(device="cuda:0"))
    monkeypatch.setenv("HUMMING_DSV41_C5_REPLICAS", copies)
    monkeypatch.setattr(decode, "_provider", Mock(return_value=(object(),)))
    monkeypatch.setattr(decode, "_check_c5_provider", Mock(side_effect=RuntimeError("missing C5")))

    def gather(votes, local, *, group):
        assert group is ep.cpu_group
        votes[:] = [(0, None)] * 7 + [local]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match=f"EP rank 7: .*{reason}"):
        decode._agree_provider(method, layer, ep)
    assert not hasattr(ep, "_hcu_c5_copies")


@pytest.mark.parametrize("peer", [(0, None), (4, None), (0, "missing C5")])
def test_decode_provider_peer_vote(monkeypatch, peer):
    from hcu_vllm_das.moe import dsv41_humming_decode as decode

    ep = NS(world_size=8, cpu_group=object())
    method = NS(_packed=NS(state="loaded"), moe=object())
    provider = object()
    monkeypatch.delenv("HUMMING_DSV41_C5_REPLICAS", raising=False)
    monkeypatch.setattr(decode, "_provider", Mock(return_value=provider))
    check = Mock()
    monkeypatch.setattr(decode, "_check_c5_provider", check)

    def gather(votes, local, *, group):
        assert group is ep.cpu_group
        votes[:] = [local] * 7 + [peer]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if peer[1]:
        with pytest.raises(RuntimeError, match="EP rank 7: missing C5"):
            decode._agree_provider(method, None, ep)
    elif peer[0]:
        with pytest.raises(ValueError, match="must agree"):
            decode._agree_provider(method, None, ep)
    else:
        assert decode._agree_provider(method, None, ep) == (provider, 0)
    check.assert_not_called()
