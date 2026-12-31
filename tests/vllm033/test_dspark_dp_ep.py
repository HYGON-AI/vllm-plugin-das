# SPDX-License-Identifier: Apache-2.0
"""DSpark group-derived buffer geometry and admission contracts."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from hcu_vllm_das import dspark_graph, dspark_ll
from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager


def config(width):
    return NS(
        model_config=NS(hf_config=NS(model_type="deepseek_v41")),
        speculative_config=NS(method="dspark"),
        parallel_config=NS(
            tensor_parallel_size=1, prefill_context_parallel_size=1,
            pipeline_parallel_size=1, decode_context_parallel_size=1,
            data_parallel_size=width, enable_expert_parallel=True,
            all2all_backend="deepep_low_latency"),
    )


@pytest.mark.parametrize("width", [2, 4, 8, 16])
def test_graph_policy_uses_dp_membership(width):
    cfg = config(width)
    assert dspark_graph.native_decode_dspark(cfg)
    cfg.speculative_config.target_parallel_config = cfg.parallel_config
    cfg.parallel_config = NS()
    assert dspark_graph.native_decode_dspark(cfg)


@pytest.mark.parametrize("field,value", [
    ("data_parallel_size", 0), ("data_parallel_size", 1),
    ("data_parallel_size", True), ("tensor_parallel_size", 2),
    ("prefill_context_parallel_size", 2), ("decode_context_parallel_size", 2),
    ("enable_expert_parallel", False), ("all2all_backend", "allgather_reducescatter"),
])
def test_graph_policy_rejects_other_execution_contracts(field, value):
    cfg = config(4)
    setattr(cfg.parallel_config, field, value)
    assert not dspark_graph.native_decode_dspark(cfg)


def manager(width):
    return Mock(spec=DeepEPLLAll2AllManager, world_size=width,
                dp_world_size=width, internode=False, support_fault_tolerance=False)


@pytest.mark.parametrize("width", [2, 4, 8])
def test_target_and_draft_share_one_native_buffer(width, monkeypatch):
    import deep_ep
    probes = []
    for name in ("is_ll_layered_opt_enabled", "is_ll_layered_develop_enabled"):
        monkeypatch.setattr(deep_ep.Buffer, name, lambda n: probes.append(n) or False)
    native = manager(width)
    shared = dspark_ll.SharedIPCManager(native, 256)
    handles = []
    for experts in (384, 128, 384):
        handles.append(shared.get_handle(dict(
            max_num_tokens_per_dp_rank=256, token_hidden_size=5120,
            num_ep_ranks=width, num_global_experts=experts,
            num_local_experts=experts // width)))
    assert probes == [width, width]
    assert handles[0] is handles[1] is handles[2]
    assert all(call.args[0] == dict(
        max_num_tokens_per_dp_rank=256, token_hidden_size=5120,
        num_ep_ranks=width, num_global_experts=384,
        num_local_experts=384 // width) for call in native.get_handle.call_args_list)
    with pytest.raises(ValueError, match="geometry"):
        shared.get_handle(dict(max_num_tokens_per_dp_rank=256, token_hidden_size=5120,
                               num_ep_ranks=width * 2, num_global_experts=128,
                               num_local_experts=128 // width))


@pytest.mark.parametrize("field,value,error", [
    ("world_size", 3, "matching"), ("dp_world_size", 8, "matching"),
    ("internode", True, "matching"), ("support_fault_tolerance", True, "matching"),
])
def test_shared_buffer_keeps_ownership_checks(field, value, error):
    native = manager(4)
    setattr(native, field, value)
    with pytest.raises(ValueError, match=error):
        dspark_ll.SharedIPCManager(native, 256)


def test_unshardable_experts_rejected():
    with pytest.raises(ValueError, match="evenly sharded"):
        dspark_ll.SharedIPCManager(manager(3), 256)


@pytest.fixture
def ipc_owner(monkeypatch):
    import deep_ep
    import torch
    from hcu_vllm_das import dspark_backend
    from vllm.model_executor.layers.fused_moe import all2all_utils

    for name in ("is_ll_layered_opt_enabled", "is_ll_layered_develop_enabled"):
        monkeypatch.setattr(deep_ep.Buffer, name, lambda _n: False)
    native = manager(8)
    native.cpu_group = object()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    runtime = NS(layout=0)
    runtime.get_low_latency_layout_num_experts = lambda: runtime.layout
    runtime.set_low_latency_layout_num_experts = lambda x: setattr(runtime, "layout", x)
    buf = Mock(
        num_rdma_bytes=4096,
        get_low_latency_rdma_size_hint=Mock(return_value=4096),
        runtime=runtime,
        set_low_latency_layout_num_experts=Mock(side_effect=runtime.set_low_latency_layout_num_experts),
        get_low_latency_layout_num_experts=runtime.get_low_latency_layout_num_experts,
        clean_low_latency_buffer=Mock(),
    )
    native.get_handle.return_value = buf
    monkeypatch.setattr(dspark_backend, "native_draft_ll_requested", lambda _: True)
    monkeypatch.setattr(dspark_graph, "token_capacity", lambda _: NS(query_rows=256))
    monkeypatch.setattr(all2all_utils, "get_ep_all2all_manager", lambda: native)
    cfg = config(8)
    cfg.model_config.hf_text_config = NS(
        hidden_size=5120, n_routed_experts=384, num_experts_per_tok=6,
        dspark_n_routed_experts=128, dspark_num_experts_per_tok=3, num_hidden_layers=40)

    def register(experts, *, model_type="deepseek_v41"):
        cfg.model_config.hf_config.model_type = model_type
        model = Mock()
        assert dspark_ll.install_model_entry_reset(model, cfg, experts)
        hook = model.register_forward_pre_hook.call_args.args[0]
        return lambda: hook(model, ())

    return register, native, buf


@pytest.mark.parametrize("order", [(128, 384), (384, 128)])
def test_target_and_draft_pin_one_shared_layout(ipc_owner, order):
    register, native, buf = ipc_owner
    a, b = map(register, order)
    for _ in range(3):
        a()
        b()
    assert native.get_handle.call_count == 2
    buf.set_low_latency_layout_num_experts.assert_called_once_with(384)
    buf.clean_low_latency_buffer.assert_called_once_with(
        256, 5120, 384, quant_group_size=0, num_topk=6)


@pytest.mark.parametrize("wrapper", [True, False])
@pytest.mark.parametrize("method", ["set", "get"])
def test_partial_deepep_api_keeps_original_entry_clean(ipc_owner, wrapper, method):
    register, native, buf = ipc_owner
    delattr(buf if wrapper else buf.runtime, method + "_low_latency_layout_num_experts")
    draft = register(128)
    for _ in range(3):
        draft()
    native.get_handle.assert_called_once()
    assert buf.runtime.layout == 0
    assert buf.clean_low_latency_buffer.call_count == 3
    buf.clean_low_latency_buffer.assert_called_with(
        256, 5120, 128, quant_group_size=0, num_topk=3)


@pytest.mark.parametrize("failure", ["ignored", "error", "clean"])
def test_failed_setup_does_not_skip_the_initial_clean(ipc_owner, failure):
    register, _, buf = ipc_owner
    target = register(384)
    if failure == "ignored":
        buf.set_low_latency_layout_num_experts.side_effect = None
    elif failure == "error":
        buf.set_low_latency_layout_num_experts.side_effect = RuntimeError("DeepEP failed")
    else:
        buf.clean_low_latency_buffer.side_effect = RuntimeError("DeepEP failed")
    with pytest.raises(RuntimeError, match="DeepEP"):
        target()
    buf.clean_low_latency_buffer.reset_mock(side_effect=True)
    if failure == "clean":
        with pytest.raises(RuntimeError, match="rebuild"):
            target()
        buf.clean_low_latency_buffer.assert_not_called()
        return
    buf.set_low_latency_layout_num_experts.side_effect = buf.runtime.set_low_latency_layout_num_experts
    target()
    target()
    buf.clean_low_latency_buffer.assert_called_once()


@pytest.mark.parametrize("width", [2, 4])
def test_non_ep8_keeps_per_entry_reset(ipc_owner, width):
    register, native, buf = ipc_owner
    native.world_size = native.dp_world_size = width
    target, draft = register(384), register(128)
    for _ in range(2):
        target()
        draft()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    assert [args[2] for args, _ in buf.clean_low_latency_buffer.call_args_list] == [
        384, 128, 384, 128,
    ]


def test_capture_first_keeps_both_entries_on_original_layout(ipc_owner, monkeypatch):
    import torch

    register, _, buf = ipc_owner
    target, draft = register(384), register(128)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    draft()
    # The draft graph now addresses the 128-expert layout. A later eager
    # target must not silently change those offsets for future replays.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    target()
    draft()
    target()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    assert [args[2] for args, _ in buf.clean_low_latency_buffer.call_args_list] == [
        128, 384, 128, 384,
    ]


def test_shared_layout_does_not_overwrite_another_owner(ipc_owner):
    register, _, buf = ipc_owner
    buf.runtime.layout = 512
    with pytest.raises(RuntimeError, match="layout"):
        register(384)()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_not_called()


def test_disagreeing_wrapper_cannot_skip_clean(ipc_owner):
    register, _, buf = ipc_owner
    buf.get_low_latency_layout_num_experts = lambda: 384
    with pytest.raises(RuntimeError, match="layout"):
        register(128)()
    buf.clean_low_latency_buffer.assert_not_called()


def _peer_vote(*, capacity=256, can_pin=False, can_fallback=True, capturing=False):
    """Reduce the local eligibility vote with one differing EP peer."""
    import torch

    def reduce(local, *, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        peer = local.new_tensor([can_pin, capacity, -capacity,
                                 can_fallback and not capturing, can_fallback and capturing])
        torch.minimum(local, peer, out=local)

    return reduce


@pytest.mark.parametrize("reason", ["capacity", "peer", "no_runtime"])
def test_whole_group_falls_back_for_incompatible_buffer(ipc_owner, reason):
    import torch

    register, native, buf = ipc_owner
    vote = torch.distributed.all_reduce
    if reason == "capacity":
        buf.num_rdma_bytes -= 1
    elif reason == "no_runtime":
        del buf.runtime
    else:
        vote.side_effect = _peer_vote()
    target, draft = register(384), register(128)
    target()
    draft()
    target()
    draft()
    assert vote.call_count == 1
    assert vote.call_args.kwargs["group"] is native.cpu_group
    buf.set_low_latency_layout_num_experts.assert_not_called()
    assert [args[2] for args, _ in buf.clean_low_latency_buffer.call_args_list] == [
        384, 128, 384, 128,
    ]


@pytest.mark.parametrize("other_capacity", [128, 512])
@pytest.mark.parametrize("mode", ["fixed", "legacy", "capture"])
def test_peer_capacity_mismatch_stops_before_setter_or_clean(
        ipc_owner, monkeypatch, other_capacity, mode):
    import torch

    register, _, buf = ipc_owner
    if mode == "legacy":
        del buf.runtime.set_low_latency_layout_num_experts
    if mode == "capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    torch.distributed.all_reduce.side_effect = _peer_vote(
        capacity=other_capacity, can_pin=mode == "fixed", capturing=mode == "capture")
    with pytest.raises(RuntimeError, match="capacity"):
        register(128)()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_not_called()


def test_mixed_capture_cannot_enter_clean(ipc_owner):
    import torch

    register, _, buf = ipc_owner
    torch.distributed.all_reduce.side_effect = _peer_vote(capturing=True)
    with pytest.raises(RuntimeError, match="layout"):
        register(384)()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_not_called()


@pytest.mark.parametrize("retry", ["capture", "missing_api"])
def test_partial_pin_cannot_fall_back_on_retry(ipc_owner, monkeypatch, retry):
    import torch

    register, _, buf = ipc_owner
    target, draft = register(384), register(128)
    vote = torch.distributed.all_reduce

    def reject_peer(flag, **_):
        if vote.call_count == 2:
            flag.zero_()

    vote.side_effect = reject_peer
    with pytest.raises(RuntimeError, match="DeepEP"):
        target()
    assert buf.runtime.layout == 384
    with monkeypatch.context() as mp:
        if retry == "capture":
            mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        else:
            # Lost readback must not make a partially pinned buffer look new.
            mp.delattr(buf, "get_low_latency_layout_num_experts")
            mp.delattr(buf.runtime, "get_low_latency_layout_num_experts")
        with pytest.raises(RuntimeError, match="layout"):
            draft()
    buf.clean_low_latency_buffer.assert_not_called()
    # A fresh eager vote and readback can recover the same native buffer.
    for _ in range(2):
        draft()
        target()
    assert vote.call_count == 6
    buf.set_low_latency_layout_num_experts.assert_called_once_with(384)
    assert [args[2] for args, _ in buf.clean_low_latency_buffer.call_args_list] == [384]


@pytest.mark.parametrize("side", ["wrapper", "runtime", "peer"])
def test_fallback_rejects_any_preexisting_layout(ipc_owner, side):
    import torch

    register, _, buf = ipc_owner
    if side == "peer":
        torch.distributed.all_reduce.side_effect = _peer_vote(can_fallback=False)
    else:
        buf.runtime.layout = 384
        delattr(buf if side == "runtime" else buf.runtime,
                "get_low_latency_layout_num_experts")
    with pytest.raises(RuntimeError, match="layout"):
        register(128)()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_not_called()


def test_new_wrapper_on_legacy_runtime_falls_back(ipc_owner):
    register, _, buf = ipc_owner
    del buf.runtime.get_low_latency_layout_num_experts
    del buf.runtime.set_low_latency_layout_num_experts
    buf.get_low_latency_layout_num_experts = (
        lambda: buf.runtime.get_low_latency_layout_num_experts())
    draft = register(128)
    draft()
    draft()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    assert buf.clean_low_latency_buffer.call_count == 2


def test_unrelated_getter_error_stops_before_mutation(ipc_owner):
    register, _, buf = ipc_owner
    del buf.runtime.get_low_latency_layout_num_experts
    buf.get_low_latency_layout_num_experts = lambda: buf.runtime.broken_property
    with pytest.raises(RuntimeError, match="EP rank"):
        register(384)()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_not_called()


def test_rejected_existing_layout_survives_loss_of_readback(ipc_owner, monkeypatch):
    import torch

    register, _, buf = ipc_owner
    draft = register(128)
    buf.runtime.layout = 384
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="layout"):
        draft()
    del buf.get_low_latency_layout_num_experts
    del buf.runtime.get_low_latency_layout_num_experts
    with pytest.raises(RuntimeError, match="layout"):
        draft()
    buf.clean_low_latency_buffer.assert_not_called()


def test_peer_readback_failure_stops_before_device_barrier(ipc_owner):
    import torch

    register, _, buf = ipc_owner
    vote = torch.distributed.all_reduce

    def fail_on_readback(flag, **_):
        if vote.call_count == 2:
            flag.fill_(-1)

    vote.side_effect = fail_on_readback
    with pytest.raises(RuntimeError, match="EP rank"):
        register(384)()
    buf.clean_low_latency_buffer.assert_not_called()


def test_warmed_graph_does_not_repeat_setup_or_clean(ipc_owner, monkeypatch):
    import torch

    register, _, buf = ipc_owner
    target, draft = register(384), register(128)
    target()
    draft()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for _ in range(3):
        draft()
        target()
    assert torch.distributed.all_reduce.call_count == 3
    buf.clean_low_latency_buffer.assert_called_once()
    buf.set_low_latency_layout_num_experts.assert_called_once_with(384)


def test_other_model_with_matching_expert_counts_retains_resets(ipc_owner):
    register, _, buf = ipc_owner
    target = register(384, model_type="deepseek_v4")
    target()
    target()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    assert buf.clean_low_latency_buffer.call_count == 2


def test_existing_compatible_layout_is_verified_without_repinning(ipc_owner):
    register, _, buf = ipc_owner
    buf.runtime.layout = 384
    draft = register(128)
    draft()
    draft()
    buf.set_low_latency_layout_num_experts.assert_not_called()
    buf.clean_low_latency_buffer.assert_called_once_with(
        256, 5120, 384, quant_group_size=0, num_topk=6)


@pytest.mark.parametrize("legacy", [False, True])
def test_reusing_live_buffer_with_different_capacity_is_rejected(ipc_owner, legacy):
    register, native, buf = ipc_owner
    if legacy:
        buf.num_rdma_bytes -= 1
    register(384)()
    with pytest.raises(RuntimeError, match="geometry"):
        dspark_ll._pin_shared_layout(buf, 384, 512, native.cpu_group)
    assert buf.set_low_latency_layout_num_experts.call_count == int(not legacy)
    buf.clean_low_latency_buffer.assert_called_once()


def test_layout_cache_does_not_own_the_native_buffer(ipc_owner):
    import gc
    import weakref

    _, native, buf = ipc_owner
    other = Mock(wraps=buf, num_rdma_bytes=buf.num_rdma_bytes)
    assert dspark_ll._pin_shared_layout(other, 384, 256, native.cpu_group)
    ref = weakref.ref(other)
    del other
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("retry_experts", [384, 128])
def test_failed_initial_clean_cannot_become_capture_ready(
        ipc_owner, monkeypatch, retry_experts):
    """Pin readback alone cannot make the first clean safe to omit."""
    import torch

    register, _, buf = ipc_owner
    hooks = {n: register(n) for n in (384, 128)}
    buf.clean_low_latency_buffer.side_effect = RuntimeError("before enqueue")
    with pytest.raises(RuntimeError):
        hooks[384]()
    assert buf.runtime.layout == 384
    buf.clean_low_latency_buffer.reset_mock(side_effect=True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="layout|rebuild"):
        hooks[retry_experts]()
    buf.clean_low_latency_buffer.assert_not_called()


@pytest.mark.parametrize("order", [(384, 128), (128, 384)])
def test_shared_buffer_is_not_reinitialized_inside_second_model_graph(
        ipc_owner, monkeypatch, order):
    import torch

    register, _, buf = ipc_owner
    first, second = map(register, order)
    first()
    buf.clean_low_latency_buffer.reset_mock()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    second()
    second()
    buf.clean_low_latency_buffer.assert_not_called()


def test_peer_failed_first_clean_cannot_become_locally_ready(ipc_owner):
    import torch

    register, _, buf = ipc_owner
    vote = torch.distributed.all_reduce
    target = register(384)

    def fail_after_clean(flag, **_):
        if buf.clean_low_latency_buffer.called:
            flag.fill_(-1)

    vote.side_effect = fail_after_clean
    with pytest.raises(RuntimeError, match="EP rank|rebuild"):
        target()
    # A successful local clean must not let either entry skip a peer failure.
    vote.reset_mock(side_effect=True)
    for retry in (target, register(128)):
        with pytest.raises(RuntimeError, match="rebuild"):
            retry()
    vote.assert_not_called()
    buf.clean_low_latency_buffer.assert_called_once()


def _dp8_frontend():
    from collections import Counter
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    client = object.__new__(DPLBAsyncMPClient)
    cfg = client.vllm_config = config(8)
    cfg.use_v2_model_runner = True
    cfg.model_config.quantization = "hcu_dsv41_ct_w4a8"
    cfg.model_config.hf_config.text_config = NS(n_routed_experts=384)
    cfg.speculative_config.num_speculative_tokens = 5
    p = cfg.parallel_config
    p.data_parallel_size_local = 8
    p.enable_eplb = p.enable_dbo = False
    p.data_parallel_external_lb = p.data_parallel_hybrid_lb = False
    client.client_count = 1
    client.core_engines = list(range(8))
    client.reqs_in_flight = {}
    client.engine_inflight = Counter()
    client.streaming_reqs = set()
    client.eng_start_index = 0
    client.lb_engines = [[0, 0, 0.0] for _ in range(8)]
    client.lb_engines[4][1] = 2
    return client


def test_dp8_exact_load_preserves_core_affinity(monkeypatch):
    client = _dp8_frontend()
    cls = type(client)
    original = cls.get_core_engine_for_request
    monkeypatch.setattr(cls, "get_core_engine_for_request", original)
    monkeypatch.setattr(dspark_graph, "_dp_route", None)
    dspark_graph._install_exact_dp()
    route = cls.get_core_engine_for_request
    assert route.__wrapped__ is original
    dspark_graph._install_exact_dp()
    assert cls.get_core_engine_for_request is route

    def request(i, rank=None):
        return NS(request_id=str(i), data_parallel_rank=rank, pooling_params=None, resumable=False)

    snapshot = client.lb_engines
    for i in range(16):
        assert client.get_core_engine_for_request(request(i)) == i % 8
        assert client.lb_engines is snapshot
    assert client.get_core_engine_for_request(request(16, 2)) == 2
    assert client.get_core_engine_for_request(request(16)) == 2
    assert client.engine_inflight[2] == 3

    # Under KV pressure Core must retain the coordinator's queue penalty.
    client = _dp8_frontend()
    client.lb_engines[0] = [1, 0, 0.9]
    assert client.get_core_engine_for_request(request(17)) == 1

    # Multiple frontends require Core's shared coordinator counts.
    client = _dp8_frontend()
    client.client_count = 2
    client.lb_engines[0] = [0, 1, 0.0]
    assert client.get_core_engine_for_request(request(18)) == 1


def test_exact_load_preserves_foreign_route(monkeypatch):
    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    def custom_route(client, request):
        return 3

    monkeypatch.setattr(DPLBAsyncMPClient, "get_core_engine_for_request", custom_route)
    monkeypatch.setattr(dspark_graph, "_dp_route", None)
    dspark_graph._install_exact_dp()
    assert DPLBAsyncMPClient.get_core_engine_for_request is custom_route
    assert dspark_graph._dp_route is None


@pytest.mark.parametrize("path,value", [
    ("client_count", 2),
    ("vllm_config.parallel_config.data_parallel_size_local", 4),
    ("vllm_config.parallel_config.enable_dbo", True),
    ("vllm_config.parallel_config.enable_eplb", True),
    ("vllm_config.parallel_config.data_parallel_external_lb", True),
    ("vllm_config.parallel_config.data_parallel_hybrid_lb", True),
    ("vllm_config.model_config.hf_config.model_type", "deepseek_v4"),
    ("vllm_config.model_config.hf_config.text_config.n_routed_experts", 256),
    ("vllm_config.model_config.quantization", "fp8"),
    ("vllm_config.speculative_config.num_speculative_tokens", 3),
    ("vllm_config.use_v2_model_runner", False),
])
def test_exact_load_requires_local_v41_dp8(path, value):
    client = _dp8_frontend()
    assert dspark_graph._supports_exact_dp(client)
    target = client
    *fields, name = path.split(".")
    for field in fields:
        target = getattr(target, field)
    setattr(target, name, value)
    assert not dspark_graph._supports_exact_dp(client)
