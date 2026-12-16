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
    from hcu_vllm_das import dspark_backend
    from vllm.model_executor.layers.fused_moe import all2all_utils

    for name in ("is_ll_layered_opt_enabled", "is_ll_layered_develop_enabled"):
        monkeypatch.setattr(deep_ep.Buffer, name, lambda _n: False)
    native = manager(8)
    runtime = NS(layout=0)
    runtime.get_low_latency_layout_num_experts = lambda: runtime.layout
    runtime.set_low_latency_layout_num_experts = lambda x: setattr(runtime, "layout", x)
    buf = NS(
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

    def register(experts):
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
    assert buf.clean_low_latency_buffer.call_count == 2
    buf.clean_low_latency_buffer.assert_called_with(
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
    buf.set_low_latency_layout_num_experts.side_effect = buf.runtime.set_low_latency_layout_num_experts
    target()
    target()
    buf.clean_low_latency_buffer.assert_called_once()
