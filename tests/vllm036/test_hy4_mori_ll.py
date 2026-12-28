# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for HY4 MORI EP-LL. No MORI installation or process group needed."""
import sys
from contextlib import contextmanager
from operator import attrgetter
from types import SimpleNamespace as NS
from unittest.mock import Mock, sentinel

import pytest
import torch
from vllm.distributed.device_communicators.base_device_communicator import Cache

from hcu_vllm_das.moe import ct_w4a8_runtime as runtime
from hcu_vllm_das.moe import hy4_mori_ll as ll


FLAG = "HCU_VLLM_HY4_MORI_LL"


@pytest.fixture
def spec():
    parallel = NS(all2all_backend="deepep_low_latency", dp_size=16, pcp_size=1,
                  ep_size=16, ep_rank=0)
    moe = NS(moe_parallel_config=parallel, moe_backend="deep_gemm",
             apply_router_weight_on_input=False, num_experts=256, num_local_experts=16,
             experts_per_token=8, hidden_dim=6144, max_num_tokens=72)
    quant = NS(quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None)
    config = NS(model_config=NS(hf_config=NS(model_type="hy_v4")),
                kv_transfer_config=NS(kv_role="kv_consumer"),
                parallel_config=NS(use_ubatching=False, enable_fault_tolerance=False))
    return NS(moe=moe, parallel=parallel, quant=quant, config=config)


@pytest.mark.parametrize("value", [None, "0"])
@pytest.mark.parametrize("fault_tolerance", [False, True])
def test_native_ll_without_mori(monkeypatch, spec, value, fault_tolerance):
    if value is None:
        monkeypatch.delenv(FLAG, raising=False)
    else:
        monkeypatch.setenv(FLAG, value)
    monkeypatch.setitem(sys.modules, "mori", None)
    monkeypatch.setitem(sys.modules, ll.__name__, None)
    buffer = NS(
        low_latency_dispatch=lambda topk_weight, quant_type, quant_group_size, return_recv_hook: None,
        low_latency_combine=lambda out, return_recv_hook: None,
    )
    native = runtime.DeepEPLLPrepareAndFinalize(buffer, 72, 16)
    factory = Mock(return_value=native)
    monkeypatch.setattr(runtime, "native_make_prepare_finalize", factory)

    spec.config.parallel_config.enable_fault_tolerance = fault_tolerance
    config = spec.config if fault_tolerance else None
    result = runtime.make_prepare(spec.moe, spec.quant, None, config)
    assert spec.config.parallel_config.enable_fault_tolerance is fault_tolerance
    factory.assert_called_once()
    assert isinstance(result, runtime.HcuCTLLPrepareAndFinalize)
    assert result.buffer is buffer


@pytest.mark.parametrize("field,value,reason", [
    ("config.model_config.hf_config.model_type", "other", "only for HY4"),
    ("config.kv_transfer_config.kv_role", "kv_producer", "Decode"),
    ("config.parallel_config.use_ubatching", True, "no DBO"),
    ("config.parallel_config.enable_fault_tolerance", True, "--enable-fault-tolerance"),
    ("parallel.all2all_backend", "deepep_high_throughput", "DeepGEMM LL"),
    ("moe.moe_backend", "triton", "DeepGEMM LL"),
    ("parallel.dp_size", 8, "DP16"),
    ("parallel.pcp_size", 2, "PCP1"),
    ("parallel.ep_size", 8, "EP16"),
    ("moe.num_local_experts", 8, "contiguous"),
    ("moe.apply_router_weight_on_input", True, "output weighting"),
    ("moe.experts_per_token", 6, "top-8"),
    ("moe.hidden_dim", 7168, "contiguous"),
    ("quant.quant_dtype", torch.float16, "INT8"),
    ("quant.per_act_token_quant", False, "INT8"),
    ("quant.block_shape", (128, 128), "INT8"),
])
def test_reject_unsupported_config_before_ep_init(monkeypatch, spec, field, value, reason):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(ll, "get_ep_group", lambda: pytest.fail("unexpected EP init"))
    path, _, name = field.rpartition(".")
    monkeypatch.setattr(attrgetter(path)(spec), name, value)
    with pytest.raises(ValueError, match=reason):
        runtime.make_prepare(spec.moe, spec.quant, None, spec.config)


def test_reject_noncontiguous_expert_map(spec):
    with pytest.raises(ValueError, match="contiguous"):
        ll.make_mori_ll_prepare(spec.moe, spec.quant, (sentinel.mapping,), spec.config)


def test_factory_reuses_session_and_releases_op_before_communicator(monkeypatch, spec):
    monkeypatch.setenv(FLAG, "1")
    manager = NS(handle_cache=Cache())
    group = NS(world_size=16, rank_in_group=0, broadcast_object=Mock(return_value=sentinel.uid))
    monkeypatch.setattr(ll, "get_ep_group", lambda: group)
    monkeypatch.setattr(ll, "get_ep_all2all_manager", lambda ep: manager)
    monkeypatch.setattr(runtime, "native_make_prepare_finalize",
                        lambda **kw: pytest.fail("allocated a DeepEP buffer"))
    closed = []

    @contextmanager
    def resource(obj):
        try:
            yield obj
        finally:
            closed.append(obj)

    op = NS(world_size=16, max_tokens=72)
    comm = Mock()
    comm.get_unique_id.return_value = sentinel.uid
    comm.init.return_value = resource(sentinel.comm)
    plans = Mock()
    plans.EpLowLatencyDispatchPlan.describe.return_value = {"arenaBytes": 4096}
    api = NS(ep_plans=plans, EpLowLatencyConfig=Mock(return_value=sentinel.cfg),
             EpLowLatencyOp=Mock(return_value=resource(op)))
    monkeypatch.setitem(sys.modules, "mori.cco", NS(Communicator=comm))
    monkeypatch.setitem(sys.modules, "mori.ops.dispatch_combine_v2", api)

    def make():
        return runtime.make_prepare(spec.moe, spec.quant, None, spec.config)

    first, second = make(), make()
    assert isinstance(first, ll.MoriLLPrepareAndFinalize)
    assert first is not second
    assert first.session is second.session is manager._hy4_mori_session
    assert first.max_num_tokens_per_rank() == 72 and first.num_dispatchers() == 16
    assert first.activation_format == ll.mk.FusedMoEActivationFormat.BatchedExperts
    assert first.output_is_reduced() and first.topk_indices_dtype() == torch.int64
    group.broadcast_object.assert_called_once_with(sentinel.uid, src=0)
    api.EpLowLatencyConfig.assert_called_once_with(
        hidden_dim=6144, max_num_inp_token_per_rank=72,
        num_experts_per_rank=16, num_experts_per_token=8)
    api.EpLowLatencyOp.assert_called_once_with(sentinel.cfg, sentinel.comm)
    spec.moe.max_num_tokens = 64
    with pytest.raises(ValueError, match="capacity"):
        make()
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="partition"):
        make()
    assert not closed
    first.session.destroy()
    assert closed == [op, sentinel.comm]


@pytest.fixture
def session():
    def check_combine_output(*args, out):
        assert out.is_contiguous()

    op = Mock(max_tokens=72, world_size=16)
    op.low_latency_combine.side_effect = check_combine_output
    op.low_latency_dispatch.return_value = (
        (sentinel.data, sentinel.scales), sentinel.counts, sentinel.handle)
    return NS(op=op, pending=None)


@pytest.mark.parametrize("rows,dtype", [(0, torch.int32), (48, torch.int32), (54, torch.int64)])
def test_dispatch_and_weighted_combine(session, spec, rows, dtype):
    layer = ll.MoriLLPrepareAndFinalize(session)
    x = torch.zeros((6144, rows), dtype=torch.bfloat16).T
    ids = torch.arange(8 * rows, dtype=dtype).reshape(8, rows).T % 256
    weights = torch.arange(8 * rows, dtype=torch.float32).reshape(8, rows).T
    data, scales, meta, out_ids, out_weights = layer.prepare(
        x, weights, ids, 256, None, False, spec.quant)
    assert data is sentinel.data and scales is sentinel.scales
    assert meta.expert_num_tokens is sentinel.counts and meta.expert_num_tokens_cpu is None
    assert out_ids is None and out_weights is None

    dispatch = session.op.low_latency_dispatch
    dispatch.assert_called_once()
    a, idx, wt, capacity, experts = dispatch.call_args.args
    assert (capacity, experts) == (72, 256)
    assert dispatch.call_args.kwargs == {
        "quant_type": 1, "quant_group_size": 0, "fp8_round_scale": False,
    }
    assert a.is_contiguous() and idx.is_contiguous() and wt.is_contiguous()
    assert idx.dtype == torch.int64
    assert torch.equal(a, x) and torch.equal(idx, ids) and torch.equal(wt, weights)

    output = x.new_empty(x.shape)
    layer.finalize(output, sentinel.down, None, None, False, ll.TopKWeightAndReduceDelegate())
    session.op.low_latency_combine.assert_called_once_with(
        sentinel.down, idx, wt, sentinel.handle, out=output)
    assert session.pending is None


@pytest.mark.parametrize("dtype,weight_input,defer,reason", [
    (torch.float32, False, False, "integral"),
    (torch.int64, True, False, "weighting at combine"),
    (torch.int64, False, True, "INT8 dispatch"),
])
def test_invalid_prepare_leaves_session_idle(session, spec, dtype, weight_input, defer, reason):
    layer = ll.MoriLLPrepareAndFinalize(session)
    with pytest.raises(ValueError, match=reason):
        layer.prepare(torch.zeros(1, 6144, dtype=torch.bfloat16), torch.ones(1, 8),
                      torch.arange(8, dtype=dtype)[None], 256, None, weight_input,
                      spec.quant, defer_input_quant=defer)
    session.op.low_latency_dispatch.assert_not_called()
    assert session.pending is None


def test_no_interleaved_dispatch_or_unmatched_combine(session, spec):
    a, b = (ll.MoriLLPrepareAndFinalize(session) for _ in range(2))
    x = torch.zeros(1, 6144, dtype=torch.bfloat16)
    args = (x, torch.ones(1, 8), torch.arange(8)[None], 256, None, False, spec.quant)
    finish = (x, sentinel.down, None, None, False, ll.TopKWeightAndReduceDelegate())
    a.prepare(*args)
    with pytest.raises(RuntimeError, match="interleave"):
        b.prepare(*args)
    with pytest.raises(RuntimeError, match="no matching"):
        b.finalize(*finish)
    with pytest.raises(ValueError, match="weighting"):
        a.finalize(*finish[:-1], object())
    session.op.low_latency_combine.assert_not_called()
    a.finalize(*finish)
    with pytest.raises(RuntimeError, match="no matching"):
        a.finalize(*finish)
    b.prepare(*args)
    b.finalize(*finish)
    assert session.op.low_latency_dispatch.call_count == 2
    assert session.op.low_latency_combine.call_count == 2
