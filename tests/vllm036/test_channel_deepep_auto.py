# SPDX-License-Identifier: Apache-2.0
"""Opt-in HCU communication policy for packed channel experts."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode

from hcu_vllm_das import dspark_graph, dsv4_graph
from hcu_vllm_das.moe import deepep_auto
from hcu_vllm_das.quantization.channel_w4a8 import ChannelW4A8Config
from hcu_vllm_das.quantization.ct_w4a8 import HcuDSV41CTW4A8Config


@dataclass(frozen=True)
class Parallel:
    all2all_backend: str = "deepep_auto"


@dataclass(frozen=True)
class MoE:
    moe_parallel_config: Parallel = Parallel()
    max_num_tokens: int = 256


@pytest.mark.parametrize("width", [None, 0, 3, 5])
def test_auto_prepares_reserve_ll_first_without_changing_target(width):
    config = NS(scheduler_config=NS(max_num_seqs=8), speculative_config=(
        None if width is None else NS(num_speculative_tokens=width)))
    calls = []
    buffer = object()

    def prepare(moe, quant, tables, *, config):
        calls.append(moe)
        return NS(buffer=buffer, reset_before_dispatch=False)

    target = MoE()
    ht, ll, ht_pf, ll_pf = deepep_auto.prepare_w4a8_pair(
        config, target, object(), None, prepare)
    assert calls == [ll, ht]
    assert ll.max_num_tokens == 8 * (1 + (width or 0))
    assert ht.max_num_tokens == 256
    assert ll.moe_parallel_config.all2all_backend == "deepep_low_latency"
    assert ht.moe_parallel_config.all2all_backend == "deepep_high_throughput"
    assert ll_pf.reset_before_dispatch and not ht_pf.reset_before_dispatch
    assert target.moe_parallel_config.all2all_backend == "deepep_auto"


def test_auto_rejects_independent_buffers_before_packing():
    config = NS(scheduler_config=NS(max_num_seqs=8), speculative_config=None)
    with pytest.raises(RuntimeError, match="share"):
        deepep_auto.prepare_w4a8_pair(
            config, MoE(), object(), None, lambda *a, **k: NS(buffer=object()))


@pytest.mark.parametrize("cls,model", [
    (ChannelW4A8Config, "glm_loop"), (HcuDSV41CTW4A8Config, "deepseek_v41"),
])
@pytest.mark.parametrize("backend", [
    "deepep_auto", "allgather_reducescatter", "deepep_low_latency", "deepep_high_throughput",
])
def test_capture_owner_only_on_explicit_auto(cls, model, backend):
    cfg = NS(quant_config=object.__new__(cls), model_config=NS(hf_config=NS(model_type=model)),
             parallel_config=NS(all2all_backend=backend))
    assert dsv4_graph.matches(cfg) is (backend == "deepep_auto")
    cfg.quant_config = None
    assert not dsv4_graph.matches(cfg)


def test_v41_auto_draft_has_separate_agrs_graph_scope():
    p = NS(tensor_parallel_size=1, pipeline_parallel_size=1, prefill_context_parallel_size=1,
           decode_context_parallel_size=1, data_parallel_size=8, enable_expert_parallel=True,
           all2all_backend="deepep_auto")
    cfg = NS(quant_config=object.__new__(HcuDSV41CTW4A8Config),
             model_config=NS(hf_config=NS(model_type="deepseek_v41")),
             parallel_config=p, speculative_config=NS(method="dspark"))
    assert dspark_graph.native_decode_dspark(cfg)
    cfg.quant_config = None
    assert not dspark_graph.native_decode_dspark(cfg)


def test_auto_target_survives_private_draft_construction(monkeypatch):
    from hcu_vllm_das import dspark_agrs

    p = NS(tensor_parallel_size=1, pipeline_parallel_size=1, prefill_context_parallel_size=1,
           decode_context_parallel_size=1, data_parallel_size=8, enable_expert_parallel=True,
           all2all_backend="deepep_auto", enable_eplb=False, enable_elastic_ep=False,
           enable_dbo=False)
    model = NS(hf_config=NS(model_type="deepseek_v41"), enforce_eager=False)
    cfg = NS(quant_config=object.__new__(HcuDSV41CTW4A8Config),
             model_config=model, parallel_config=p, lora_config=None,
             scheduler_config=NS(max_num_seqs=4, max_num_batched_tokens=64),
             kernel_config=NS(monokernel=False, moe_backend="deep_gemm"),
             speculative_config=NS(method="dspark", draft_model_config=model,
                                   target_parallel_config=p, num_speculative_tokens=5))
    monkeypatch.setattr(dspark_agrs, "uses_gpu_model_runner", lambda _: True)
    monkeypatch.setattr(dspark_graph, "validate_graph_capacity", lambda _: None)
    draft = dspark_agrs.draft_config(cfg)
    assert dspark_graph.native_decode_dspark(draft)
    assert draft.parallel_config.all2all_backend == "allgather_reducescatter"
    assert p.all2all_backend == "deepep_auto"
    assert not dsv4_graph.matches(draft)
    dspark_agrs._metadata(draft)["quant"] = "channel_fp8"
    assert not dspark_graph.native_decode_dspark(draft)
    draft.additional_config.clear()
    assert not dspark_graph.native_decode_dspark(draft)


def test_master_and_capture_guards_precede_communication(monkeypatch):
    from hcu_adapter.infra import hcu_env

    cfg = NS(parallel_config=NS(), compilation_config=NS(
        cudagraph_mode=CUDAGraphMode.PIECEWISE, use_breakable_cudagraph=False))
    moe = NS(moe_parallel_config=NS())
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: False)
    with pytest.raises(ValueError, match="custom ops disabled"):
        deepep_auto.validate_channel_auto(cfg, moe)
    monkeypatch.setattr(hcu_env, "vllm_custom_ops_allowed", lambda: True)
    monkeypatch.setattr(dsv4_graph, "matches", lambda _: True)
    monkeypatch.setattr(deepep_auto, "uses_gpu_model_runner", lambda _: True)
    with pytest.raises(ValueError, match="breakable PIECEWISE"):
        deepep_auto.validate_channel_auto(cfg, moe)


def test_piecewise_only_uses_synchronized_capture_buckets():
    ctx = NS(cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
    choose = deepep_auto.use_low_latency
    assert not choose(ctx, 24, token_rows=6, piecewise_buckets=True)
    with dsv4_graph.capture_scope(CUDAGraphMode.PIECEWISE):
        assert not choose(ctx, 24, token_rows=6)
        assert choose(ctx, 24, token_rows=24, piecewise_buckets=True)
        assert not choose(ctx, 24, token_rows=32, piecewise_buckets=True)
        with pytest.raises(ValueError, match="bucket"):
            choose(ctx, 24, token_rows=None, piecewise_buckets=True)


def test_graph_switches_with_one_storage_and_no_runtime_repacking(monkeypatch):
    from hcu_vllm_das.quantization.dsv4_slimquant_weights import WeightBundle

    pf = NS(topk_indices_dtype=lambda: torch.int64)
    def delegate(name):
        return NS(prepare_finalize=pf, fused_experts=object(), output_is_reduced=lambda: True,
                  apply=lambda x, w1, w2: (name, w1.data_ptr(), w2.data_ptr()))
    bundle = WeightBundle(*(torch.empty(1) for _ in range(4)))
    kernel = deepep_auto.DeepEPAutoKernel(
        delegate("HT"), delegate("LL"), bundle, bundle, 8, full_decode_only=True)
    ctx = NS(batch_descriptor=None, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(deepep_auto, "get_forward_context", lambda: ctx)
    for mode, name in [(CUDAGraphMode.PIECEWISE, "HT"), (CUDAGraphMode.FULL, "LL"),
                       (CUDAGraphMode.NONE, "HT"), (CUDAGraphMode.FULL, "LL")]:
        with dsv4_graph.capture_scope(mode):
            assert kernel.apply(torch.empty(4, 16), bundle.w1, bundle.w2) == (
                name, bundle.w1.data_ptr(), bundle.w2.data_ptr())
