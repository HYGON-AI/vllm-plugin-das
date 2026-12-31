"""Keep the V4 draft transport private and qualify its target topology."""

from types import SimpleNamespace

import pytest

from hcu_vllm_das import dspark_agrs, dspark_graph
from hcu_vllm_das.quantization.dsv4_channel_fp8 import HcuDSV4ChannelFP8Config
from vllm.config import CUDAGraphMode


@pytest.mark.parametrize("prepare_cls", [
    dspark_agrs.HcuCTAgRsPrepareAndFinalize,
    dspark_agrs.HcuChannelFP8AgRsPrepareAndFinalize,
])
def test_draft_binds_reviewed_native_collectives_per_instance(prepare_cls):
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep

    # Check the actual Core implementation before a multi-node checkpoint load.
    original = naive_dp_ep.get_ep_group
    managers = [SimpleNamespace(world_size=8) for _ in range(2)]
    instances = [prepare_cls(manager) for manager in managers]
    for instance, manager in zip(instances, managers):
        for name in ("_native_prepare", "finalize", "_allocate_combine_input"):
            method = getattr(instance, name)
            assert method.__self__ is instance
            assert method.__func__.__globals__["get_ep_group"]() is manager
    assert naive_dp_ep.get_ep_group is original


def test_draft_rejects_unreviewed_native_implementation(monkeypatch):
    native = dspark_agrs.MoEPrepareAndFinalizeNaiveDPEPModular

    def unreviewed(self, *args, **kwargs):
        raise AssertionError("unexpected native dispatch")

    monkeypatch.setattr(native, "prepare", unreviewed)
    with pytest.raises(RuntimeError, match="native modular PF source changed: prepare"):
        dspark_agrs.HcuChannelFP8AgRsPrepareAndFinalize(SimpleNamespace(world_size=8))


def dspark_config():
    return SimpleNamespace(
        quant_config=HcuDSV4ChannelFP8Config.from_config({
            "quant_method": "compressed-tensors", "format": "float-quantized",
            "config_groups": {"group_0": {
                "targets": ["Linear"],
                "weights": {"type": "float", "num_bits": 8, "strategy": "channel",
                            "symmetric": True, "dynamic": False},
                "input_activations": {"type": "float", "num_bits": 8,
                                      "strategy": "token", "symmetric": True,
                                      "dynamic": True},
            }},
        }),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"), enforce_eager=False,
        ),
        speculative_config=SimpleNamespace(
            method="dspark", num_speculative_tokens=7,
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v4", sample_from_anchor=True),
                enforce_eager=False,
            ),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            data_parallel_size=8, enable_expert_parallel=True,
            all2all_backend="deepep_auto", enable_eplb=False,
            enable_elastic_ep=False, enable_dbo=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[8, 64, 512],
        ),
        kernel_config=SimpleNamespace(moe_backend="deep_gemm", monokernel=False),
        lora_config=None, use_v2_model_runner=True, additional_config={"retained": 1},
    )


def v41_channel_config():
    from hcu_vllm_das.quantization.dsv41_channel_fp8 import HcuDSV41ChannelFP8Config

    cfg = dspark_config()
    cfg.quant_config = object.__new__(HcuDSV41ChannelFP8Config)
    cfg.model_config.hf_config.model_type = "deepseek_v41"
    cfg.speculative_config.draft_model_config.hf_config.model_type = "deepseek_v41_text"
    cfg.parallel_config.all2all_backend = "allgather_reducescatter"
    return cfg


@pytest.mark.parametrize("target,override", [
    ("auto", None), ("deep_gemm", None), ("deep_gemm", "auto"), ("auto", "deep_gemm"),
])
def test_channel_draft_honors_core_backend_inheritance(target, override):
    cfg = v41_channel_config()
    cfg.kernel_config.moe_backend = target
    cfg.speculative_config.moe_backend = override
    draft = dspark_agrs.draft_config(cfg)
    assert dspark_agrs.is_owned_draft(draft)
    assert draft.parallel_config is not cfg.parallel_config
    assert draft.kernel_config.moe_backend == cfg.kernel_config.moe_backend == target
    assert cfg.speculative_config.moe_backend == override


@pytest.mark.parametrize("target,override", [("aiter", None), ("deep_gemm", "aiter")])
def test_channel_draft_cannot_discard_an_explicit_foreign_backend(target, override):
    from hcu_vllm_das.moe.channel_fp8_runtime import ChannelFP8RuntimeError

    cfg = v41_channel_config()
    cfg.kernel_config.moe_backend = target
    cfg.speculative_config.moe_backend = override
    with pytest.raises(ChannelFP8RuntimeError, match="deep_gemm"):
        dspark_agrs.draft_config(cfg)


@pytest.mark.parametrize("target,override", [
    ("auto", None), ("deep_gemm", "auto"), ("deep_gemm", "aiter"),
])
def test_v4_draft_requires_effective_deep_gemm_backend(target, override):
    cfg = dspark_config()
    cfg.kernel_config.moe_backend = target
    cfg.speculative_config.moe_backend = override
    with pytest.raises(ValueError, match="DeepGEMM"):
        dspark_agrs.draft_config(cfg)


def test_v4_explicit_deep_gemm_draft_does_not_change_target():
    cfg = dspark_config()
    cfg.kernel_config.moe_backend = "auto"
    cfg.speculative_config.moe_backend = "deep_gemm"
    draft = dspark_agrs.draft_config(cfg)
    assert dspark_agrs.is_owned_draft(draft)
    assert draft.kernel_config.moe_backend == cfg.kernel_config.moe_backend == "auto"
    assert draft.speculative_config.moe_backend == "deep_gemm"


def test_v4_draft_owns_private_transport_without_mutating_target():
    config = dspark_config()
    original_parallel = config.parallel_config
    original_extra = config.additional_config
    assert dspark_graph.native_decode_dspark(config)
    draft = dspark_agrs.draft_config(config)
    assert draft is not config and draft.parallel_config is not original_parallel
    assert draft.parallel_config.all2all_backend == "allgather_reducescatter"
    assert original_parallel.all2all_backend == "deepep_auto"
    assert draft.additional_config is not original_extra
    assert original_extra == {"retained": 1}
    assert draft.additional_config["retained"] == 1
    assert draft.quant_config is config.quant_config
    assert dspark_agrs.is_owned_draft(draft)
    assert dspark_agrs.draft_config(draft) is draft
    assert dspark_graph.token_capacity(draft).query_rows == 8192


@pytest.mark.parametrize("field,value", [
    ("data_parallel_size", 4), ("tensor_parallel_size", 2),
    ("all2all_backend", "allgather_reducescatter"),
])
def test_v4_draft_rejects_unqualified_topologies(field, value):
    config = dspark_config()
    setattr(config.parallel_config, field, value)
    assert not dspark_graph.native_decode_dspark(config)
    with pytest.raises(ValueError):
        dspark_agrs.draft_config(config)


def test_v4_draft_rejects_foreign_model_or_runner():
    config = dspark_config()
    config.quant_config = object()
    assert not dspark_graph.native_decode_dspark(config)
    with pytest.raises(ValueError, match="quantization"):
        dspark_agrs.draft_config(config)
    config = dspark_config()
    config.speculative_config.draft_model_config.hf_config.model_type = "deepseek_v41"
    with pytest.raises(ValueError, match="matching native"):
        dspark_agrs.draft_config(config)
    config = dspark_config()
    config.use_v2_model_runner = False
    with pytest.raises(ValueError, match="V2"):
        dspark_agrs.draft_config(config)
