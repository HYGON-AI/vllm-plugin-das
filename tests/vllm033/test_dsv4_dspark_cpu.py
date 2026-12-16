"""Keep the V4 draft transport private and qualify its target topology."""

from types import SimpleNamespace

import pytest

from hcu_vllm_das import dspark_agrs, dspark_graph
from hcu_vllm_das.quantization.dsv4_channel_fp8 import HcuDSV4ChannelFP8Config
from vllm.config import CUDAGraphMode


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
