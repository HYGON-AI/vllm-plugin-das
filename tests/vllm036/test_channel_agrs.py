# SPDX-License-Identifier: Apache-2.0
"""Use the real Core AG-RS factory without allocating a device group."""
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.moe import channel_agrs, channel_fp8_prepare, ct_w4a8_runtime
from hcu_vllm_das.quantization.ct_w4a8 import validate_topology
from vllm.model_executor.layers.fused_moe import all2all_utils
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)


def deployment(width, experts):
    backend = "allgather_reducescatter"
    p = NS(all2all_backend=backend, enable_expert_parallel=True, data_parallel_size=width,
           tensor_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1,
           decode_context_parallel_size=1, enable_eplb=False, enable_elastic_ep=False,
           enable_dbo=False)
    config = NS(parallel_config=p, lora_config=None, additional_config={},
                scheduler_config=NS(max_num_batched_tokens=256),
                compilation_config=NS(cudagraph_capture_sizes=[8, 64]))
    group = NS(all2all_backend=backend, use_ep=True, ep_size=width, dp_size=width,
               tp_size=1, pcp_size=1, is_sequence_parallel=False,
               use_passthrough_all2all=False, use_all2all_kernels=True)
    moe = NS(moe_parallel_config=group, max_num_tokens=256, num_experts=experts,
             num_local_experts=experts // width, use_ag_rs_all2all_kernels=True,
             use_deepep_ht_kernels=False, use_deepep_ll_kernels=False,
             use_deepep_v2_kernels=False, use_moonep_kernels=False,
             use_mori_epv2_kernels=False, use_mori_epv1_kernels=False,
             use_fi_nvl_two_sided_kernels=False, use_fi_nvl_one_sided_kernels=False,
             use_alltoall_batched_kernels=False)
    return config, moe


@pytest.mark.parametrize("width,experts", [(2, 128), (4, 256), (8, 288), (8, 384)])
@pytest.mark.parametrize("fp8", [False, True])
def test_core_factory_owns_target(monkeypatch, width, experts, fp8):
    config, moe = deployment(width, experts)
    monkeypatch.setattr(all2all_utils, "get_ep_all2all_manager", lambda: NS(world_size=width))
    if fp8:
        q = NS(quant_dtype=torch.float8_e4m3fn, block_shape=None, per_act_token_quant=True,
               per_out_ch_quant=True, a1_scale=None, is_scale_swizzled=False)
        pf = channel_fp8_prepare.make_channel_prepare(moe, q, None, config=config)
    else:
        validate_topology(config, moe)
        pf = ct_w4a8_runtime.make_prepare(moe, NS(quant_dtype=torch.int8), None, config)
    assert type(pf) is MoEPrepareAndFinalizeNaiveDPEPModular
    assert pf.num_dispatchers() == width
    assert config.additional_config == {}


@pytest.mark.parametrize("field,value", [
    ("enable_expert_parallel", False), ("tensor_parallel_size", 2),
    ("data_parallel_size", 4), ("prefill_context_parallel_size", 2),
    ("all2all_backend", "deepep_low_latency"), ("enable_dbo", True),
    ("enable_elastic_ep", True), ("enable_eplb", True),
])
def test_mismatched_target_is_rejected_before_packing(field, value):
    config, moe = deployment(8, 288)
    setattr(config.parallel_config, field, value)
    with pytest.raises(ValueError, match="AG-RS"):
        channel_agrs.validate_target(config, moe)


def test_native_manager_must_match_expert_group(monkeypatch):
    config, moe = deployment(8, 384)
    monkeypatch.setattr(all2all_utils, "get_ep_all2all_manager", lambda: NS(world_size=4))
    with pytest.raises(RuntimeError, match="membership"):
        channel_agrs.make_target_prepare(config, moe, NS(quant_dtype=torch.int8), None)
