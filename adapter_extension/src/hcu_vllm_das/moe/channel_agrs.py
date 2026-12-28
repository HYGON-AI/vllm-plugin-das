# SPDX-License-Identifier: Apache-2.0
"""Use the resolved Core EP group for channel-quantized targets."""


def validate_target(config, moe):
    p, group = config.parallel_config, moe.moe_parallel_config
    if (p.all2all_backend != "allgather_reducescatter"
            or group.all2all_backend != p.all2all_backend
            or not p.enable_expert_parallel or not group.use_ep
            or p.data_parallel_size <= 1
            or (p.tensor_parallel_size, p.prefill_context_parallel_size,
                p.decode_context_parallel_size, p.pipeline_parallel_size) != (1, 1, 1, 1)
            or group.tp_size != 1 or group.pcp_size != 1
            or group.dp_size != p.data_parallel_size or group.ep_size != group.dp_size
            or group.is_sequence_parallel or p.enable_elastic_ep or p.enable_eplb
            or p.enable_dbo or moe.num_local_experts * group.ep_size != moe.num_experts):
        raise ValueError("Channel AG-RS requires matching fixed TP1 DP+EP groups")


def make_target_prepare(config, moe, quant_config, routing_tables):
    from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.logger import init_logger

    validate_target(config, moe)
    prepare = maybe_make_prepare_finalize(
        moe=moe, quant_config=quant_config, routing_tables=routing_tables,
        allow_new_interface=True, use_monolithic=False, input_dtype=None,
    )
    if (not isinstance(prepare, MoEPrepareAndFinalizeNaiveDPEPModular)
            or prepare.num_dispatchers() != moe.moe_parallel_config.ep_size):
        raise RuntimeError("Core AG-RS preparation does not match channel EP membership")
    init_logger("vllm." + __name__).info_once(
        "HCU channel MoE target uses Core allgather_reducescatter, EP=%d",
        prepare.num_dispatchers(),
    )
    return prepare
