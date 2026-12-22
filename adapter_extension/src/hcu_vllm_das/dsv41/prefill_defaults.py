# SPDX-License-Identifier: Apache-2.0
"""Defaults for the single-node V4.1 W4A8 PCP8 producer."""
import os


def _producer(config, model, parallel):
    if (getattr(model, "quantization", None) != "hcu_dsv41_ct_w4a8"
            or getattr(getattr(config, "kv_transfer_config", None), "kv_role", None) != "kv_producer"
            or getattr(parallel, "prefill_context_parallel_size", None) != 8
            or getattr(parallel, "data_parallel_size", None) != 1
            or getattr(parallel, "tensor_parallel_size", None) != 1
            or getattr(parallel, "pipeline_parallel_size", None) != 1
            or getattr(parallel, "decode_context_parallel_size", None) != 1):
        return False
    from ..adapter_api import adapter_module

    return adapter_module("dsv41_channel_fp8")._is_v41(getattr(model, "hf_config", None))


def use_prefill_kernels(config):
    return _producer(config, getattr(config, "model_config", None),
                     getattr(config, "parallel_config", None))


def indexer_logits_default(config):
    """Keep Core's prefill chunk planner and the FP4 reader on the same budget."""
    if ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB" not in os.environ
            and use_prefill_kernels(config)):
        return 128 * 1024**2
    return None


def prefill_ht_model(config):
    """Use the same target shape for both owners of the shared EP handle."""
    if config is None or "VLLM_DEEPEP_BUFFER_SIZE_MB" in os.environ:
        return None
    parallel = getattr(config, "parallel_config", None)
    if getattr(parallel, "all2all_backend", None) != "deepep_high_throughput":
        return None
    model = getattr(config, "model_config", None)
    # The plugin's DSpark draft has PCP1 attention but uses the target EP group.
    if getattr(parallel, "prefill_context_parallel_size", None) == 1:
        from ..pcp_dspark_draft import is_pcp_draft

        if not is_pcp_draft(config):
            return None
        spec = config.speculative_config
        model = getattr(spec, "target_model_config", None)
        parallel = getattr(spec, "target_parallel_config", None)
    if (getattr(parallel, "enable_expert_parallel", False)
            and getattr(parallel, "all2all_backend", None) == "deepep_high_throughput"
            and _producer(config, model, parallel)):
        return model
    return None
