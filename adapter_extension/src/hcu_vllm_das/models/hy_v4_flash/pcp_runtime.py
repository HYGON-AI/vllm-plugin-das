# SPDX-License-Identifier: Apache-2.0
"""Explicit single-node Flash PCP prefill trials using the native V2 runner.

Core owns token partitioning, KV replication and MoE gather/reduce-scatter.
This admits an experiment; it does not establish model correctness or speed.
"""

import os


_PLANNER_ABI = {
    "vllm.v1.worker.utils": "51b204a4c888c97df8c540e71cf92880fb3e52345c39d3a533a82020144a4ef4",
}


def reviewed_planner_abi(name, digest):
    """Recognize the reviewed Core PCP backport during publication."""
    return (os.environ.get("HCU_VLLM_HY4_HISPARSE") != "1"
            and name in _PLANNER_ABI and digest == _PLANNER_ABI[name])


def requested(config):
    parallel = getattr(config, "parallel_config", None)
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None)
    size = getattr(parallel, "prefill_context_parallel_size", 1)
    return getattr(hf, "model_type", None) == "hy_v4_flash" and size != 1


def _ht_topology(config):
    parallel = config.parallel_config
    return (parallel.tensor_parallel_size == 1
            and parallel.prefill_context_parallel_size == 8
            and parallel.enable_expert_parallel is True
            and parallel.all2all_backend == "deepep_high_throughput")


def enabled(config):
    if not requested(config):
        return False
    if _ht_topology(config):
        if __package__:
            from importlib import import_module

            ht = import_module(".pcp_ep_ht_runtime", __package__)
        else:
            import importlib.util
            from pathlib import Path

            path = Path(__file__).with_name("pcp_ep_ht_runtime.py")
            spec = importlib.util.spec_from_file_location("pcp_ep_ht_runtime", path)
            ht = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ht)

        if ht.requested(config):
            ht.validate_config(config)
            return True
    p, model = config.parallel_config, config.model_config
    hf = model.hf_text_config
    dimensions = (p.tensor_parallel_size, p.prefill_context_parallel_size)
    if (any(type(value) is not int for value in dimensions)
            or dimensions not in ((4, 2), (2, 4), (1, 8))
            or any(type(getattr(p, field)) is not int or getattr(p, field) != 1
                   for field in ("data_parallel_size", "data_parallel_size_local",
                                 "pipeline_parallel_size", "decode_context_parallel_size"))
            or p.data_parallel_rank != 0
            or any(getattr(p, field, False) for field in (
                "enable_expert_parallel", "enable_elastic_ep", "enable_eplb",
                "enable_dbo", "use_sequence_parallel_moe", "use_ubatching",
                "enable_fault_tolerance"))
            or p.eplb_config.num_redundant_experts != 0
            or p.all2all_backend != "allgather_reducescatter"):
        raise ValueError("Flash PCP trial requires TP4*PCP2, TP2*PCP4 or TP1*PCP8; DP/PP/DCP=1 without EP")
    priority = config.kernel_config.ir_op_priority
    mm = model.multimodal_config
    compilation = config.compilation_config
    if (not config.use_v2_model_runner or hf.model_type != "hy_v4_flash"
            or model.quantization != "compressed-tensors"
            or str(model.dtype) != "torch.bfloat16"
            or model.enforce_eager is not False
            or model.enable_prompt_embeds
            or mm is None or mm.language_model_only is not True
            or any(getattr(hf, field, False) for field in (
                "flash_deepep_native1536", "flash_deepep_ht"))
            or config.speculative_config is not None
            or config.lora_config is not None
            or config.attention_config.hisparse_config is not None
            or config.kernel_config.moe_backend != "aiter"
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.cache_config.enable_prefix_caching is not True
            or compilation.mode.name != "VLLM_COMPILE"
            or compilation.cudagraph_mode.name not in ("FULL_AND_PIECEWISE", "PIECEWISE")
            or compilation.cudagraph_mm_encoder
            or (priority.rms_norm and priority.rms_norm[0] != "native")
            or (priority.fused_add_rms_norm and priority.fused_add_rms_norm[0] != "native")):
        raise ValueError("Flash PCP prefill trial requires text W4A8, APC, native norms, AITER and Graph; DFly runs on the separate D server")
    geometry = dict(hidden_size=3072, routed_expert_hidden_size=1536,
                    moe_intermediate_size=1536, n_routed_experts=512, num_experts_per_tok=16)
    if any(type(getattr(hf, name, None)) is not int or getattr(hf, name) != value
           for name, value in geometry.items()):
        raise ValueError("Flash PCP trial requires the real HY4 Flash latent expert geometry")
    transfer = config.kv_transfer_config
    if transfer is not None and not (
            transfer.kv_connector == "MooncakeConnector"
            and transfer.kv_connector_module_path == "hcu_vllm_das.hy4_pcp_mooncake"
            and transfer.kv_role == "kv_producer"):
        raise ValueError("Flash PCP PD requires the PCP-aware Mooncake producer")
    return True


def require_core_contract():
    from vllm.v1.attention.ops.pcp import PCPTokenMapping, pcp_causal_gather
    from vllm.v1.worker.gpu.pcp_manager import PCPManager
    from vllm.v1.worker.utils import AttentionGroup

    if (not callable(pcp_causal_gather) or not callable(PCPTokenMapping.restore)
            or not callable(getattr(PCPManager, "init_cache_write", None))
            or "pcp_write_group" not in AttentionGroup.__dataclass_fields__):
        raise RuntimeError("Flash PCP requires the Core033 PR71040 global-write backport")


def require_worker(device):
    import torch

    props = torch.cuda.get_device_properties(device)
    if (torch.version.hip is None or props.gcnArchName.split(":")[0] != "gfx936"
            or props.multi_processor_count != 80):
        raise NotImplementedError("Flash PCP trial requires gfx936/80CU HCU workers")
