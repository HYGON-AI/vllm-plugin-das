# SPDX-License-Identifier: Apache-2.0
"""Explicit single-node Flash PCP prefill trials using the native V2 runner.

Core owns token partitioning, KV replication and MoE gather/reduce-scatter.
This admits an experiment; it does not establish model correctness or speed.
"""

import os
from contextvars import ContextVar


# Only set during private producer metadata construction. The normal builder
# has no PCP-specific keyword on a stock installation.
global_request_capacity = ContextVar("hy4_flash_global_request_capacity", default=None)


_PLANNER_ABI = {
    "vllm.v1.worker.utils": "51b204a4c888c97df8c540e71cf92880fb3e52345c39d3a533a82020144a4ef4",
}


def reviewed_planner_abi(name, digest):
    """Recognize the reviewed Core PCP backport during publication."""
    return (os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP") == "1"
            and os.environ.get("HCU_VLLM_HY4_HISPARSE") != "1"
            and name in _PLANNER_ABI and digest == _PLANNER_ABI[name])


def requested(config):
    return (
        os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP") == "1"
        and (getattr(config, "additional_config", None) or {}).get("hy4_flash_pcp") is True
    )


def enabled(config):
    if not requested(config):
        return False
    if os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT") == "1":
        from .pcp_ep_ht_runtime import requested as ht_requested, validate_config as validate_ht

        if ht_requested(config):
            validate_ht(config)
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
            or not priority.rms_norm or priority.rms_norm[0] != "native"
            or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != "native"):
        raise ValueError("Flash PCP prefill trial requires text W4A8, APC, native norms, AITER and Graph; DFly runs on the separate D server")
    geometry = dict(hidden_size=3072, routed_expert_hidden_size=1536,
                    moe_intermediate_size=1536, n_routed_experts=512, num_experts_per_tok=16)
    if any(type(getattr(hf, name, None)) is not int or getattr(hf, name) != value
           for name, value in geometry.items()):
        raise ValueError("Flash PCP trial requires the real HY4 Flash latent expert geometry")
    transfer = config.kv_transfer_config
    if transfer is not None and not (
            os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PD") == "1"
            and transfer.kv_connector == "MooncakeConnector"
            and transfer.kv_connector_module_path == "hcu_vllm_das.hy4_pcp_mooncake"
            and transfer.kv_role == "kv_producer"):
        raise ValueError("Flash PCP PD trial requires the PCP-aware Mooncake producer opt-in")
    return True


def native_global_write():
    """Recognize older deployments without mixing two sets of PCP hooks."""
    from vllm.v1.attention.ops import pcp
    from vllm.v1.worker.gpu.pcp_manager import PCPManager
    from vllm.v1.worker.utils import AttentionGroup

    parts = (
        callable(getattr(pcp, "pcp_causal_gather", None)),
        callable(getattr(getattr(pcp, "PCPTokenMapping", None), "restore", None)),
        callable(getattr(PCPManager, "init_cache_write", None)),
        "pcp_write_group" in AttentionGroup.__dataclass_fields__,
    )
    if any(parts) and not all(parts):
        raise RuntimeError("Incomplete native PCP global-write support")
    return all(parts)


def require_core_contract():
    if native_global_write():
        return
    from vllm.v1.worker.gpu.pcp_manager import PCPManager

    for method in ("partition_batch", "get_num_tokens_for_dispatch",
                   "_iter_rank_chunks", "prepare_inputs_for_capture_or_profile",
                   "_convert_to_gathered_slot_mappings"):
        if not callable(getattr(PCPManager, method, None)):
            raise RuntimeError(f"Unsupported Core PCP manager, missing {method}")


def use_plugin_runner(config):
    """The Flash factory leaves other models and PCP1 decoders untouched."""
    if not requested(config):
        return False
    model = getattr(getattr(config, "model_config", None), "hf_text_config", None)
    if getattr(model, "model_type", None) != "hy_v4_flash":
        return False
    if getattr(config.parallel_config, "prefill_context_parallel_size", 1) <= 1:
        return False
    return enabled(config) and not native_global_write()


def check_stock_worker():
    """Optional deployment check, once per model state, outside the token loop."""
    if os.environ.get("HCU_HY4_FLASH_REQUIRE_STOCK_CORE") != "1":
        return
    import json
    import sys
    from pathlib import Path

    if native_global_write():
        raise RuntimeError("Expected stock vLLM, detected the legacy PCP backport")
    # Report actual imports, including the V2 runner. The launch-side manifest
    # check covers every source file at those locations.
    origins = {
        name: str(Path(sys.modules[name].__file__).resolve())
        for name in ("vllm", "hcu_adapter", "hcu_vllm_das",
                     "vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu.pcp_manager",
                     "vllm.v1.attention.ops.pcp", "vllm.v1.worker.utils",
                     "vllm.v1.worker.gpu.cudagraph_utils", __name__)
    }
    core = Path(origins["vllm"]).parent
    if any(not Path(path).is_relative_to(core)
           for key, path in origins.items() if key.startswith("vllm.")):
        raise RuntimeError("HY4 Flash worker loaded multiple vLLM installations")
    print("HY4_FLASH_SOURCES " + json.dumps({"pid": os.getpid(), "origins": origins}),
          flush=True)


def require_worker(device):
    import torch

    props = torch.cuda.get_device_properties(device)
    if (torch.version.hip is None or props.gcnArchName.split(":")[0] != "gfx936"
            or props.multi_processor_count != 80):
        raise NotImplementedError("Flash PCP trial requires gfx936/80CU HCU workers")
