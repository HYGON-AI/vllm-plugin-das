# SPDX-License-Identifier: Apache-2.0
"""Opt-in single-node PCP8/EP8 producer using dynamic DeepEP HT."""

import os


FLAG = "HCU_HY4_FLASH_EXPERIMENTAL_PCP_EP_HT"
KEY = "hy4_flash_pcp_ep_ht"


def requested(config):
    value = (getattr(config, "additional_config", None) or {}).get(KEY, False)
    if type(value) is not bool:
        raise ValueError(f"{KEY} must be a boolean")
    return os.environ.get(FLAG) == "1" and value


def validate_topology(config):
    from .pcp_runtime import requested as pcp_requested

    p, model = config.parallel_config, config.model_config
    hf = model.hf_text_config
    from .supernode16 import enabled as supernode_enabled
    from .indexpool_dynamic_gate import ep4_producer
    pcp_size = 16 if supernode_enabled(config) else (4 if ep4_producer(config) else 8)
    dimensions = (p.tensor_parallel_size, p.prefill_context_parallel_size,
                  p.data_parallel_size, p.data_parallel_size_local,
                  p.pipeline_parallel_size, p.decode_context_parallel_size)
    geometry = dict(hidden_size=3072, routed_expert_hidden_size=1536,
                    moe_intermediate_size=1536, n_routed_experts=512,
                    num_experts_per_tok=16)
    if (not requested(config) or not pcp_requested(config)
            or any(type(value) is not int for value in dimensions)
            or dimensions != (1, pcp_size, 1, 1, 1, 1)
            or type(p.data_parallel_rank) is not int or p.data_parallel_rank != 0
            or p.enable_expert_parallel is not True
            or p.all2all_backend != "deepep_high_throughput"
            or getattr(hf, "flash_deepep_ht", False) is not True
            or getattr(hf, "flash_deepep_native1536", False)
            or str(model.dtype) != "torch.bfloat16" or model.enable_prompt_embeds
            or any(type(getattr(hf, name, None)) is not int
                   or getattr(hf, name) != value for name, value in geometry.items())):
        raise ValueError("Flash PCP HT requires explicit TP1/PCP8/EP8, DP/PP/DCP=1 "
                         "and the real BF16 latent1536 W4A8 model")


def validate_config(config, *, require_splitting=False, breakable=False):
    from .ht_prefill_graph import validate_config as validate_graph
    from .quantization import _validate_aiter_w4a8_weight_residency

    validate_topology(config)
    validate_graph(config, require_splitting=require_splitting, breakable=breakable)
    if _validate_aiter_w4a8_weight_residency(config):
        raise ValueError("Flash PCP HT does not admit CPU weight migration")
