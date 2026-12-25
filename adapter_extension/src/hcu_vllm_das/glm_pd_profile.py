# SPDX-License-Identifier: Apache-2.0
"""Profile shared by the GLM5Next P/D workers and quantizer."""


def pd_role(cfg):
    model = getattr(cfg, "model_config", None)
    text = getattr(model, "hf_text_config", None)
    kv = getattr(cfg, "kv_transfer_config", None)
    if (getattr(text, "model_type", None) != "glm5_next_text"
            or getattr(model, "quantization", None) != "hcu_glm5next_pd_channel_fp8"
            or getattr(kv, "kv_connector", None) != "MooncakeConnector"):
        return None
    import torch

    if (model.dtype != torch.bfloat16 or cfg.attention_config.hisparse_config is not None
            or getattr(text, "n_routed_experts", None) != 288):
        return None
    pc = cfg.parallel_config
    if not (pc.tensor_parallel_size == pc.pipeline_parallel_size == pc.decode_context_parallel_size == 1
            and pc.enable_expert_parallel and pc.all2all_backend == "deepep_low_latency"
            and cfg.kernel_config.moe_backend == "deep_gemm"
            and cfg.cache_config.cache_dtype == "fp8_ds_mla"
            and text.index_kpool == 4 and text.kv_lora_rank == 512 and text.qk_rope_head_dim == 0):
        return None
    dims = pc.prefill_context_parallel_size, pc.data_parallel_size
    if dims == (8, 1) and kv.kv_role == "kv_producer" and model.enforce_eager:
        # The built-in connector cannot distinguish the eight PCP replicas.
        if getattr(kv, "kv_connector_module_path", None) != "hcu_vllm_das.glm_pcp":
            raise ValueError(
                'GLM5Next PCP8 producer requires '
                'kv_connector_module_path="hcu_vllm_das.glm_pcp" in --kv-transfer-config'
            )
        return "kv_producer"
    if dims == (1, 8) and kv.kv_role == "kv_consumer":
        return "kv_consumer"
    return None
