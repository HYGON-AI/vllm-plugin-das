# SPDX-License-Identifier: Apache-2.0
"""Opt-in late TP reduction for the existing unquantized latent projection.

Based on vLLM #70565 (575333257686a435d456ec79a2d401419aacdb23).
Core033 consumes reduce_commutative but not accumulates_residual; only the
collective reordering is enabled here, without claiming residual GEMM fusion.
"""


def requested(config):
    value = (getattr(config, "additional_config", None) or {}).get(
        "hy4_flash_latent_reduce", False
    )
    if type(value) is not bool:
        raise ValueError("hy4_flash_latent_reduce must be a boolean")
    return value


def bind_projection(config, projection):
    """Validate this composition before declaring a local linear TP-commutative."""
    from vllm import envs
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )

    parallel = config.parallel_config
    if not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM:
        raise ValueError(
            "Flash latent reduction requires VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 "
            "until shared-expert overlap is independently qualified"
        )
    if (
        not requested(config)
        or type(parallel.tensor_parallel_size) is not int
        or parallel.tensor_parallel_size <= 1
        or any(getattr(parallel, field) != 1 for field in (
            "pipeline_parallel_size", "prefill_context_parallel_size",
            "decode_context_parallel_size"))
        or any(getattr(parallel, field, False) for field in (
            "enable_expert_parallel", "enable_elastic_ep", "enable_eplb",
            "enable_dbo", "use_sequence_parallel_moe"))
        or parallel.eplb_config.num_redundant_experts != 0
        or not config.use_v2_model_runner
        or config.model_config.hf_text_config.model_type != "hy_v4_flash"
        or config.model_config.quantization != "compressed-tensors"
        or config.kernel_config.moe_backend != "aiter"
        or config.attention_config.hisparse_config is not None
        or config.lora_config is not None
    ):
        raise ValueError(
            "Flash latent reduction requires ordinary TP or admitted non-EP "
            "TP/DP, without PP/CP/SP/EPLB/DBO/HiSparse/LoRA"
        )
    if (
        not isinstance(projection, ReplicatedLinear)
        or projection.bias is not None
        or not isinstance(projection.quant_method, UnquantizedLinearMethod)
    ):
        raise ValueError("Flash latent reduction requires an unquantized bias-free up projection")
    projection.reduce_commutative = True
