# SPDX-License-Identifier: Apache-2.0
"""Opt-in Core033 Flash PD admission, following upstream vLLM PR #70300.

Keep the native connector and target/draft KV aliases. This is an experimental
HCU TP4 subset, not qualification of upstream CUDA PP or HCU Nixl transport.
No framework import or device initialization is needed for this policy.
"""

import os


def _validate_parallel(parallel):
    expected = {
        "tensor_parallel_size": 4,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
    }
    if (
        any(type(getattr(parallel, name, None)) is not int
            or getattr(parallel, name) != value
            for name, value in expected.items())
        or any(getattr(parallel, name, False) for name in (
            "enable_expert_parallel", "enable_eplb", "enable_dbo",
            "enable_elastic_ep", "use_ubatching",
        ))
    ):
        raise ValueError("Experimental Flash PD requires ordinary TP4, DP/PP/PCP/DCP=1")


def experimental_pd_enabled(config):
    """Admit only the explicitly requested native Mooncake TP4 experiment.

    Upstream #70300 also admits Nixl; its HCU transport is not qualified here.
    DFly's immutable target owns admission, even during private draft setup.
    An inactive opt-in leaves every existing runtime guard in force.
    """
    transfer = config.kv_transfer_config
    if transfer is None or os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PD") != "1":
        return False
    if (
        transfer.kv_connector != "MooncakeConnector"
        or transfer.kv_connector_module_path is not None
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("Experimental Flash PD requires a native Mooncake producer or consumer")
    _validate_parallel(config.parallel_config)
    spec = config.speculative_config
    model = config.model_config
    if spec is not None:
        if (
            os.environ.get("HCU_HY4_FLASH_EXPERIMENTAL_PD_DFLY") != "1"
            or spec.method != "dfly"
            or type(spec.num_speculative_tokens) is not int
            or spec.num_speculative_tokens != 5
            or spec.enforce_eager is not False
            or spec.kv_cache_dtype not in (None, "fp8_ds_mla")
        ):
            raise ValueError("Experimental Flash PD DFly requires separate opt-in and non-eager DFly5")
        model = spec.target_model_config
        _validate_parallel(spec.target_parallel_config)
    if getattr(model.hf_text_config, "model_type", None) != "hy_v4_flash":
        raise ValueError("Experimental Flash PD requires the Flash target identity")
    graph = False
    if model.enforce_eager is False:
        compilation = config.compilation_config
        mm = model.multimodal_config
        graph = (
            config.use_v2_model_runner
            and mm is not None and not mm.language_model_only
            and mm.get_limit_per_prompt("image") == 1
            and mm.get_limit_per_prompt("video") == 0
            and config.cache_config.enable_prefix_caching is True
            and compilation.mode.name == "VLLM_COMPILE"
            and compilation.cudagraph_mode.name == "FULL_AND_PIECEWISE"
            and not compilation.cudagraph_mm_encoder
        )
    priority = config.kernel_config.ir_op_priority
    if (
        not config.use_v2_model_runner
        or not (model.enforce_eager is True or graph)
        or (spec is not None and not graph)
        or not priority.rms_norm or priority.rms_norm[0] != "native"
        or not priority.fused_add_rms_norm or priority.fused_add_rms_norm[0] != "native"
        or config.lora_config is not None
        or config.attention_config.hisparse_config is not None
        or config.cache_config.cache_dtype != "fp8_ds_mla"
        or config.kernel_config.moe_backend != "aiter"
    ):
        raise ValueError(
            "Experimental Flash PD requires AITER, native RMSNorm and fp8_ds_mla, "
            "without LoRA/HiSparse; Graph requires the V2 single-image prefix-cache lane"
        )
    return True
