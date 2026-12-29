# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-local Flash quantization admission; no registration or config mutation.

The serialized-recipe validators deliberately have no Torch/Core dependency so
model and DFly admission can share them without importing execution kernels.
Kernel availability is a separate, real Core/Adapter construction-time check.
"""


def _matches(actual, expected):
    return isinstance(actual, dict) and all(
        type(actual.get(key)) is type(value) and actual.get(key) == value
        for key, value in expected.items()
    )


def _groups(config, error):
    if (
        not isinstance(config, dict)
        or any(
            config.get(key) is not None
            for key in ("kv_cache_scheme", "transform_config")
        )
        or config.get("sparsity_config") not in (None, {})
    ):
        raise ValueError(error)
    groups = config.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError(error)
    ignore = config.get("ignore", [])
    if not isinstance(ignore, list) or any(
        not isinstance(t, str) or not t for t in ignore
    ):
        raise ValueError(error)
    for group in groups.values():
        if not isinstance(group, dict) or (
            not isinstance(group.get("targets"), list)
            or not group["targets"]
            or any(not isinstance(t, str) or not t for t in group["targets"])
            or group.get("output_activations") is not None
        ):
            raise ValueError(error)
    return groups.values()


def _plain_args(args, *, channel=False):
    return (
        isinstance(args, dict)
        and args.get("observer_kwargs") in (None, {})
        and all(args.get(k) is None for k in ("actorder", "scale_dtype", "zp_dtype"))
        and (
            not channel
            or (
                args.get("group_size") in (None, -1)
                and args.get("block_structure") is None
            )
        )
    )


def validate_fp8_config(config: object) -> None:
    """Admit serialized native block-FP8 or CT block/channel W8A8 FP8."""
    error = (
        "HYV4 Flash requires serialized W8A8 FP8: 128x128 blocks with dynamic "
        "group-128 activations, or CT channel weights with dynamic token "
        "activations; KV-cache schemes/transforms are not admitted"
    )
    if not isinstance(config, dict) or any(
        config.get(k) is not None for k in ("kv_cache_scheme", "transform_config")
    ):
        raise ValueError(error)
    if config.get("quant_method") == "fp8":
        if not _matches(
            config, dict(activation_scheme="dynamic", weight_block_size=[128, 128])
        ) or any(
            config.get(k) not in choices
            for k, choices in (
                ("fmt", (None, "e4m3")),
                ("store_dtype", (None, "fp8")),
                ("expert_dtype", (None, "fp8")),
            )
        ):
            raise ValueError(error)
        return
    if (
        config.get("quant_method") != "compressed-tensors"
        or config.get("format") != "float-quantized"
        or config.get("quantization_status") not in (None, "compressed")
    ):
        raise ValueError(error)
    for group in _groups(config, error):
        w, a = group.get("weights"), group.get("input_activations")
        common_w = dict(num_bits=8, type="float", symmetric=True, dynamic=False)
        common_a = dict(num_bits=8, type="float", symmetric=True, dynamic=True)
        channel = (
            _matches(w, dict(common_w, strategy="channel"))
            and _matches(a, dict(common_a, strategy="token"))
            and _plain_args(w, channel=True)
            and _plain_args(a, channel=True)
        )
        block = (
            _matches(w, dict(common_w, strategy="block", block_structure=[128, 128]))
            and _matches(a, dict(common_a, strategy="group", group_size=128))
            and _plain_args(w)
            and _plain_args(a)
            and w.get("group_size") in (None, -1)
            and a.get("block_structure") is None
        )
        if not (channel or block) or group.get("format") not in (
            None,
            "float-quantized",
        ):
            raise ValueError(error)


def validate_channel_w4a8_config(config: object) -> None:
    """Admit channel INT4 experts + channel INT8 linears, dynamic token INT8.

    Both storage groups must exist. Actual projection/target selection is checked
    by the model-local CT config at real RoutedExperts construction, not inferred
    from regex text here. No activation metadata is removed or changed to W4A16.
    """
    error = (
        "HYV4 Flash W4A8 requires symmetric channel INT4/INT8 weights, dynamic "
        "token INT8 activations, and compressed packed CT metadata"
    )
    if not isinstance(config, dict) or (
        config.get("quant_method") != "compressed-tensors"
        or config.get("format") != "pack-quantized"
        or config.get("quantization_status") != "compressed"
    ):
        raise ValueError(error)
    bits_seen = set()
    for group in _groups(config, error):
        w, a = group.get("weights"), group.get("input_activations")
        bits = w.get("num_bits") if isinstance(w, dict) else None
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError(error)
        if (
            not _matches(
                w,
                dict(
                    num_bits=bits,
                    type="int",
                    strategy="channel",
                    symmetric=True,
                    dynamic=False,
                ),
            )
            or not _matches(
                a,
                dict(
                    num_bits=8,
                    type="int",
                    strategy="token",
                    symmetric=True,
                    dynamic=True,
                ),
            )
            or not _plain_args(w, channel=True)
            or not _plain_args(a, channel=True)
            or group.get("format")
            != ("pack-quantized" if bits == 4 else "int-quantized")
        ):
            raise ValueError(error)
        bits_seen.add(bits)
    if bits_seen != {4, 8}:
        raise ValueError(error)


def validate_channel_int8_config(config: object) -> None:
    """Validate HY4.1 static per-channel weights and dynamic token INT8."""
    error = (
        "HYV4 Flash W8A8 requires symmetric channel INT8 weights and "
        "dynamic token INT8 activations in compressed CT format"
    )
    if not _matches(config, dict(quant_method="compressed-tensors",
                                 format="int-quantized",
                                 quantization_status="compressed")):
        raise ValueError(error)
    weight = dict(num_bits=8, type="int", strategy="channel", symmetric=True, dynamic=False)
    activation = dict(num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True)
    for group in _groups(config, error):
        w, a = group.get("weights"), group.get("input_activations")
        if (group.get("format") != "int-quantized"
                or not _matches(w, weight) or not _matches(a, activation)
                or not _plain_args(w, channel=True) or not _plain_args(a, channel=True)):
            raise ValueError(error)


def validate_flash_quant_config(config: object) -> str:
    """Classify the serialized Flash recipe without changing it."""
    if isinstance(config, dict) and config.get("format") == "int-quantized":
        validate_channel_int8_config(config)
        return "channel_int8"
    if isinstance(config, dict) and config.get("format") == "pack-quantized":
        validate_channel_w4a8_config(config)
        return "channel_w4a8"
    validate_fp8_config(config)
    return "fp8"


# Preserve the validator spellings used by the selective legacy references.
_validate_fp8_config = validate_fp8_config
_validate_channel_w4a8_config = validate_channel_w4a8_config


def supports_gather_moe(config) -> bool:
    """Keep AITER for packed experts and use Core's INT8 path for W8A8.

    The model's text config is available before Core builds its CT object.
    Kernel selection and hardware checks remain with the CT MoE backend.
    """
    backend = config.kernel_config.moe_backend
    recipe = getattr(getattr(config, "quant_config", None), "config", None)
    if recipe is None:
        recipe = getattr(config.model_config.hf_text_config, "quantization_config", None)
    if isinstance(recipe, dict) and recipe.get("format") == "int-quantized":
        kind = validate_flash_quant_config(recipe)
        return kind == "channel_int8" and backend in ("auto", "triton")
    return backend == "aiter"


def validate_flash_quant_parallelism(vllm_config, *, enable_eplb=False):
    """Admission only: ordinary TP; not an assertion of distributed acceptance."""
    from .deepep1536_runtime import requested, validate_config
    from .deepep_ht_runtime import requested as ht_requested, validate_config as validate_ht
    from .pcp_runtime import enabled as pcp_enabled

    if pcp_enabled(vllm_config):
        if enable_eplb:
            raise ValueError("Flash PCP does not support EPLB")
        return

    if ht_requested(vllm_config):
        if enable_eplb:
            raise ValueError('Flash HT does not support EPLB')
        validate_ht(vllm_config)
        return
    from .tp_dp_runtime import requested as tp_dp_requested, validate_config as validate_tp_dp

    if tp_dp_requested(vllm_config):
        validate_tp_dp(vllm_config, enable_eplb=enable_eplb)
        return
    if requested(vllm_config.model_config):
        validate_config(vllm_config, enable_eplb=enable_eplb)
        return
    p = vllm_config.parallel_config
    if (
        p.enable_expert_parallel
        or p.enable_elastic_ep
        or p.data_parallel_size != 1
        or p.prefill_context_parallel_size != 1
        or p.decode_context_parallel_size != 1
        or p.pipeline_parallel_size != 1
        or p.use_sequence_parallel_moe
        or p.enable_eplb
        or enable_eplb
        or p.eplb_config.num_redundant_experts != 0
        or p.enable_dbo
        or vllm_config.lora_config is not None
    ):
        raise NotImplementedError(
            "Flash quantized MoE requires ordinary TP (no EP/DP/PCP/DCP/PP/SP/EPLB/DBO/LoRA)"
        )


def _admits_image_prefix_graph(cfg, *, breakable):
    """Use the Core V2 decoder Graph manager for the single-image lane."""
    if breakable:
        return False
    model, parallel, compilation = (
        cfg.model_config, cfg.parallel_config, cfg.compilation_config
    )
    mm = model.multimodal_config
    if (mm is None or mm.language_model_only
            or mm.get_limit_per_prompt("image") != 1
            or mm.get_limit_per_prompt("video") != 0):
        return False
    # Core's text-child config keeps the parent's multimodal request limits.
    arch = (
        "HYV4FlashForCausalLM"
        if model.is_submodel_config
        else "HYV4FlashVLForConditionalGeneration"
    )
    spec = cfg.speculative_config
    from .pd_runtime import experimental_pd_enabled
    from .parallel_layout import positive, tp_layout

    if cfg.kv_transfer_config is not None:
        try:
            if not experimental_pd_enabled(cfg):
                return False
        except (ValueError, AttributeError):
            return False
    return (
        model.architectures == [arch]
        and cfg.use_v2_model_runner
        and model.enforce_eager is False
        and not model.enable_prompt_embeds
        and model.hf_text_config.model_type == "hy_v4_flash"
        and tp_layout(model.hf_text_config, parallel.tensor_parallel_size)
        and type(parallel.disable_custom_all_reduce) is bool
        and cfg.kernel_config.moe_backend == "aiter"
        and (spec is None or (
            getattr(spec, "method", None) == "dfly"
            and positive(getattr(spec, "num_speculative_tokens", None))
            and spec.num_speculative_tokens <= 16
            and getattr(spec, "enforce_eager", None) is False
            and getattr(spec, "kv_cache_dtype", None) in (None, "fp8_ds_mla")
        ))
        and cfg.attention_config.hisparse_config is None
        and cfg.cache_config.cache_dtype == "fp8_ds_mla"
        and cfg.cache_config.enable_prefix_caching is True
        and compilation.mode.name == "VLLM_COMPILE"
        and compilation.cudagraph_mode.name == "FULL_AND_PIECEWISE"
        and not compilation.cudagraph_mm_encoder
    )


def validate_w4a8_execution(vllm_config):
    """Return Graph admission; preserve ordinary-TP eager execution.

    The text DFly runner has its own admission. The single-image prefix-cache
    lane uses the native decoder Graph manager and the normal encoder path.
    """
    validate_flash_quant_parallelism(vllm_config)
    from .pcp_runtime import enabled as pcp_enabled
    from .deepep_ht_runtime import requested as ht_requested

    if pcp_enabled(vllm_config) and not ht_requested(vllm_config):
        return True
    if vllm_config.model_config.enforce_eager:
        return False
    from vllm.compilation.breakable_cudagraph import (
        is_breakable_cudagraph_enabled,
    )
    from .fullgraph_runner import is_qualified_config

    breakable = is_breakable_cudagraph_enabled()
    from .ht_prefill_graph import requested as ht_graph_requested, validate_config as validate_ht_graph

    if ht_graph_requested(vllm_config):
        validate_ht_graph(vllm_config, require_splitting=True, breakable=breakable)
        from .ht_graph_cache import install_compat, check_health

        install_compat()
        check_health()
        return True
    from .ep_dfly_graph import enabled as ep_dfly_graph
    if ep_dfly_graph(vllm_config):
        if breakable:
            raise ValueError('Flash EP DFly trial uses the native non-breakable Graph manager')
        return True
    from .tp_dp_graph import requested as tp_dp_graph_requested, validate_config as validate_tp_dp_graph

    if tp_dp_graph_requested(vllm_config):
        validate_tp_dp_graph(vllm_config, breakable=breakable)
        return True
    if not (is_qualified_config(vllm_config, breakable=breakable)
            or _admits_image_prefix_graph(vllm_config, breakable=breakable)):
        raise NotImplementedError(
            "Channel W4A8 Graph execution requires a qualified Flash V2 "
            "FULL_AND_PIECEWISE configuration with a compatible cache, "
            "attention layout and execution backend"
        )
    return True


def _validate_aiter_w4a8_weight_residency(vllm_config):
    """Return the public raw migration mode; reject unqualified transports."""
    offload = getattr(vllm_config, "offload_config", None)
    if offload is None:
        return False
    backend = offload.offload_backend
    uva_active = backend in ("auto", "uva") and offload.uva.cpu_offload_gb > 0
    prefetch_active = (
        backend in ("auto", "prefetch")
        and offload.prefetch.offload_group_size > 0
    )
    if prefetch_active:
        raise NotImplementedError(
            "AITER W4A8 CPU weight offload does not support prefetch yet"
        )
    if uva_active:
        from vllm import envs

        if not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA:
            raise NotImplementedError(
                "AITER W4A8 CPU weight offload requires "
                "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA=1; UVA is not supported yet"
            )
        return True
    return False


def prepare_flash_quant_config(config, quant_config, *, for_moe: bool = False):
    """Compose real Core CT and model-local W4A8; never register a quant method.

    Dense/DFly linears retain Core CT. Explicit AITER channel-FP8 experts use
    a model-local CT copy and the official loader/modular runner. Auto/Triton
    retain Core selection. Explicit AITER W4A8 admits the original checkpoint
    metadata; the exact CT reference retains its experimental opt-in. Both
    preserve ordinary TP eager or qualified HCU Graph admission.
    """
    backend = getattr(config, "flash_w4a8_backend", "disabled")
    if backend not in ("disabled", "adapter_reference"):
        raise ValueError("flash_w4a8_backend must be disabled or adapter_reference")
    if quant_config is None:
        if backend != "disabled":
            raise ValueError("adapter_reference requires serialized channel W4A8 CT")
        return None
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    current = get_current_vllm_config()
    validate_flash_quant_parallelism(current)
    if isinstance(quant_config, Fp8Config):
        if not quant_config.is_checkpoint_fp8_serialized:
            raise ValueError("Flash FP8 requires a serialized checkpoint")
        validate_fp8_config(
            dict(
                quant_method="fp8",
                activation_scheme=quant_config.activation_scheme,
                weight_block_size=quant_config.weight_block_size,
                store_dtype=quant_config.store_dtype,
            )
        )
        family = "fp8"
    elif isinstance(quant_config, CompressedTensorsConfig):
        if (
            quant_config.kv_cache_scheme is not None
            or quant_config.transform_config is not None
        ):
            raise ValueError("Flash does not admit CT KV-cache schemes/transforms")
        family = validate_flash_quant_config(quant_config.config)
        if (
            quant_config.quant_format != quant_config.config["format"]
            or quant_config.online_quantization_config is not None
        ):
            raise ValueError(
                "Flash requires consistent serialized CT format and no online quantization"
            )
    else:
        raise NotImplementedError(
            "Flash requires real Core FP8 or compressed-tensors config"
        )
    from .deepep_ht_runtime import requested as ht_requested, make_quant_config as make_ht_config

    if ht_requested(current) and family != 'channel_w4a8':
        raise ValueError('Flash HT requires serialized channel INT4/token INT8 weights')
    if family == "channel_w4a8":
        from .runtime import is_hcu_platform
        from .deepep1536_runtime import requested, make_quant_config
        if ht_requested(current):
            if backend != 'disabled' or not is_hcu_platform():
                raise ValueError('Flash HT requires the ordinary HCU checkpoint recipe')
            validate_w4a8_execution(current)
            return make_ht_config(quant_config, current) if for_moe else quant_config

        if requested(current.model_config):
            if backend != 'disabled' or not is_hcu_platform():
                raise ValueError('Native1536 LL requires the ordinary HCU checkpoint recipe')
            validate_w4a8_execution(current)
            return make_quant_config(quant_config, current) if for_moe else quant_config

        aiter_requested = (
            getattr(getattr(current, "kernel_config", None), "moe_backend", "auto")
            == "aiter"
        )
        if not is_hcu_platform() or (
            backend != "adapter_reference" and not aiter_requested
        ):
            raise ValueError(
                "Channel W4A8 requires HCU and explicit --moe-backend aiter "
                "or flash_w4a8_backend=adapter_reference"
            )
        if aiter_requested:
            _validate_aiter_w4a8_weight_residency(current)
        validate_w4a8_execution(current)
        if for_moe:
            if aiter_requested:
                from .aiter_w4a8_moe import HYV4FlashAiterW4A8Config

                return HYV4FlashAiterW4A8Config.for_moe(quant_config)
            from .w4a8 import HYV4FlashW4A8Config

            return HYV4FlashW4A8Config.for_moe(quant_config)
    elif backend != "disabled":
        raise ValueError("adapter_reference requires serialized channel W4A8 CT")
    if (
        for_moe
        and family == "fp8"
        and isinstance(quant_config, CompressedTensorsConfig)
        and getattr(getattr(current, "kernel_config", None), "moe_backend", "auto")
        == "aiter"
    ):
        from .aiter_fp8_moe import HYV4FlashAiterFP8Config

        return HYV4FlashAiterFP8Config.for_moe(
            quant_config,
            use_shuffle=getattr(config, "flash_aiter_moe_use_shuffle", True),
        )
    return quant_config
