# SPDX-License-Identifier: Apache-2.0
"""Opt-in V4 Flash DSpark model entries for standalone DP8 decode."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from . import dsv4_prefill
from .dsv4_prefill import ARCH, _key, _registry, is_flash

ENTRY = "das_hcu_dsv4_decode"
CAPABILITY = "dsv4-decode"
_MODULE = "hcu_vllm_das.models.dsv4_decode"
_MODELS = {
    ARCH: (ARCH, "HcuV4DecodeForCausalLM"),
    "DSparkDraftModel": ("DSparkDeepseekV4ForCausalLM", "HcuV4DraftForCausalLM"),
}
_entries = {}


def ll_capacity(max_num_tokens):
    # At most 64 requests per rank, each verifying five drafts and one target.
    return min(max_num_tokens, 64 * 6)


def use_auto(cfg):
    extra = getattr(cfg, "additional_config", None)
    if not isinstance(extra, dict) or "dsv4_all2all_backend" not in extra:
        return False
    if extra["dsv4_all2all_backend"] != "deepep_auto":
        raise ValueError("Expected dsv4_all2all_backend=deepep_auto")
    # LL can remap round-robin IDs, but HT dispatch assumes contiguous experts.
    if cfg.parallel_config.expert_placement_strategy != "linear":
        raise ValueError("V4 DeepEP auto requires expert_placement_strategy=linear")
    if cfg.kv_transfer_config is not None or cfg.scheduler_config.max_num_seqs > 64:
        raise ValueError("V4 DeepEP auto requires colocated IFB and at most 64 sequences")
    if not cfg.model_config.enforce_eager:
        compilation = cfg.compilation_config
        mode = compilation.cudagraph_mode
        # MRV2 bounds separate decode graphs by the query count. Mixed
        # graphs can use every capture size, including HT's CPU dispatch.
        if mode and mode.mixed_mode():
            capacity = ll_capacity(cfg.scheduler_config.max_num_batched_tokens)
            sizes = compilation.cudagraph_capture_sizes
            largest = max(sizes) if sizes else compilation.max_cudagraph_capture_size
            if largest and largest > capacity:
                raise ValueError(
                    f"V4 DeepEP auto mixed graph capture exceeds LL capacity {capacity}. "
                    "Use FULL_DECODE_ONLY or reduce mixed capture sizes.")
    return True


def _validate_offload(cfg):
    offload = getattr(cfg, "offload_config", None)
    if offload is None:
        return

    # Match Core's create_offloader priority. Only the effective backend
    # participates, even when both sets of options are populated.
    backend = offload.offload_backend
    if backend == "auto":
        backend = "prefetch" if offload.prefetch.offload_group_size else "uva"
    if backend == "prefetch":
        prefetch = offload.prefetch
        group = prefetch.offload_group_size
        first_layer = group - prefetch.offload_num_in_group
        if not group or first_layer >= cfg.model_config.hf_config.num_hidden_layers:
            return
        params = prefetch.offload_params
        action = "prefetch"
    elif backend == "uva" and offload.uva.cpu_offload_gb > 0:
        # UVAOffloader can fall back to functional_call, replacing the
        # storage recorded by Channel-FP8 after packing.
        params = offload.uva.cpu_offload_params
        action = "offload"
    else:
        return

    # Both Core offloaders match whole segments on decoder-local names.
    for weight in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        name = f"ffn.experts.routed_experts.{weight}"
        if not params or any(f".{part}." in f".{name}." for part in params):
            raise ValueError(f"V4 decode cannot {action} packed expert parameter {name} ({backend})")


def validate(cfg):
    p = cfg.parallel_config
    spec = cfg.speculative_config
    if (not is_flash(cfg) or cfg.model_config.quantization != "compressed-tensors"
            or getattr(cfg.model_config.hf_config, "dspark_block_size", None) != 5):
        raise ValueError("Expected DeepSeek V4 Flash DSpark 5")
    if (not cfg.use_v2_model_runner or spec is None or spec.method != "dspark"
            or spec.num_speculative_tokens != 5 or cfg.lora_config
            or cfg.kernel_config.moe_backend != "deep_gemm" or not p.enable_expert_parallel
            or p.enable_eplb or p.enable_dbo or p.all2all_backend != "deepep_low_latency"
            or (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1)):
        raise ValueError("Expected V4 DSpark MRV2 TP1 DP8 EP8 with DeepEP LL")
    use_auto(cfg)
    _validate_offload(cfg)
    cache = cfg.cache_config
    if (cache.enable_prefix_caching or cache.swa_bounded_replay or cache.block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")):
        raise ValueError("V4 DSpark requires FP8 KV, block 256, no prefix cache or SWA replay")


def is_active():
    return bool(_entries)


def check_health():
    registry = _registry()
    for name, (_, cls) in _MODELS.items():
        owner = registry.models.get(name)
        if owner is None or owner is not _entries.get(name) or _key(owner) != (_MODULE, cls):
            raise ExtensionCommitError(f"Lost V4 decode registration for {name}")


def activate(context):
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("V4 decode must be explicitly selected")
    if (dsv4_prefill.ENTRY in context.requested_extensions
            or dsv4_prefill.CAPABILITY in context.requested_capabilities):
        raise ValueError("V4 prefill and decode require separate processes")
    if _entries:
        return check_health()
    registry = _registry()
    for name, (native, _) in _MODELS.items():
        if _key(registry.models.get(name)) != ("vllm.models.deepseek_v4", native):
            raise RuntimeError(f"Refusing to replace foreign {name} registration")
    try:
        for name, (_, cls) in _MODELS.items():
            registry.register_model(name, f"{_MODULE}:{cls}")
            _entries[name] = registry.models[name]
        check_health()
    except BaseException as exc:
        raise ExtensionCommitError("Failed to register standalone V4 decode") from exc


def extension_spec():
    return ExtensionSpec(name="das-hcu-dsv4-decode", api_version=1, priority=104,
                         capabilities=frozenset({CAPABILITY}), activate=activate,
                         check_health=check_health, **dsv4_prefill._ROLE_OPTIONS)
