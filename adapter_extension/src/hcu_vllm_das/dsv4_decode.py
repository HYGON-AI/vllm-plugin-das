# SPDX-License-Identifier: Apache-2.0
"""Opt-in V4 Flash DSpark model entries for standalone DP8 decode."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .dsv4_prefill import ARCH, _key, _registry, is_v4

ENTRY = "das_hcu_dsv4_decode"
CAPABILITY = "dsv4-decode"
_MODULE = "hcu_vllm_das.models.dsv4_decode"
_MODELS = {
    ARCH: (ARCH, "HcuV4DecodeForCausalLM"),
    "DSparkDraftModel": ("DSparkDeepseekV4ForCausalLM", "HcuV4DraftForCausalLM"),
}
_entries = {}


def validate(cfg):
    p = cfg.parallel_config
    spec = cfg.speculative_config
    hf = cfg.model_config.hf_config
    if (not is_v4(cfg) or (hf.num_hidden_layers, hf.hidden_size, hf.n_routed_experts,
            hf.num_experts_per_tok, hf.moe_intermediate_size, hf.index_topk,
            getattr(hf, "dspark_block_size", None)) != (43, 4096, 256, 6, 2048, 512, 5)):
        raise ValueError("Expected DeepSeek V4 Flash DSpark 5")
    if (not cfg.use_v2_model_runner or spec is None or spec.method != "dspark"
            or spec.num_speculative_tokens != 5 or cfg.lora_config
            or cfg.kernel_config.moe_backend != "deep_gemm" or not p.enable_expert_parallel
            or p.enable_eplb or p.enable_dbo or p.all2all_backend != "deepep_low_latency"
            or (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
                p.prefill_context_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1)):
        raise ValueError("Expected V4 DSpark MRV2 TP1 DP8 EP8 with DeepEP LL")
    cache = cfg.cache_config
    if (cache.enable_prefix_caching or cache.block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")):
        raise ValueError("V4 DSpark requires FP8 KV, block 256, no prefix cache")


def check_health():
    registry = _registry()
    for name, (_, cls) in _MODELS.items():
        owner = registry.models.get(name)
        if owner is None or owner is not _entries.get(name) or _key(owner) != (_MODULE, cls):
            raise ExtensionCommitError(f"Lost V4 decode registration for {name}")


def activate(context):
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("V4 decode must be explicitly selected")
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
                         check_health=check_health)
