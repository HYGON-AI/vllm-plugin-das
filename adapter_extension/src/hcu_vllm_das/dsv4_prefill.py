# SPDX-License-Identifier: Apache-2.0
"""Opt-in DeepSeek V4 Flash PCP8 model, discovered without importing Core."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .dsv41 import profile_worker

ENTRY = "das_hcu_dsv4_prefill"
ARCH = "DeepseekV4ForCausalLM"
CAPABILITY = "dsv4-prefill"
_TARGET = ("hcu_vllm_das.models.dsv4_prefill", "HcuV4PrefillForCausalLM")
_entry = None
_draft_entry = None
_DRAFT = ("hcu_vllm_das.models.dsv4_decode", "HcuV4DraftForCausalLM")

# The shared quantization providers publish the same Core model names.
# Only an explicitly requested standalone role takes precedence. Older
# API1 hosts still support standalone installs and reject foreign owners.
_ROLE_OPTIONS = (
    {"optional_alternatives": frozenset({
        "das_hcu_dsv4_channel_fp8", "das_hcu_dsv4_slimquant",
    })}
    if hasattr(ExtensionSpec, "optional_alternatives") else {}
)


def is_v4(cfg):
    hf = getattr(getattr(cfg, "model_config", None), "hf_config", None)
    return getattr(hf, "model_type", None) == "deepseek_v4"


def is_flash(cfg):
    if not is_v4(cfg):
        return False
    hf = cfg.model_config.hf_config
    fields = ("num_hidden_layers", "hidden_size", "moe_intermediate_size",
              "n_routed_experts", "num_experts_per_tok", "num_attention_heads",
              "head_dim", "index_head_dim", "index_topk")
    return tuple(getattr(hf, field, None) for field in fields) == (
        43, 4096, 2048, 256, 6, 64, 512, 128, 512)


def requires_pcp_worker(cfg):
    """Only the explicitly published Flash PCP8 model needs V4State.runner."""
    return (_entry is not None and is_flash(cfg)
            and cfg.parallel_config.prefill_context_parallel_size == 8)


def validate(cfg):
    p, m, cache = cfg.parallel_config, cfg.model_config, cfg.cache_config
    if not is_flash(cfg):
        raise ValueError("Expected DeepSeek V4 Flash with 256 routed experts")
    if (p.prefill_context_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
            p.data_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1) or (
        not p.enable_expert_parallel or p.enable_eplb or p.enable_dbo
        or p.all2all_backend != "deepep_high_throughput"
        or cfg.kernel_config.moe_backend not in ("deep_gemm", "deep_gemm_mega_moe")
    ):
        raise ValueError("V4 prefill requires PCP8 EP8, DeepEP HT and static DeepGEMM placement")
    if (not m.enforce_eager or not cfg.use_v2_model_runner
            or cfg.kv_transfer_config or cfg.lora_config or cache.enable_prefix_caching
            or cache.swa_bounded_replay or cache.block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")
            or m.quantization != "compressed-tensors"):
        raise ValueError("V4 prefill requires standalone eager MRV2 with Channel FP8 and FP8 KV")
    if "dsv4_all2all_backend" in (getattr(cfg, "additional_config", None) or {}):
        raise ValueError("V4 PCP8 prefill requires DeepEP HT without dsv4_all2all_backend")
    spec = cfg.speculative_config
    if spec is not None:
        if _entry is not None and _draft_entry is None:
            raise ValueError("V4 prefill cannot use a foreign DSpark draft registration")
        draft = getattr(spec, "draft_model_config", None)
        draft_hf = getattr(draft, "hf_config", None)
        if (getattr(spec, "method", None) != "dspark"
                or getattr(draft_hf, "model_type", None) != "deepseek_v4"
                or getattr(draft_hf, "dspark_block_size", None) != 5
                or spec.num_speculative_tokens != 5
                or not getattr(draft, "enforce_eager", False)
                or getattr(spec, "enable_adaptive_verification", False)
                or spec.moe_backend != "deep_gemm"
                or cfg.kernel_config.moe_backend != "deep_gemm_mega_moe"):
            raise ValueError("V4 PCP8 requires MegaMoE and eager DSpark 5 with a DeepGEMM draft")
    if p.worker_cls != profile_worker.WORKER:
        raise ValueError(f"V4 prefill requires --worker-cls {profile_worker.WORKER} "
                         "or automatic HCU worker selection")


def _registry():
    from vllm.model_executor.models.registry import ModelRegistry
    return ModelRegistry


def _key(entry):
    return getattr(entry, "module_name", None), getattr(entry, "class_name", None)


def is_active():
    return _entry is not None


def check_health():
    if _entry is None or _registry().models.get(ARCH) is not _entry or _key(_entry) != _TARGET:
        raise ExtensionCommitError("DeepSeek V4 prefill model registration changed")
    if _draft_entry is not None and (
            _registry().models.get("DSparkDraftModel") is not _draft_entry
            or _key(_draft_entry) != _DRAFT):
        raise ExtensionCommitError("DeepSeek V4 prefill draft registration changed")


def activate(context):
    global _entry, _draft_entry
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("DeepSeek V4 prefill requires an explicit extension request")
    if ("das_hcu_dsv4_decode" in context.requested_extensions
            or "dsv4-decode" in context.requested_capabilities):
        raise ValueError("V4 prefill and decode require separate processes")
    if _entry is not None:
        return check_health()
    registry = _registry()
    if _key(registry.models.get(ARCH)) != ("vllm.models.deepseek_v4", ARCH):
        raise RuntimeError("Refusing to overwrite foreign DeepSeek V4 registration")
    # Activation precedes CLI parsing. Publish the lazy draft class alongside
    # the target, but only --speculative-config actually builds a drafter.
    native_draft = _key(registry.models.get("DSparkDraftModel")) == (
        "vllm.models.deepseek_v4", "DSparkDeepseekV4ForCausalLM")
    from vllm.platforms import current_platform

    try:
        profile_worker.install(current_platform)
        registry.register_model(ARCH, ":".join(_TARGET))
        if native_draft:
            registry.register_model("DSparkDraftModel", ":".join(_DRAFT))
            _draft_entry = registry.models["DSparkDraftModel"]
        _entry = registry.models[ARCH]
        check_health()
    except BaseException as exc:
        raise ExtensionCommitError("V4 prefill model publication failed") from exc


def extension_spec():
    return ExtensionSpec(name="das-hcu-dsv4-prefill", api_version=1, priority=103,
                         capabilities=frozenset({CAPABILITY}), activate=activate,
                         check_health=check_health, **_ROLE_OPTIONS)
