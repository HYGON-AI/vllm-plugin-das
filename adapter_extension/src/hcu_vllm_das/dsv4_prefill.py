# SPDX-License-Identifier: Apache-2.0
"""Opt-in DeepSeek V4 Flash PCP8 model, discovered without importing Core."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

ENTRY = "das_hcu_dsv4_prefill"
ARCH = "DeepseekV4ForCausalLM"
CAPABILITY = "dsv4-prefill"
_TARGET = ("hcu_vllm_das.models.dsv4_prefill", "HcuV4PrefillForCausalLM")
_entry = None


def is_v4(cfg):
    hf = getattr(getattr(cfg, "model_config", None), "hf_config", None)
    return getattr(hf, "model_type", None) == "deepseek_v4"


def validate(cfg):
    p, m, cache = cfg.parallel_config, cfg.model_config, cfg.cache_config
    hf = m.hf_config
    if not is_v4(cfg) or (
        hf.num_hidden_layers, hf.hidden_size, hf.moe_intermediate_size,
        hf.n_routed_experts, hf.num_experts_per_tok, hf.num_attention_heads,
        hf.head_dim, hf.index_head_dim, hf.index_topk
    ) != (43, 4096, 2048, 256, 6, 64, 512, 128, 512):
        raise ValueError("Expected DeepSeek V4 Flash with 256 routed experts")
    if (p.prefill_context_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
            p.data_parallel_size, p.decode_context_parallel_size) != (8, 1, 1, 1, 1) or (
        not p.enable_expert_parallel or p.enable_eplb or p.enable_dbo
        or p.all2all_backend != "deepep_high_throughput"
        or cfg.kernel_config.moe_backend not in ("deep_gemm", "deep_gemm_mega_moe")
    ):
        raise ValueError("V4 prefill requires PCP8 EP8, DeepEP HT and static DeepGEMM placement")
    if (not m.enforce_eager or not cfg.use_v2_model_runner or cfg.speculative_config
            or cfg.kv_transfer_config or cfg.lora_config or cache.enable_prefix_caching
            or cache.swa_bounded_replay or cache.block_size != 256
            or cache.cache_dtype not in ("fp8", "fp8_ds_mla")
            or m.quantization != "compressed-tensors"):
        raise ValueError("V4 prefill requires standalone eager MRV2 with Channel FP8 and FP8 KV")


def _registry():
    from vllm.model_executor.models.registry import ModelRegistry
    return ModelRegistry


def _key(entry):
    return getattr(entry, "module_name", None), getattr(entry, "class_name", None)


def check_health():
    if _entry is None or _registry().models.get(ARCH) is not _entry or _key(_entry) != _TARGET:
        raise ExtensionCommitError("DeepSeek V4 prefill model registration changed")


def activate(context):
    global _entry
    if ENTRY not in context.requested_extensions and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("DeepSeek V4 prefill requires an explicit extension request")
    if _entry is not None:
        return check_health()
    registry = _registry()
    if _key(registry.models.get(ARCH)) != ("vllm.models.deepseek_v4", ARCH):
        raise RuntimeError("Refusing to overwrite foreign DeepSeek V4 registration")
    try:
        registry.register_model(ARCH, ":".join(_TARGET))
        _entry = registry.models[ARCH]
        check_health()
    except BaseException as exc:
        raise ExtensionCommitError("V4 prefill model publication failed") from exc


def extension_spec():
    return ExtensionSpec(name="das-hcu-dsv4-prefill", api_version=1, priority=103,
                         capabilities=frozenset({CAPABILITY}), activate=activate,
                         check_health=check_health)
