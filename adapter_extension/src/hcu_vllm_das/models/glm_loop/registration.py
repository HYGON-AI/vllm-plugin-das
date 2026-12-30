# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register GLM-5.4 through public vLLM model and config hooks."""
from __future__ import annotations

from copy import deepcopy
from functools import wraps

from hcu_adapter.extensions import ExtensionCommitError
from vllm.model_executor.models.config import GlmMoeDsaForCausalLM
from vllm.transformers_utils.model_arch_config_convertor import (
    DeepSeekMTPModelArchConfigConvertor,
    ModelArchConfigConvertorBase,
)

from .common.layout import _expand_quantization_exclusions, expand_glm_loop_config
from .config import GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig


class GlmLoopArchitecture(ModelArchConfigConvertorBase):
    def is_deepseek_mla(self):
        return getattr(self.hf_text_config, "kv_lora_rank", None) is not None


class GlmLoopDraftArchitecture(GlmLoopArchitecture, DeepSeekMTPModelArchConfigConvertor):
    pass


class GlmLoopModelConfig(GlmMoeDsaForCausalLM):
    @staticmethod
    def verify_and_update_config(vllm_config):
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from .common.kv_config import GlmLoopKVCacheOptions

        GlmMoeDsaForCausalLM.verify_and_update_config(vllm_config)
        if vllm_config.model_config.hf_text_config.loop_swa_window % 128:
            raise ValueError("GLM Loop window must be a multiple of 128")
        if GlmLoopKVCacheOptions.from_vllm_config(vllm_config).layer_sharding:
            raise ValueError("GLM Loop KV layer sharding requires newer Core support")
        attention = vllm_config.attention_config
        packed = vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
        required = (AttentionBackendEnum.FLASHMLA_SPARSE if packed
                    else AttentionBackendEnum.ROCM_AITER_MLA_SPARSE)
        if packed:
            from hcu_vllm_das.environment import optional_custom_ops_allowed
            if not optional_custom_ops_allowed():
                raise ValueError("GLM Loop packed sparse banks require HCU custom ops")
        if attention.backend not in (None, required):
            raise ValueError(f"GLM Loop {vllm_config.cache_config.cache_dtype} "
                             f"requires {required.name}")
        attention.backend = required
        attention.sparse_mla_force_mqa = True

    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        expanded = hasattr(config, "loop_physical_num_hidden_layers")
        layout = expand_glm_loop_config(config)
        if model_config.hf_config is not config and not expanded:
            _expand_quantization_exclusions(model_config.hf_config, layout)
        model_config.model_arch_config = model_config.get_model_arch_config()


TARGETS = {
    "GlmLoopForConditionalGeneration": f"{__package__}.common.multimodal:GlmLoopForConditionalGeneration",
    "GlmLoopForCausalLM": f"{__package__}.hcu.model:GlmLoopForCausalLM",
    "GlmLoopMTPModel": f"{__package__}.hcu.mtp:GlmLoopMTP",
}


def draft_override(original):
    """Apply the upstream draft rewrite to GLM Loop only, before slot expansion."""
    @wraps(original)
    def override(hf_config, transformers_mtp_overrides=None):
        if transformers_mtp_overrides is not None or getattr(
            hf_config, "model_type", None
        ) not in ("glm_loop", "glm_loop_text"):
            return original(hf_config, transformers_mtp_overrides)
        text = deepcopy(hf_config.get_text_config())
        count = text.num_nextn_predict_layers
        if count < 1:
            raise ValueError("GLM Loop MTP requires num_nextn_predict_layers > 0")
        text.num_hidden_layers = (
            text.loop_prelude_layers + text.loop_layers + text.loop_coda_layers
        )
        if getattr(hf_config, "quantization_config", None) is not None:
            text.quantization_config = deepcopy(hf_config.quantization_config)
        text.model_type = "glm_loop_mtp"
        text.update({"n_predict": count, "architectures": ["GlmLoopMTPModel"]})
        return text

    return override


def rust_media_args(original):
    """Translate only the frontend's processor lookup, never the engine config."""
    @wraps(original)
    def build(args, model_config):
        payload = original(args, model_config)
        hf = getattr(model_config, "hf_config", None)
        if (getattr(hf, "model_type", None) != "glm_loop"
                or getattr(hf, "architectures", None) != ["GlmLoopForConditionalGeneration"]
                or getattr(hf, "vision_config", None) is None
                or getattr(args, "language_model_only", False)
                or getattr(model_config, "multimodal_config", None) is None):
            return payload
        # Core 0.36's Glm5NextProfilingProcessor delegates images to Rust.
        # The Rust registry recognizes the shared processor by model_type.
        overrides = payload.get("hf_overrides", {})
        if not isinstance(overrides, dict) or "model_type" in overrides:
            return payload
        return {**payload, "hf_overrides": {**overrides, "model_type": "glm5_next"}}

    return build


def register():
    from vllm.config.speculative import SpeculativeConfig
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, register_model_config
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.transformers_utils.model_arch_config_convertor import MODEL_ARCH_CONFIG_CONVERTORS

    existing = set(ModelRegistry.get_supported_archs())
    if "GlmLoopForConditionalGeneration" in existing:
        return ()
    configs = {cls.model_type: cls for cls in (
        GlmLoopConfig, GlmLoopTextConfig, GlmLoopVisionConfig
    )}
    converters = {
        "glm_loop": GlmLoopArchitecture,
        "glm_loop_text": GlmLoopArchitecture,
        "glm_loop_mtp": GlmLoopDraftArchitecture,
    }
    if (existing.intersection(TARGETS) or MODELS_CONFIG_MAP.keys() & TARGETS.keys()
            or configs.keys() & _CONFIG_REGISTRY.keys()
            or converters.keys() & MODEL_ARCH_CONFIG_CONVERTORS.keys()):
        raise RuntimeError("Partial GLM-5.4 registration already exists")

    publication = []
    try:
        for mapping, entries in ((_CONFIG_REGISTRY, configs),
                                 (MODEL_ARCH_CONFIG_CONVERTORS, converters)):
            for key, value in entries.items():
                mapping[key] = value
                publication.append((mapping, key, value))
        for name, target in TARGETS.items():
            if name != "GlmLoopMTPModel":
                register_model_config(name, GlmLoopModelConfig)
                publication.append((MODELS_CONFIG_MAP, name, GlmLoopModelConfig))
            ModelRegistry.register_model(name, target)
            publication.append((ModelRegistry.models, name, ModelRegistry.models[name]))
        # This backport reuses the eager V32 backbone. As with Core's GLM
        # DSA, dynamic DeepEP prefill needs a graph break around dispatch.
        from vllm.config import vllm as config_module
        from hcu_vllm_das.graph_defaults import register_breakable_architectures

        register_breakable_architectures(config_module, TARGETS)
        from vllm.v1 import utils as engine_utils
        engine_utils.rust_frontend_args = rust_media_args(engine_utils.rust_frontend_args)
        publication.append((vars(engine_utils), "rust_frontend_args", engine_utils.rust_frontend_args))
        SpeculativeConfig.hf_config_override = staticmethod(
            draft_override(SpeculativeConfig.hf_config_override)
        )
    except Exception as error:
        raise ExtensionCommitError("GLM Loop registration failed; restart") from error
    return tuple(publication)
