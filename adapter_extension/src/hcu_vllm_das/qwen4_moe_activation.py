# SPDX-License-Identifier: Apache-2.0
"""Register the released Qwen4 MoE checkpoint only when Core does not already own it."""

from functools import wraps

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import Version

_MODE = "qwen4"
_RENDERER = ("hcu_vllm_das.qwen4_moe_renderer", "Qwen4Renderer")
_TOKENIZER = ("vllm.tokenizers.hf", "CachedHfTokenizer")
_REASONING = ("hcu_vllm_das.qwen4_moe_parser", "Qwen4ReasoningParser")
_TOOL = ("hcu_vllm_das.qwen4_moe_parser", "Qwen4ToolParser")
_publication = None


def _select_native_renderer(original):
    @wraps(original)
    def verify(model_config):
        original(model_config)
        if model_config.tokenizer_mode == "auto" and getattr(
            model_config.hf_config, "hcu_qwen4_native_chat", False
        ):
            model_config.tokenizer_mode = _MODE

    return verify


def check_health():
    if _publication is None:
        raise RuntimeError("Qwen4 MoE extension has not activated")
    for namespace, key, expected in _publication:
        if key not in namespace or namespace[key] != expected:
            raise ExtensionCommitError(f"Qwen4 MoE registration changed for {key}")


def activate(context):
    global _publication
    version = Version(context.vllm_version)
    if version.epoch != 0 or version.release[:2] not in {(0, 33), (0, 36)}:
        raise RuntimeError("Qwen4 MoE compatibility requires vLLM 0.33 or 0.36")
    if _publication is not None:
        check_health()
        return

    from transformers import CONFIG_MAPPING, AutoConfig
    from vllm.config import ModelConfig
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    from .qwen4_moe_config import CORE_ARCH, MODEL_TYPE, RELEASED_ARCH, Qwen4MoeConfig

    architectures = ModelRegistry.get_supported_archs()
    frontend_owners = (
        _MODE in RENDERER_REGISTRY.renderers,
        _MODE in TokenizerRegistry.tokenizers,
        _MODE in ReasoningParserManager.list_registered(),
        _MODE in ToolParserManager.list_registered(),
    )
    if RELEASED_ARCH in architectures and all(frontend_owners):
        if version.release[:2] == (0, 36):
            from .qwen4 import native_ple

            native_ple.install()
        _publication = ()  # Core already owns the released checkpoint.
        return
    if RELEASED_ARCH in architectures or any(frontend_owners):
        raise RuntimeError("Qwen4 MoE already has a partial Core or plugin owner")
    if CORE_ARCH not in architectures:
        raise RuntimeError("Qwen4 MoE requires the Core Qwen4Exp model")
    if MODEL_TYPE in CONFIG_MAPPING:
        raise RuntimeError("Qwen4 MoE already has a Transformers config owner")

    verify_name = "_try_verify_and_update_model_config"
    verify = _select_native_renderer(getattr(ModelConfig, verify_name))
    try:
        AutoConfig.register(MODEL_TYPE, Qwen4MoeConfig)
        RENDERER_REGISTRY.register(_MODE, *_RENDERER)
        TokenizerRegistry.register(_MODE, *_TOKENIZER)
        ReasoningParserManager.register_lazy_module(_MODE, *_REASONING)
        ToolParserManager.register_lazy_module(_MODE, *_TOOL)
        for architecture in (CORE_ARCH, "Qwen4ExpForCausalLM", "Qwen4ExpMTP"):
            ModelRegistry.register_model(
                architecture, f"hcu_vllm_das.qwen4.model:{architecture}"
            )
        setattr(ModelConfig, verify_name, verify)
        _publication = (
            (CONFIG_MAPPING, MODEL_TYPE, Qwen4MoeConfig),
            (RENDERER_REGISTRY.renderers, _MODE, _RENDERER),
            (TokenizerRegistry.tokenizers, _MODE, _TOKENIZER),
            (ReasoningParserManager.lazy_parsers, _MODE, _REASONING),
            (ToolParserManager.lazy_parsers, _MODE, _TOOL),
            (vars(ModelConfig), verify_name, verify),
        )
        check_health()
    except Exception as error:
        raise ExtensionCommitError("Qwen4 MoE registration failed; restart") from error


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-qwen4-moe",
        api_version=1,
        priority=71,
        capabilities=frozenset({"qwen4-moe-model"}),
        activate=activate,
        check_health=check_health,
    )
