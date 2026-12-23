# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 TP8 architectures and channel W4A8 quantization."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

_MODELS = {
    "HYV4TP8ForCausalLM": "tp8",
    "HYV4TP8VLForConditionalGeneration": "tp8",
    "HYV4TP8GraphVLForConditionalGeneration": "tp8_graph",
}
_publication = None


def check_health():
    if _publication is None:
        raise RuntimeError("HY4 TP8 is not active")
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.models import ModelRegistry

    entries, configs = _publication
    if (any(ModelRegistry.models.get(name) is not entry for name, entry in entries.items())
            or any(get_quantization_config(cls.get_name()) is not cls for cls in configs)):
        raise ExtensionCommitError("HY4 TP8 registration changed owner")


def activate(context):
    global _publication
    if ("hy4-tp8" not in context.requested_capabilities
            and "das_hcu_hy4_tp8" not in context.requested_extensions):
        raise RuntimeError("HY4 TP8 requires an explicit request")
    if _publication is not None:
        check_health()
        return
    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        register_quantization_config,
    )
    from vllm.model_executor.models import ModelRegistry

    from .models.hy4_standard.tp8 import HY4TP8W4A8Config
    from .models.hy4_standard.tp8_graph import HY4TP8GraphW4A8Config

    configs = (HY4TP8W4A8Config, HY4TP8GraphW4A8Config)
    if (any(name in ModelRegistry.models for name in _MODELS)
            or any(cls.get_name() in QUANTIZATION_METHODS for cls in configs)):
        raise RuntimeError("HY4 TP8 model or quantization already registered")
    try:
        for cls in configs:
            register_quantization_config(cls.get_name())(cls)
        for name, module in _MODELS.items():
            ModelRegistry.register_model(name, f"hcu_vllm_das.models.hy4_standard.{module}:{name}")
        _publication = ({name: ModelRegistry.models[name] for name in _MODELS}, configs)
        check_health()
    except BaseException as error:
        raise ExtensionCommitError("HY4 TP8 publication failed") from error


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-hy4-tp8", api_version=1, priority=101,
        capabilities=frozenset({"hy4-tp8"}), activate=activate, check_health=check_health,
    )
