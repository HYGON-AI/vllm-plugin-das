# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 TP8 architectures and channel W4A8 quantization."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

_ARCH = "HYV4TP8ForCausalLM"
_publication = None


def check_health():
    if _publication is None:
        raise RuntimeError("HY4 TP8 is not active")
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.models import ModelRegistry

    entry, config = _publication
    if (ModelRegistry.models.get(_ARCH) is not entry
            or get_quantization_config(config.get_name()) is not config):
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

    name = HY4TP8W4A8Config.get_name()
    if _ARCH in ModelRegistry.models or name in QUANTIZATION_METHODS:
        raise RuntimeError("HY4 TP8 model or quantization already registered")
    try:
        register_quantization_config(name)(HY4TP8W4A8Config)
        ModelRegistry.register_model(_ARCH, f"hcu_vllm_das.models.hy4_standard.tp8:{_ARCH}")
        _publication = (ModelRegistry.models[_ARCH], HY4TP8W4A8Config)
        check_health()
    except BaseException as error:
        raise ExtensionCommitError("HY4 TP8 publication failed") from error


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-hy4-tp8", api_version=1, priority=101,
        capabilities=frozenset({"hy4-tp8"}), activate=activate, check_health=check_health,
    )
