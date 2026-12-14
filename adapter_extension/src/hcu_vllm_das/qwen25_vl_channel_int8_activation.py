# SPDX-License-Identifier: Apache-2.0
"""Register the Qwen2.5-VL channel-INT8 IPC loader extension."""

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_qwen25_vl_channel_int8"
CAPABILITY = "qwen25-vl-channel-int8-ipc"
QUANTIZATION = "qwen25-vl-channel-int8-ipc"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action=ENTRY
)
_publication = None


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("Qwen2.5-VL channel INT8 extension has not been activated")
    registry, config = _publication
    if (
        registry.QUANTIZATION_METHODS.count(QUANTIZATION) != 1
        or registry.get_quantization_config(QUANTIZATION) is not config
    ):
        raise ExtensionCommitError("Qwen2.5-VL channel INT8 registration changed owner")


def activate(context):
    if (
        ENTRY not in context.requested_extensions
        and CAPABILITY not in context.requested_capabilities
    ):
        raise RuntimeError("Qwen2.5-VL channel INT8 IPC requires an explicit extension request")

    def publish():
        global _publication
        from .extension import _require_vllm_033_release_line

        _require_vllm_033_release_line(context.vllm_version)
        from vllm.model_executor.layers import quantization as registry

        if QUANTIZATION in registry.QUANTIZATION_METHODS:
            raise RuntimeError("Qwen2.5-VL channel INT8 found an existing registry owner")

        from .quantization.qwen25_vl_channel_int8 import Qwen25VLChannelInt8Config

        try:
            registry.register_quantization_config(QUANTIZATION)(Qwen25VLChannelInt8Config)
            _publication = registry, Qwen25VLChannelInt8Config
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("Qwen2.5-VL channel INT8 publication failed") from error

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY,
        api_version=1,
        priority=53,
        capabilities=frozenset({CAPABILITY}),
        activate=activate,
        check_health=check_health,
    )
