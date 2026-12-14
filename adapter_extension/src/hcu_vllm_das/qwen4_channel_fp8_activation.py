# SPDX-License-Identifier: Apache-2.0
"""Publish the explicitly selected Qwen4 channel-FP8 quantization config."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_qwen4_channel_fp8"
CAPABILITY = "qwen4-channel-fp8"
QUANTIZATION = "qwen4-aiter-channel-fp8"
FACTOR = "VLLM_HCU_QWEN4_CHANNEL_FP8_POLICY"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action=ENTRY
)
_publication = None


def compile_factor():
    check_health()
    return _publication[3]


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("Qwen4 channel FP8 extension has not been activated")
    registry, factors, config, _ = _publication
    if (
        registry.QUANTIZATION_METHODS.count(QUANTIZATION) != 1
        or registry.get_quantization_config(QUANTIZATION) is not config
        or factors.get(FACTOR) is not compile_factor
    ):
        raise ExtensionCommitError("Qwen4 channel FP8 registration changed owner")


def activate(context):
    if (
        ENTRY not in context.requested_extensions
        and CAPABILITY not in context.requested_capabilities
    ):
        raise RuntimeError("Qwen4 channel FP8 requires an explicit extension request")

    def publish():
        global _publication
        from packaging.version import Version
        from vllm import envs
        from vllm.model_executor.layers import quantization as registry

        from .moe import aiter_fp8
        from .quantization import qwen4_channel_fp8

        api_version = Version(context.vllm_version or "0")
        if api_version.epoch or api_version.release[:2] != (0, 33):
            raise RuntimeError("Qwen4 channel FP8 requires vLLM 0.33")
        factors = envs.environment_variables
        if QUANTIZATION in registry.QUANTIZATION_METHODS or FACTOR in factors:
            raise RuntimeError("Qwen4 channel FP8 found an existing registry owner")

        digest = sha256()
        for module in (qwen4_channel_fp8, aiter_fp8):
            digest.update(Path(module.__file__).read_bytes())
        policy = (
            f"{QUANTIZATION}:{version('aiter')}:{version('boltops')}:{digest.hexdigest()}"
        )
        config = qwen4_channel_fp8.Qwen4ChannelFp8Config
        try:
            registry.register_quantization_config(QUANTIZATION)(config)
            factors[FACTOR] = compile_factor
            _publication = registry, factors, config, policy
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("Qwen4 channel FP8 publication failed") from error

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY,
        api_version=1,
        priority=96,
        capabilities=frozenset({CAPABILITY}),
        activate=activate,
        check_health=check_health,
    )
