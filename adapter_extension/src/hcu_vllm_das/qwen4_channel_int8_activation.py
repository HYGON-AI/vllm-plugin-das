# SPDX-License-Identifier: Apache-2.0
"""Publish the scoped compressed-tensors Qwen4 channel-INT8 config."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_qwen4_channel_int8"
CAPABILITY = "qwen4-channel-int8"
QUANTIZATION = "qwen4-aiter-channel-int8"
FACTOR = "VLLM_HCU_QWEN4_CHANNEL_INT8_POLICY"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(runtime_action=ENTRY)
_publication = None


def compile_factor():
    check_health()
    return _publication[3]


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("Qwen4 channel INT8 extension has not been activated")
    registry, factors, config, _ = _publication
    if (
        registry.QUANTIZATION_METHODS.count(QUANTIZATION) != 1
        or registry.get_quantization_config(QUANTIZATION) is not config
        or factors.get(FACTOR) is not compile_factor
    ):
        raise ExtensionCommitError("Qwen4 channel INT8 registration changed owner")


def activate(context):
    # Register the name before CLI parsing. The config owns checkpoint admission.
    def publish():
        global _publication
        from .extension import _require_vllm_033_release_line
        _require_vllm_033_release_line(context.vllm_version)

        from vllm import envs
        from vllm.model_executor.layers import quantization as registry
        from .attention import qwen4_qsa
        from .quantization import channel_kv_cache, mtp_int8, qwen4_channel_int8

        factors = envs.environment_variables
        if QUANTIZATION in registry.QUANTIZATION_METHODS or FACTOR in factors:
            raise RuntimeError("Qwen4 channel INT8 found an existing registry owner")
        digest = sha256()
        for module in (
            qwen4_channel_int8, channel_kv_cache, qwen4_qsa, mtp_int8,
        ):
            digest.update(Path(module.__file__).read_bytes())
        digest.update((Path(__file__).parent / "qwen4" / "model.py").read_bytes())
        policy = f"{QUANTIZATION}:{version('flash-attn')}:{digest.hexdigest()}"
        config = qwen4_channel_int8.Qwen4ChannelInt8Config
        try:
            registry.register_quantization_config(QUANTIZATION)(config)
            factors[FACTOR] = compile_factor
            _publication = registry, factors, config, policy
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("Qwen4 channel INT8 publication failed") from error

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
