# SPDX-License-Identifier: Apache-2.0
"""Register GLM-5.3 channel INT4 without replacing Core compressed-tensors."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module

ENTRY = "das_hcu_glm53_channel_int4"
CAPABILITY = "glm53-channel-int4"
QUANTIZATION = "glm53-channel-int4"
FACTOR = "VLLM_HCU_GLM53_CHANNEL_INT4_POLICY"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(runtime_action=ENTRY)
_publication = None


def compile_factor():
    check_health()
    return _publication[3]


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("GLM-5.3 channel INT4 extension has not been activated")
    registry, factors, config, _ = _publication
    if (
        registry.QUANTIZATION_METHODS.count(QUANTIZATION) != 1
        or registry.get_quantization_config(QUANTIZATION) is not config
        or factors.get(FACTOR) is not compile_factor
    ):
        raise ExtensionCommitError("GLM-5.3 channel INT4 registration changed owner")


def activate(context):
    # Register the name before CLI parsing. The config owns checkpoint admission.
    def publish():
        global _publication
        from .extension import _require_vllm_release_line
        _require_vllm_release_line(context.vllm_version)

        from vllm import envs
        from vllm.model_executor.layers import quantization as registry
        from .quantization import glm53_channel_int4, indexer_weights

        factors = envs.environment_variables
        if QUANTIZATION in registry.QUANTIZATION_METHODS or FACTOR in factors:
            raise RuntimeError("GLM-5.3 channel INT4 found an existing registry owner")
        digest = sha256()
        here = Path(__file__).resolve().parent
        for asset in (
            "quantization/indexer_weights.py",
            "quantization/glm53_channel_int4.py", "quantization/ct_w4a8_schema.py",
            "quantization/ct_expert_inputs.py", "moe/aiter_w4a8.py",
            "qwen4/w4a8_policy.py", "models/hy_v4_flash/aiter_w4a8_moe.py",
            "models/hy_v4_flash/w4a8.py", "moe/aiter_plans.py", "moe/int8_experts.py",
            "models/hy_v4_flash/quantization.py", "glm53_channel_int4_activation.py",
        ):
            digest.update((here / asset).read_bytes())
        try:
            vendor = version("aiter")
        except PackageNotFoundError:
            vendor = "not-installed"
        policy = f"{QUANTIZATION}:{vendor}:{digest.hexdigest()}"
        config = glm53_channel_int4.Glm53PackedConfig
        try:
            registry.register_quantization_config(QUANTIZATION)(config)
            indexer_weights.install()
            factors[FACTOR] = compile_factor
            _publication = registry, factors, config, policy
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("GLM-5.3 channel INT4 publication failed") from error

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
