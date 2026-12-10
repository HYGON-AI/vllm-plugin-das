"""Lazily publish the model-scoped v0.28 dense optimization port."""

from hashlib import sha256
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import Version

from .adapter_api import adapter_module
from .environment import distill_qwen_nn_enabled


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="distill-qwen-dense", error_type=ExtensionCommitError
)
_publication = None
_FACTOR = "VLLM_HCU_DISTILL_QWEN_POLICY"


def identity():
    source = Path(__file__).with_name("distill_qwen_dense.py").read_bytes()
    return f"distill-qwen-nn-v2:{distill_qwen_nn_enabled()}:{sha256(source).hexdigest()}"


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        return
    from vllm import envs

    registry, entry, policy = _publication
    if (
        registry.models.get("Qwen2ForCausalLM") is not entry
        or envs.environment_variables.get(_FACTOR) is not identity
        or identity() != policy
    ):
        raise ExtensionCommitError("Distill-Qwen owner or compile policy changed; restart")


def activate(context):
    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("Distill-Qwen dense port requires vLLM 0.33")
    if _publication is not None:
        check_health()
        return

    def publish():
        global _publication
        from vllm import envs
        from vllm.model_executor.models.registry import ModelRegistry

        entry = ModelRegistry.models.get("Qwen2ForCausalLM")
        if (getattr(entry, "module_name", None), getattr(entry, "class_name", None)) != (
            "vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"
        ):
            raise RuntimeError("Distill-Qwen found a foreign Qwen2 registry owner")
        if _FACTOR in envs.environment_variables:
            raise RuntimeError("Distill-Qwen found a foreign compile factor")
        policy = identity()
        ModelRegistry.register_model(
            "Qwen2ForCausalLM",
            "hcu_vllm_das.distill_qwen_dense:HcuDistillQwenForCausalLM",
        )
        envs.environment_variables[_FACTOR] = identity
        _publication = ModelRegistry, ModelRegistry.models["Qwen2ForCausalLM"], policy

    _lifecycle.run_once("distill-qwen-dense", publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-distill-qwen-dense",
        api_version=1,
        priority=97,
        capabilities=frozenset({"distill-qwen-nn"}),
        activate=activate,
        check_health=check_health,
    )
