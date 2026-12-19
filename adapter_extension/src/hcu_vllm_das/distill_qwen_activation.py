"""Lazily publish the model-scoped v0.28 dense optimization port."""

from hashlib import sha256
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import Version

from .adapter_api import adapter_module
from .environment import distill_qwen_nn_enabled
from . import qwen2_registry


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="distill-qwen-dense", error_type=ExtensionCommitError
)
_publication = None
_FACTOR = "VLLM_HCU_DISTILL_QWEN_POLICY"


def identity():
    source = b"".join(Path(__file__).with_name(name).read_bytes() for name in (
        "distill_qwen_dense.py", "qwen2_registry.py", "qwen2_dispatch.py", "nn_export.py",
    ))
    return f"distill-qwen-nn-v2:{distill_qwen_nn_enabled()}:{sha256(source).hexdigest()}"


def check_health():
    _lifecycle.require_runtime_healthy()
    from .nn_export import check_health as check_export_health
    check_export_health()
    if _publication is None:
        return
    qwen2_registry.check_route(
        "deepseek-r1-distill-qwen-32b", "hcu_vllm_das.distill_qwen_dense",
        "HcuDistillQwenForCausalLM", distill_qwen_nn_enabled,
    )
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
        if _FACTOR in envs.environment_variables:
            raise RuntimeError("Distill-Qwen found a foreign compile factor")
        policy = identity()
        registry, entry = qwen2_registry.register_route(
            "deepseek-r1-distill-qwen-32b", "hcu_vllm_das.distill_qwen_dense",
            "HcuDistillQwenForCausalLM", distill_qwen_nn_enabled,
        )
        envs.environment_variables[_FACTOR] = identity
        _publication = registry, entry, policy

    _lifecycle.run_once("distill-qwen-dense", publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-distill-qwen-dense",
        api_version=1,
        priority=97,
        capabilities=frozenset({"distill-qwen-nn"}) if distill_qwen_nn_enabled() else frozenset(),
        activate=activate,
        check_health=check_health,
    )
