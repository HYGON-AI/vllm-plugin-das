# SPDX-License-Identifier: Apache-2.0
"""Lazy publication of the scoped QwQ model composition."""
from .adapter_api import adapter_module
from hcu_adapter.extensions import ExtensionSpec, ExtensionCommitError
ProcessLocalLifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle
_lifecycle = ProcessLocalLifecycle(runtime_action="qwq-dense", error_type=ExtensionCommitError)
_publication = None
MODULE = "hcu_vllm_das.qwq_dense"
FACTOR = "VLLM_HCU_QWQ_DENSE_POLICY"

def identity():
    from pathlib import Path
    from hashlib import sha256
    from importlib.metadata import version, PackageNotFoundError
    from .environment import _flag
    try:
        vendor = version("lightop")
    except PackageNotFoundError:
        vendor = "unavailable"
    return "qwq-nn-silu-v1:" + vendor + ":" + str(_flag("VLLM_HCU_USE_CUSTOM_OPS", default=True)) + ":" + sha256(
        Path(__file__).with_name("qwq_dense.py").read_bytes()).hexdigest()

def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is not None:
        from vllm import envs
        from vllm.model_executor.models.registry import ModelRegistry
        registry, entry = _publication
        if (registry is not ModelRegistry
                or registry.models.get("Qwen2ForCausalLM") is not entry
                or envs.environment_variables.get(FACTOR) is not identity):
            raise ExtensionCommitError("QwQ dense publication changed owner")

def install():
    def publish():
        global _publication
        from vllm.model_executor.models.registry import ModelRegistry
        from vllm import envs
        if _publication is not None:
            check_health()
            return
        entry = ModelRegistry.models["Qwen2ForCausalLM"]
        if (entry.module_name, entry.class_name) != (
                "vllm.model_executor.models.qwen2", "Qwen2ForCausalLM"):
            raise RuntimeError("QwQ found foreign Qwen2 registry owner")
        if FACTOR in envs.environment_variables:
            raise RuntimeError("QwQ found foreign compile factor")
        ModelRegistry.register_model("Qwen2ForCausalLM",
                                    MODULE + ":HcuQwQForCausalLM")
        envs.environment_variables[FACTOR] = identity
        _publication = ModelRegistry, ModelRegistry.models["Qwen2ForCausalLM"]
    _lifecycle.run_once("qwq-dense", publish)
    check_health()

def extension_spec():
    return ExtensionSpec(name="das-hcu-qwq-dense", api_version=1, priority=97,
                         capabilities=frozenset({"qwq-dense-nn-silu"}),
                         activate=lambda context: install(),
                         check_health=check_health)
