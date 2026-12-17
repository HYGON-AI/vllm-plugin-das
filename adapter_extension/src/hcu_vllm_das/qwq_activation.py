# SPDX-License-Identifier: Apache-2.0
"""Lazy publication of the scoped QwQ model composition."""
from .adapter_api import adapter_module
from . import qwen2_registry
from .environment import optional_custom_ops_allowed
from hcu_adapter.extensions import ExtensionSpec, ExtensionCommitError
ProcessLocalLifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle
_lifecycle = ProcessLocalLifecycle(runtime_action="qwq-dense", error_type=ExtensionCommitError)
_publication = None
MODULE = "hcu_vllm_das.qwq_dense"
FACTOR = "VLLM_HCU_QWQ_DENSE_POLICY"

def enabled():
    return optional_custom_ops_allowed()

def identity():
    from pathlib import Path
    from hashlib import sha256
    from importlib.metadata import version, PackageNotFoundError
    try:
        vendor = version("lightop")
    except PackageNotFoundError:
        vendor = "unavailable"
    source = b"".join(Path(__file__).with_name(name).read_bytes() for name in (
        "qwq_dense.py", "qwen2_registry.py", "qwen2_dispatch.py", "nn_export.py",
    ))
    return "qwq-nn-silu-v1:" + vendor + ":" + str(enabled()) + ":" + sha256(source).hexdigest()

def check_health():
    _lifecycle.require_runtime_healthy()
    from .nn_export import check_health as check_export_health
    check_export_health()
    if _publication is not None:
        qwen2_registry.check_route("qwq-32b", MODULE, "HcuQwQForCausalLM", enabled)
        from vllm import envs
        from vllm.model_executor.models.registry import ModelRegistry
        registry, entry, policy = _publication
        if (registry is not ModelRegistry
                or registry.models.get("Qwen2ForCausalLM") is not entry
                or envs.environment_variables.get(FACTOR) is not identity
                or identity() != policy):
            raise ExtensionCommitError("QwQ dense publication changed owner")

def install():
    def publish():
        global _publication
        from vllm.model_executor.models.registry import ModelRegistry
        from vllm import envs
        if _publication is not None:
            check_health()
            return
        if FACTOR in envs.environment_variables:
            raise RuntimeError("QwQ found foreign compile factor")
        policy = identity()
        registry, entry = qwen2_registry.register_route(
            "qwq-32b", MODULE, "HcuQwQForCausalLM", enabled,
        )
        envs.environment_variables[FACTOR] = identity
        _publication = registry, entry, policy
    _lifecycle.run_once("qwq-dense", publish)
    check_health()

def extension_spec():
    return ExtensionSpec(name="das-hcu-qwq-dense", api_version=1, priority=97,
                         capabilities=frozenset({"qwq-dense-nn-silu"}) if enabled() else frozenset(),
                         activate=lambda context: install(),
                         check_health=check_health)
