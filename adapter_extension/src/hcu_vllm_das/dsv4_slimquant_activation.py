"""Publish the narrow V4 SlimQuant W4A8 compatibility route lazily."""

from hcu_vllm_das.version import TARGET_VLLM_RELEASE
from hashlib import sha256
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import InvalidVersion, Version

from .adapter_api import adapter_module

_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="dsv4-slimquant", error_type=ExtensionCommitError,
)
_publication = None
_runner_registration = None
_FACTOR = "VLLM_HCU_DSV4_SLIMQUANT_IMPLEMENTATION"
_MANAGER = "hcu_vllm_das.moe.deepep_auto.DeepEPAutoAll2AllManager"
_COMMUNICATOR = "hcu_vllm_das.moe.dsv4_communicator.HcuV4Communicator"
_MODELS = {
    "DeepseekV4ForCausalLM": "DeepseekV4ForCausalLM",
    "DSparkDraftModel": "DSparkDeepseekV4ForCausalLM",
}


def identity():
    import vllm

    root = Path(__file__).parent
    digest = sha256()
    for relative in (
        "dsv4_slimquant_activation.py", "models/dsv4_slimquant.py",
        "quantization/dsv4_slimquant.py", "quantization/dsv4_scale_loader.py",
        "quantization/dsv4_slimquant_weights.py", "moe/deepep_auto.py",
        "moe/dsv4_slimquant.py", "moe/ct_w4a8_runtime.py", "moe/ct_w4a8_prepare.py",
        "moe/dsv4_aiter.py", "models/hy_v4_flash/aiter_w4a8_moe.py",
        "moe/aiter_w4a8.py",
        "moe/aiter_plans.py", "moe/int8_experts.py", "environment.py",
        "dspark_agrs.py", "dspark_graph.py",
        "dsv4_config.py", "dsv4_graph.py", "dsv4_runner.py", "graph_defaults.py",
        "dsv4_registration.py", "models/dsv4_dispatch.py", "dsv4_breakable.py",
        "moe/dsv4_communicator.py", "slimquant_routes.py", "slimquant_packed_triton.py",
    ):
        digest.update(relative.encode())
        digest.update((root / relative).read_bytes())
    core_root = Path(vllm.__file__).resolve().parent
    for relative in (
        "forward_context.py", "v1/worker/gpu/cudagraph_utils.py",
        "v1/worker/gpu/model_runner.py", "config/parallel.py",
        "distributed/device_communicators/cuda_communicator.py",
    ):
        digest.update(relative.encode())
        digest.update((core_root / relative).read_bytes())
    return "dsv4-slimquant-v1:" + digest.hexdigest()


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        return
    from hcu_adapter.bridges.vllm_all2all import get_all2all_manager_cls, get_communicator_cls
    from .dsv4_config import require_backend_choice
    from hcu_adapter.bridges.vllm_model_runner import require_model_runner_factory
    from vllm import envs
    from vllm.model_executor.models.registry import ModelRegistry

    entries, policy = _publication
    require_backend_choice()
    require_model_runner_factory(_runner_registration)
    if (
        any(ModelRegistry.models.get(name) is not entry for name, entry in entries.items())
        or get_all2all_manager_cls("deepep_auto") != _MANAGER
        or get_communicator_cls("deepep_auto") != _COMMUNICATOR
        or envs.environment_variables.get(_FACTOR) is not identity
        or identity() != policy
    ):
        raise ExtensionCommitError("V4 SlimQuant W4A8 publication changed; restart")


def register_graph_defaults(module):
    from .dsv4_config import use_pro_tp16_graphs
    from .graph_defaults import register_breakable_architectures

    register_breakable_architectures(module, {"DeepseekV4ForCausalLM"}, when=use_pro_tp16_graphs)


def activate(context):
    try:
        version = Version(context.vllm_version or "")
    except InvalidVersion as error:
        raise RuntimeError("V4 SlimQuant W4A8 compatibility requires epoch-zero vLLM 0.36") from error
    if version.epoch != 0 or version.release[:2] != TARGET_VLLM_RELEASE[:2]:
        raise RuntimeError("V4 SlimQuant W4A8 compatibility requires epoch-zero vLLM 0.36")
    def publish():
        global _publication, _runner_registration
        if _publication is not None:
            check_health()
            return
        from hcu_adapter.bridges.vllm_all2all import register_all2all_backend
        from hcu_adapter.features.dsa.deepseek_v4_indexer import publish_compile_factor
        from .dsv4_config import publish_backend_choice
        from .dsv4_registration import publish as publish_shared
        from vllm import envs
        from vllm.config import vllm as config_module
        if _FACTOR in envs.environment_variables:
            raise RuntimeError("V4 SlimQuant W4A8 found a foreign compile factor")
        policy = identity()
        publish_compile_factor()
        publish_backend_choice()
        register_all2all_backend(
            "deepep_auto", _MANAGER, communicator_path=_COMMUNICATOR,
        )
        entries, _runner_registration = publish_shared()
        register_graph_defaults(config_module)
        envs.environment_variables[_FACTOR] = identity
        _publication = entries, policy

    _lifecycle.run_once("dsv4-slimquant", publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-dsv4-slimquant", api_version=1, priority=106,
        capabilities=frozenset({"dsv4-slimquant"}),
        activate=activate, check_health=check_health,
    )
