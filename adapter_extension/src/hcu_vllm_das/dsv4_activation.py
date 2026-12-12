"""Publish the narrow V4 Channel-FP8 compatibility route lazily."""

from hashlib import sha256
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from packaging.version import InvalidVersion, Version

from .adapter_api import adapter_module

_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="dsv4-channel-fp8", error_type=ExtensionCommitError,
)
_publication = None
_runner_registration = None
_FACTOR = "VLLM_HCU_DSV4_CHANNEL_FP8_IMPLEMENTATION"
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
        "dsv4_activation.py", "models/dsv4_channel_fp8.py",
        "quantization/dsv4_channel_fp8.py", "quantization/dsv4_scale_loader.py",
        "quantization/channel_fp8_moe.py", "moe/deepep_auto.py",
        "moe/channel_fp8_runtime.py", "moe/channel_fp8_prepare.py",
        "dspark_agrs.py", "dspark_graph.py",
        "dsv4_config.py", "dsv4_graph.py", "dsv4_runner.py",
        "moe/dsv4_communicator.py",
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
    return "dsv4-channel-fp8-v1:" + digest.hexdigest()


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
        raise ExtensionCommitError("V4 Channel-FP8 publication changed; restart")


def activate(context):
    try:
        version = Version(context.vllm_version or "")
    except InvalidVersion as error:
        raise RuntimeError("V4 Channel-FP8 compatibility requires epoch-zero vLLM 0.33") from error
    if version.epoch != 0 or version.release[:2] != (0, 33):
        raise RuntimeError("V4 Channel-FP8 compatibility requires epoch-zero vLLM 0.33")
    if _publication is not None:
        check_health()
        return

    def publish():
        global _publication, _runner_registration
        from hcu_adapter.bridges.vllm_all2all import register_all2all_backend
        from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory
        from hcu_adapter.features.dsa.deepseek_v4_indexer import publish_compile_factor
        from .dsv4_config import publish_backend_choice
        from .dsv4_graph import create_runner, matches
        from vllm import envs
        from vllm.model_executor.models.registry import ModelRegistry
        if _FACTOR in envs.environment_variables:
            raise RuntimeError("V4 Channel-FP8 found a foreign compile factor")
        for name, class_name in _MODELS.items():
            entry = ModelRegistry.models.get(name)
            if (getattr(entry, "module_name", None) != "vllm.models.deepseek_v4"
                    or getattr(entry, "class_name", None) != class_name):
                raise RuntimeError(f"V4 model {name!r} has an unknown existing owner")
        policy = identity()
        publish_compile_factor()
        publish_backend_choice()
        register_all2all_backend(
            "deepep_auto", _MANAGER, communicator_path=_COMMUNICATOR,
        )
        _runner_registration = register_model_runner_factory(
            "dsv4-channel-fp8", matches=matches, create=create_runner,
        )
        for name, class_name in _MODELS.items():
            ModelRegistry.register_model(name, f"hcu_vllm_das.models.dsv4_channel_fp8:{class_name}")
        envs.environment_variables[_FACTOR] = identity
        _publication = {name: ModelRegistry.models[name] for name in _MODELS}, policy

    _lifecycle.run_once("dsv4-channel-fp8", publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-dsv4-channel-fp8", api_version=1, priority=106,
        capabilities=frozenset({"dsv4-channel-fp8"}),
        activate=activate, check_health=check_health,
    )
