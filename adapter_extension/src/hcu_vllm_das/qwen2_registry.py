"""One lazy Qwen2 registry owner shared by independently enabled model ports."""

from hcu_adapter.extensions import ExtensionCommitError

from .adapter_api import adapter_module


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="qwen2-model-registry", error_type=ExtensionCommitError,
)
_publication = None
_routes = {}


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        return
    from vllm.model_executor.models.registry import ModelRegistry

    registry, entry = _publication
    if registry is not ModelRegistry or registry.models.get("Qwen2ForCausalLM") is not entry:
        raise ExtensionCommitError("Qwen2 registry owner or compile policy changed; restart")


def register_route(model_name, module_name, class_name, enabled):
    route = module_name, class_name, enabled
    if model_name in _routes and _routes[model_name] != route:
        raise ExtensionCommitError("Qwen2 model route has a foreign owner")

    def publish():
        global _publication
        if _publication is not None:
            check_health()
            return
        from vllm.model_executor.models.registry import ModelRegistry

        entry = ModelRegistry.models.get("Qwen2ForCausalLM")
        if (getattr(entry, "module_name", None), getattr(entry, "class_name", None)) != (
            "vllm.model_executor.models.transformers", "TransformersForCausalLM",
        ):
            raise RuntimeError("foreign Qwen2 registry owner")
        ModelRegistry.register_model(
            "Qwen2ForCausalLM", "hcu_vllm_das.qwen2_dispatch:HcuQwen2ForCausalLM",
        )
        _publication = ModelRegistry, ModelRegistry.models["Qwen2ForCausalLM"]

    _lifecycle.run_once("qwen2-model-registry", publish)
    check_health()
    _routes[model_name] = route
    return _publication


def check_route(model_name, module_name, class_name, enabled):
    check_health()
    if _routes.get(model_name) != (module_name, class_name, enabled):
        raise ExtensionCommitError("Qwen2 model route changed owner; restart")


def routes():
    check_health()
    return dict(_routes)
