"""Dispatch exact checkpoint identities without replacing the Core fallback."""

from importlib import import_module

from vllm.model_executor.models.transformers import TransformersForCausalLM as Qwen2ForCausalLM

from .qwen2_registry import routes


class HcuQwen2ForCausalLM(Qwen2ForCausalLM):
    def __new__(cls, *, vllm_config, prefix=""):
        if cls is not HcuQwen2ForCausalLM:
            return super().__new__(cls)
        name = str(vllm_config.model_config.model).rstrip("/").rsplit("/", 1)[-1].lower()
        route = routes().get(name)
        if route is not None:
            module_name, class_name, enabled = route
            if enabled():
                module = import_module(module_name)
                if module.is_target(vllm_config):
                    return getattr(module, class_name)(vllm_config=vllm_config, prefix=prefix)
        return Qwen2ForCausalLM(vllm_config=vllm_config, prefix=prefix)
