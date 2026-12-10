"""Normalize opted-in NN tensors only at the official sharded export boundary."""

from functools import wraps
from inspect import signature

from hcu_adapter.extensions import ExtensionCommitError

from .adapter_api import adapter_module


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="qwen2-nn-export", error_type=ExtensionCommitError,
)
_publication = None


class _ExportState:
    def __init__(self, model, names):
        self.model = model
        self.names = names

    def state_dict(self):
        state = self.model.state_dict()
        storages = {}
        for name, tensor in state.items():
            if tensor.numel():
                key = tensor.device, tensor.untyped_storage().data_ptr()
                storages.setdefault(key, []).append(name)
        names = set(self.names)
        for name in self.names:
            tensor = state[name]
            key = tensor.device, tensor.untyped_storage().data_ptr()
            for alias in storages.get(key, ()):
                other = state[alias]
                if (other.dtype, other.storage_offset(), other.shape, other.stride()) != (
                    tensor.dtype, tensor.storage_offset(), tensor.shape, tensor.stride(),
                ):
                    raise RuntimeError("NN export requires identical aliases or disjoint storages")
                names.add(alias)
        copies = {}
        for name in names:
            tensor = state[name]
            key = (tensor.device, tensor.dtype, tensor.untyped_storage().data_ptr(),
                   tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()))
            if key not in copies:
                copies[key] = tensor.to(device="cpu").contiguous()
            state[name] = copies[key]
        return state


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is not None:
        from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader

        loader, wrapper = _publication
        if loader is not ShardedStateLoader or loader.save_model is not wrapper:
            raise ExtensionCommitError("NN sharded export changed owner; restart")


def install():
    def publish():
        global _publication
        if _publication is not None:
            check_health()
            return
        from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader

        original = ShardedStateLoader.save_model
        parameters = tuple(signature(original).parameters.values())
        if (
            original.__module__ != ShardedStateLoader.__module__
            or hasattr(original, "__wrapped__")
            or original.__qualname__ != "ShardedStateLoader.save_model"
            or tuple(parameter.name for parameter in parameters) != ("model", "path", "pattern", "max_size")
            or any(parameter.kind != parameter.POSITIONAL_OR_KEYWORD for parameter in parameters)
            or tuple(parameter.default for parameter in parameters[2:]) != (None, None)
        ):
            raise RuntimeError("NN export requires the official v0.33 sharded saver")

        @wraps(original)
        def save_model(model, path, pattern=None, max_size=None):
            check_health()
            if not callable(getattr(model, "named_parameters", None)):
                return original(model, path, pattern, max_size)
            names = [name for name, parameter in model.named_parameters(remove_duplicate=False)
                     if getattr(parameter, "_hcu_qwen2_nn_layout", False)]
            exported = _ExportState(model, names) if names else model
            return original(exported, path, pattern, max_size)

        ShardedStateLoader.save_model = staticmethod(save_model)
        _publication = ShardedStateLoader, save_model

    _lifecycle.run_once("qwen2-nn-export", publish)
    check_health()
