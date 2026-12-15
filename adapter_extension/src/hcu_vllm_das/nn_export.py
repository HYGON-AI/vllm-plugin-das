"""Preserve NN logical views at the official sharded checkpoint boundaries."""

from functools import wraps
from inspect import signature

from hcu_adapter.extensions import ExtensionCommitError

from .adapter_api import adapter_module


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="qwen2-nn-export", error_type=ExtensionCommitError,
)
_publication = None


def _nn_names(model):
    if not callable(getattr(model, "named_parameters", None)):
        return []
    return [name for name, parameter in model.named_parameters(remove_duplicate=False)
            if (getattr(parameter, "_hcu_qwen2_nn_layout", False)
                or getattr(parameter, "_hcu_glm4_nn_layout", False))]


def _logical_state(tensors, names, loader):
    storages = {}
    for name, tensor in tensors.items():
        if tensor.numel():
            key = tensor.device, tensor.untyped_storage().data_ptr()
            storages.setdefault(key, {})[name] = tensor
    marked = set(names)
    normalized = set()
    state = {}
    for group in storages.values():
        selected = marked.intersection(group)
        if not selected:
            state.update(loader._filter_subtensors(group))
            continue
        tensor = group[min(selected)]
        for other in group.values():
            if (other.dtype, other.storage_offset(), other.shape, other.stride()) != (
                tensor.dtype, tensor.storage_offset(), tensor.shape, tensor.stride(),
            ):
                raise RuntimeError("NN checkpoint requires identical aliases or disjoint storages")
        name = min(group)
        state[name] = tensor
        normalized.add(name)
    return state, normalized


class _NNLoadView:
    def __init__(self, loader, names):
        self._loader = loader
        self._names = names

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def _filter_subtensors(self, tensors):
        return _logical_state(tensors, self._names, self._loader)[0]


def _save_nn_model(model, names, loader, path, pattern, max_size):
    import os

    import torch
    from safetensors.torch import save_file

    state, normalized = _logical_state(model.state_dict(), names, loader)
    part = {}
    part_index = 0
    total_size = 0
    for name, tensor in state.items():
        size = tensor.nelement() * tensor.element_size()
        if max_size is not None and total_size + size > max_size:
            filename = loader._render_default_pattern(pattern, part=part_index)
            save_file(part, os.path.join(path, filename))
            part = {}
            part_index += 1
            total_size = 0
        part[name] = (
            tensor.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
            if name in normalized else tensor.to(device="cpu", copy=True)
        )
        total_size += size
    if part:
        filename = loader._render_default_pattern(pattern, part=part_index)
        save_file(part, os.path.join(path, filename))


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is not None:
        from vllm.model_executor.model_loader.sharded_state_loader import ShardedStateLoader

        loader, save_wrapper, load_wrapper = _publication
        if (loader is not ShardedStateLoader
                or loader.save_model is not save_wrapper
                or loader.load_weights is not load_wrapper):
            raise ExtensionCommitError("NN sharded checkpoint changed owner; restart")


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

        original_load = ShardedStateLoader.load_weights
        load_parameters = tuple(signature(original_load).parameters.values())
        if (
            original_load.__module__ != ShardedStateLoader.__module__
            or hasattr(original_load, "__wrapped__")
            or original_load.__qualname__ != "ShardedStateLoader.load_weights"
            or tuple(parameter.name for parameter in load_parameters) != ("self", "model", "model_config")
            or any(parameter.kind != parameter.POSITIONAL_OR_KEYWORD
                   or parameter.default is not parameter.empty for parameter in load_parameters)
        ):
            raise RuntimeError("NN checkpoint requires the official v0.33 sharded loader")

        @wraps(original)
        def save_model(model, path, pattern=None, max_size=None):
            check_health()
            names = _nn_names(model)
            if names:
                return _save_nn_model(model, names, ShardedStateLoader, path, pattern, max_size)
            return original(model, path, pattern, max_size)

        @wraps(original_load)
        def load_weights(self, model, model_config):
            check_health()
            names = _nn_names(model)
            context = _NNLoadView(self, names) if names else self
            return original_load(context, model, model_config)

        ShardedStateLoader.save_model = staticmethod(save_model)
        ShardedStateLoader.load_weights = load_weights
        _publication = ShardedStateLoader, save_model, load_weights

    _lifecycle.run_once("qwen2-nn-export", publish)
    check_health()
