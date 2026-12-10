"""Normalize opted-in NN tensors only at the official sharded export boundary."""

from functools import wraps
from inspect import signature

from hcu_adapter.extensions import ExtensionCommitError

from .adapter_api import adapter_module


_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(
    runtime_action="qwen2-nn-export", error_type=ExtensionCommitError,
)
_publication = None


def _logical_state(model, names, loader):
    storages = {}
    for name, tensor in model.state_dict().items():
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
                raise RuntimeError("NN export requires identical aliases or disjoint storages")
        name = min(group)
        state[name] = tensor
        normalized.add(name)
    return state, normalized


def _save_nn_model(model, names, loader, path, pattern, max_size):
    import os

    import torch
    from safetensors.torch import save_file

    state, normalized = _logical_state(model, names, loader)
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
            if name in normalized else tensor
        )
        total_size += size
    if part:
        filename = loader._render_default_pattern(pattern, part=part_index)
        save_file(part, os.path.join(path, filename))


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
            if names:
                return _save_nn_model(model, names, ShardedStateLoader, path, pattern, max_size)
            return original(model, path, pattern, max_size)

        ShardedStateLoader.save_model = staticmethod(save_model)
        _publication = ShardedStateLoader, save_model

    _lifecycle.run_once("qwen2-nn-export", publish)
    check_health()
