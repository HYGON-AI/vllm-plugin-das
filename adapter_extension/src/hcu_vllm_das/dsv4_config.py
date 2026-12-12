"""Publish the plugin backend in v0.33's runtime configuration schema."""

from threading import RLock
from typing import Literal, get_args, get_origin

_lock = RLock()
_annotation = None


def publish_backend_choice():
    global _annotation
    from pydantic.dataclasses import rebuild_dataclass
    from vllm.config import ParallelConfig
    from vllm.engine.arg_utils import _compute_kwargs

    with _lock:
        field = ParallelConfig.__dataclass_fields__["all2all_backend"]
        annotation = field.type
        if _annotation is not None:
            if annotation != _annotation:
                raise RuntimeError("V4 all-to-all config schema ownership changed")
            return
        if get_origin(annotation) is not Literal:
            raise RuntimeError("V4 requires the v0.33 Literal all-to-all schema")
        choices = get_args(annotation)
        if "deepep_auto" in choices:
            raise RuntimeError("Core already owns deepep_auto; re-evaluate plugin dispatch")
        extended = Literal[(*choices, "deepep_auto")]
        field.type = extended
        ParallelConfig.__annotations__["all2all_backend"] = extended
        ParallelConfig.__pydantic_fields__["all2all_backend"].annotation = extended
        rebuild_dataclass(ParallelConfig, force=True)
        _compute_kwargs.cache_clear()
        _annotation = extended


def require_backend_choice():
    from vllm.config import ParallelConfig

    if (_annotation is None
            or ParallelConfig.__dataclass_fields__["all2all_backend"].type != _annotation
            or ParallelConfig.__pydantic_fields__["all2all_backend"].annotation != _annotation):
        raise RuntimeError("V4 all-to-all config schema is absent or changed")
