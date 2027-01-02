# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Guard Qwen3-VL constructors and preserve explicit tie settings.

Core 0.33's VllmConfig.with_hf_config already forwards a multimodal
container's tie_word_embeddings into its text config, including when
Transformers materializes a True default for an omitted nested key.
The flat guard only supplies False for objects with no such attribute;
it must not reinterpret a materialized or explicit True.

The MoE container forwards a present top-level setting before construction,
consistent with Core. A nested setting can therefore be superseded by the
top-level setting. Model modules are guarded lazily after import, and
publication requires every expected constructor to be present and wrapped.

Ported from v0.28.1-dev patch_qwen3_vl.py and patch_qwen3_vl_moe.py.
"""

from __future__ import annotations

import functools
import sys
from importlib.abc import MetaPathFinder
from threading import RLock
from types import ModuleType

from .environment import optional_custom_ops_allowed, vision_pos_embed_reuse_enabled

DENSE_MODULE = "vllm.model_executor.models.qwen3_vl"
MOE_MODULE = "vllm.model_executor.models.qwen3_vl_moe"

# The text backbone of the dense model reads the flat config attribute.
_DENSE_TARGETS = {"Qwen3LLMForCausalLM": False}
# The MoE container also forwards its own attribute into ``text_config``.
_MOE_TARGETS = {
    "Qwen3MoeLLMForCausalLM": False,
    "Qwen3VLMoeForConditionalGeneration": True,
}
_TARGET_MODULES = frozenset({DENSE_MODULE, MOE_MODULE})
_WRAPPER_MARKER = "_hcu_qwen3_vl_tie_embeddings_wrapper"

_lock = RLock()
_finder = None
_publication: dict[str, tuple[tuple[type, object], ...]] = {}


class Qwen3VLTieEmbeddingsError(RuntimeError):
    """A Qwen3-VL constructor no longer matches the guarded contract."""


def hf_config_of(vllm_config):
    """Resolve the config Core hands to a model constructor."""
    model_config = getattr(vllm_config, "model_config", None)
    config = getattr(model_config, "hf_config", None)
    if config is None:
        raise Qwen3VLTieEmbeddingsError("vllm_config has no model_config.hf_config")
    return config


def _default_flat(config) -> None:
    if not hasattr(config, "tie_word_embeddings"):
        config.tie_word_embeddings = False


def _forward_to_text_config(config) -> None:
    text_config = getattr(config, "text_config", None)
    if text_config is None:
        raise Qwen3VLTieEmbeddingsError(
            "Qwen3-VL-MoE container config has no text_config"
        )
    tie_word_embeddings = getattr(config, "tie_word_embeddings", None)
    if tie_word_embeddings is not None:
        text_config.tie_word_embeddings = tie_word_embeddings


def _wrap(model_class: type, *, forwards_to_text_config: bool) -> bool:
    current = model_class.__dict__.get("__init__")
    if current is None or getattr(current, _WRAPPER_MARKER, False):
        return False

    if forwards_to_text_config:

        @functools.wraps(current)
        def hcu_init(self, *, vllm_config, prefix=""):
            _forward_to_text_config(hf_config_of(vllm_config))
            return current(self, vllm_config=vllm_config, prefix=prefix)

    else:

        @functools.wraps(current)
        def hcu_init(self, *, vllm_config, prefix=""):
            _default_flat(hf_config_of(vllm_config))
            return current(self, vllm_config=vllm_config, prefix=prefix)

    setattr(hcu_init, _WRAPPER_MARKER, True)
    model_class.__init__ = hcu_init
    return True


def _target_classes(module: ModuleType):
    if module.__name__ == DENSE_MODULE:
        targets = _DENSE_TARGETS
    elif module.__name__ == MOE_MODULE:
        targets = _MOE_TARGETS
    else:
        return []

    classes = []
    for class_name, forwards in targets.items():
        model_class = getattr(module, class_name, None)
        if not isinstance(model_class, type) or not callable(
            model_class.__dict__.get("__init__")
        ):
            raise Qwen3VLTieEmbeddingsError(
                f"Qwen3-VL guard requires {module.__name__}.{class_name} "
                "with its own callable constructor"
            )
        classes.append((model_class, forwards))
    return classes


def apply_to_module(module: ModuleType) -> bool:
    """Validate all targets before wrapping any constructor."""
    classes = _target_classes(module)
    applied = False
    for model_class, forwards in classes:
        applied |= _wrap(model_class, forwards_to_text_config=forwards)
    return applied


def _publish(module: ModuleType) -> None:
    apply_to_module(module)
    constructors = tuple(
        (model_class, model_class.__init__)
        for model_class, _ in _target_classes(module)
    )
    if not constructors or not all(
        getattr(constructor, _WRAPPER_MARKER, False) for _, constructor in constructors
    ):
        raise Qwen3VLTieEmbeddingsError(
            f"Qwen3-VL guard could not wrap all constructors in {module.__name__!r}"
        )
    # Share the existing post-import hook for qwen3_vl.
    if module.__name__ == DENSE_MODULE and vision_pos_embed_reuse_enabled():
        from .qwen3_vl_pos_embed import install

        install(module)
    if module.__name__ == DENSE_MODULE and optional_custom_ops_allowed():
        from .qwen_vision_rotary import install as install_vision_rotary

        install_vision_rotary(module)
    _publication[module.__name__] = constructors


class _PostImportLoader:
    """Delegate loading, then guard the finished module."""

    def __init__(self, loader, fullname: str) -> None:
        self._loader = loader
        self._fullname = fullname

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return None if create is None else create(spec)

    def exec_module(self, module) -> None:
        self._loader.exec_module(module)
        with _lock:
            _publish(module)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class PostImportFinder(MetaPathFinder):
    """Wrap the Qwen3-VL loaders without importing the modules eagerly."""

    def __init__(self, targets) -> None:
        self._targets = frozenset(targets)

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self._targets:
            return None
        # Delegate to the remaining finders so an editable, zip or custom
        # install keeps its own loader; only the terminal hook is added.
        for finder in list(sys.meta_path):
            if finder is self:
                continue
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader, fullname)
                return spec
        return None


def install() -> bool:
    """Idempotently guard already-imported modules and hook future imports."""
    global _finder
    with _lock:
        for name in _TARGET_MODULES:
            module = sys.modules.get(name)
            if module is not None:
                _publish(module)
        if _finder is not None:
            return False
        finder = PostImportFinder(_TARGET_MODULES)
        sys.meta_path.insert(0, finder)
        _finder = finder
        return True


def check_health() -> None:
    """Confirm the hook is still the one this module published."""
    with _lock:
        if _finder is None:
            raise Qwen3VLTieEmbeddingsError(
                "Qwen3-VL tie_word_embeddings guard is not installed"
            )
        if not any(finder is _finder for finder in sys.meta_path):
            raise Qwen3VLTieEmbeddingsError(
                "Qwen3-VL tie_word_embeddings guard was removed from sys.meta_path"
            )
        for name in _TARGET_MODULES:
            module = sys.modules.get(name)
            if module is None:
                continue
            constructors = tuple(
                (model_class, model_class.__init__)
                for model_class, _ in _target_classes(module)
            )
            published = _publication.get(name)
            if (
                published is None
                or len(constructors) != len(published)
                or any(
                    model_class is not owner
                    or constructor is not wrapped
                    or not getattr(constructor, _WRAPPER_MARKER, False)
                    for (model_class, constructor), (owner, wrapped) in zip(
                        constructors, published
                    )
                )
            ):
                raise Qwen3VLTieEmbeddingsError(
                    f"Qwen3-VL guard constructors changed or were not published "
                    f"in {name!r}"
                )


__all__ = [
    "DENSE_MODULE",
    "MOE_MODULE",
    "PostImportFinder",
    "Qwen3VLTieEmbeddingsError",
    "apply_to_module",
    "check_health",
    "hf_config_of",
    "install",
]
