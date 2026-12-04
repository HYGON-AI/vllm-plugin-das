# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Normalize Qwen3-VL ``tie_word_embeddings`` before construction.

Core 0.33 reads ``config.tie_word_embeddings`` in three places that can
disagree, and a checkpoint may omit the attribute from either config:

* ``qwen3_vl.Qwen3LLMForCausalLM`` reads the *text* config. A dense
  Qwen3-VL checkpoint that states ``tie_word_embeddings: false`` at the top
  level and omits it from ``text_config`` gets the ``PretrainedConfig``
  default of ``True``, so the head is tied to the embedding although the
  checkpoint ships them untied.
* ``qwen3_vl_moe.Qwen3MoeLLMForCausalLM`` has the same hazard.
* ``qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration`` reads the top-level
  config but constructs the text backbone from the nested one, so an
  omitted attribute aborts construction with ``AttributeError``.

The guard only supplies ``False`` when the attribute is absent and only
forwards a top-level value into ``text_config`` when the top level states
one; a value the checkpoint declares is never overridden.

Importing the model modules costs about twenty seconds, so the guard is
installed by a post-import hook: a process that never loads a Qwen3-VL model
pays one set lookup per import and nothing else.

Ported from v0.28.1-dev ``vllm_hcu/patch/worker/core_fix/patch_qwen3_vl.py``
and ``patch_qwen3_vl_moe.py`` (bfabe03, ccacffa).
"""

from __future__ import annotations

import functools
import sys
from importlib.abc import MetaPathFinder
from threading import RLock
from types import ModuleType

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
_publication: dict[str, bool] = {}


class Qwen3VLTieEmbeddingsError(RuntimeError):
    """A Qwen3-VL constructor no longer matches the guarded contract."""


def hf_config_of(vllm_config):
    """Resolve the config Core hands to a model constructor."""
    model_config = getattr(vllm_config, "model_config", None)
    config = getattr(model_config, "hf_config", None)
    if config is None:
        raise Qwen3VLTieEmbeddingsError(
            "vllm_config has no model_config.hf_config"
        )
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


def apply_to_module(module: ModuleType) -> bool:
    """Guard the constructors owned by one Qwen3-VL model module."""
    if module.__name__ == DENSE_MODULE:
        targets = _DENSE_TARGETS
    elif module.__name__ == MOE_MODULE:
        targets = _MOE_TARGETS
    else:
        return False

    applied = False
    for class_name, forwards in targets.items():
        model_class = getattr(module, class_name, None)
        if isinstance(model_class, type):
            applied |= _wrap(model_class, forwards_to_text_config=forwards)
    return applied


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
            _publication[self._fullname] = apply_to_module(module)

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
                _publication[name] = apply_to_module(module)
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
            if name not in _publication:
                raise Qwen3VLTieEmbeddingsError(
                    f"Qwen3-VL guard annotated no constructors in {name!r}"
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
