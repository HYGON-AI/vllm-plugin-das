# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Strict post-import tokenizer compatibility callbacks."""

from __future__ import annotations

import functools
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any

from ._stage3_common import (
    Stage3CompatibilityError,
    require_callable,
    require_exact_module,
    require_type,
)
from .import_coordinator import (
    IMPORT_COORDINATOR,
    ExactImportCoordinator,
    ImportRegistration,
)

TARGET_MODULE = "vllm.tokenizers.hf"
MAX_TOKEN_ID_PATCH_ID = "post_import.tokenizer.max_token_id"
KIMI_PATCH_ID = "post_import.tokenizer.kimi_k25_regex"
DEEPSEEK_PATCH_ID = "post_import.tokenizer.deepseek_r1_distill_llama_70b"
_MAX_TOKEN_ID_MARKER = "_hcu_max_token_id_patch_applied"
_KIMI_MARKER = "_hcu_kimi_k25_regex_patch_applied"
_DEEPSEEK_MARKER = "_hcu_deepseek_r1_distill_llama_70b_patch_applied"


def apply_cached_tokenizer_max_token_id(module: ModuleType) -> bool:
    """Backport vllm-project/vllm#59491 (GHSA-q97c-p368-75c4)."""

    tokenizer_module = require_exact_module(module, TARGET_MODULE)
    original = require_callable(
        tokenizer_module,
        "get_cached_tokenizer",
        "vllm.tokenizers.hf.get_cached_tokenizer",
    )
    if getattr(original, _MAX_TOKEN_ID_MARKER, False):
        return False

    @functools.wraps(original)
    def get_cached_tokenizer(tokenizer):
        cached = original(tokenizer)
        try:
            vocab_size = tokenizer.vocab_size
        except (AttributeError, NotImplementedError):
            return cached

        # Only the old count-as-ID bound can be wrong. An added token may
        # legitimately have that exact ID, so consult the cached vocabulary.
        if cached.max_token_id == vocab_size:
            max_id = max(max(cached.get_vocab().values()), vocab_size - 1)
            if max_id != cached.max_token_id:
                # vLLM creates a fresh CachedTokenizer subclass per call.
                # Keep its other cached properties and __reduce__ intact.
                type(cached).max_token_id = property(lambda self: max_id)
        return cached

    setattr(get_cached_tokenizer, _MAX_TOKEN_ID_MARKER, True)
    tokenizer_module.get_cached_tokenizer = get_cached_tokenizer
    return True


def _require_from_pretrained(tokenizer_class: type) -> tuple[classmethod, Any]:
    descriptor = inspect.getattr_static(tokenizer_class, "from_pretrained", None)
    if not isinstance(descriptor, classmethod):
        raise Stage3CompatibilityError(
            "required runtime target "
            "vllm.tokenizers.hf.CachedHfTokenizer.from_pretrained "
            "is not a classmethod"
        )
    function = descriptor.__func__
    try:
        parameters = tuple(inspect.signature(function).parameters.values())
    except (TypeError, ValueError) as exc:
        raise Stage3CompatibilityError(
            "cannot inspect CachedHfTokenizer.from_pretrained"
        ) from exc

    expected = (
        ("cls", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("path_or_repo_id", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        ("args", inspect.Parameter.VAR_POSITIONAL),
        ("trust_remote_code", inspect.Parameter.KEYWORD_ONLY),
        ("revision", inspect.Parameter.KEYWORD_ONLY),
        ("download_dir", inspect.Parameter.KEYWORD_ONLY),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    )
    actual = tuple((parameter.name, parameter.kind) for parameter in parameters)
    if actual != expected:
        raise Stage3CompatibilityError(
            "required runtime target CachedHfTokenizer.from_pretrained has "
            f"incompatible signature {inspect.signature(function)}"
        )
    # Keep the unbound function.  Capturing ``tokenizer_class.from_pretrained``
    # would bind the base class permanently and break subclass dispatch when
    # two wrappers are composed.
    return descriptor, function


def _is_kimi_k25(path_or_repo_id: object) -> bool:
    model_id = str(path_or_repo_id).lower()
    return any(
        marker in model_id
        for marker in ("kimi-k2.5", "kimi-k2.6", "kimi_k25")
    )


def _is_backend_tokenizer_attr_error(error: BaseException) -> bool:
    return (
        isinstance(error, AttributeError)
        and "'tokenizers.Tokenizer' object has no attribute 'backend_tokenizer'"
        in str(error)
    )


def apply_kimi_k25_tokenizer(module: ModuleType) -> bool:
    """Install the Kimi K2.5/K2.6 Mistral-regex compatibility wrapper."""

    tokenizer_module = require_exact_module(module, TARGET_MODULE)
    tokenizer_class = require_type(
        tokenizer_module,
        "CachedHfTokenizer",
        "vllm.tokenizers.hf.CachedHfTokenizer",
    )
    if getattr(tokenizer_class, _KIMI_MARKER, False):
        return False
    descriptor, original = _require_from_pretrained(tokenizer_class)

    @classmethod
    @functools.wraps(descriptor.__func__)
    def from_pretrained(cls, path_or_repo_id, *args, **kwargs):
        if not _is_kimi_k25(path_or_repo_id):
            return original(cls, path_or_repo_id, *args, **kwargs)

        patched_kwargs = dict(kwargs)
        patched_kwargs.setdefault("fix_mistral_regex", True)
        try:
            return original(cls, path_or_repo_id, *args, **patched_kwargs)
        except Exception as exc:
            if (
                patched_kwargs.get("fix_mistral_regex") is True
                and _is_backend_tokenizer_attr_error(exc)
            ):
                patched_kwargs.pop("fix_mistral_regex", None)
                return original(cls, path_or_repo_id, *args, **patched_kwargs)
            raise

    setattr(tokenizer_class, "_hcu_kimi_k25_original_from_pretrained", original)
    setattr(tokenizer_class, "from_pretrained", from_pretrained)
    setattr(tokenizer_class, _KIMI_MARKER, True)
    return True


def _is_step_bytelevel(
    path_or_repo_id: object,
    *,
    revision: str | None = None,
    download_dir: str | None = None,
    **kwargs,
) -> bool:
    """Identify Step4/Step5 from local or Hub checkpoint metadata.

    These checkpoints declare LlamaTokenizerFast but ship a ByteLevel
    tokenizer.json whose pre-tokenizer and decoder must be loaded as-is.
    """
    model_path = Path(str(path_or_repo_id))
    subfolder = kwargs.get("subfolder") or ""
    if model_path.is_dir():
        config_file = model_path / subfolder / "config.json"
        tokenizer_file = model_path / subfolder / "tokenizer.json"
        if not tokenizer_file.is_file():
            return False
    else:
        from transformers.utils.hub import cached_file

        # Resolve only the metadata and tokenizer, never model weight shards.
        # Preserve the caller's revision, auth, cache and offline semantics.
        hub_kwargs = {
            key: kwargs[key]
            for key in (
                "token",
                "local_files_only",
                "force_download",
                "proxies",
                "subfolder",
                "repo_type",
            )
            if key in kwargs
        }
        hub_kwargs.update(
            revision=revision,
            cache_dir=kwargs.get("cache_dir", download_dir),
            _raise_exceptions_for_gated_repo=False,
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
        )
        try:
            resolved_config = cached_file(
                str(path_or_repo_id), "config.json", **hub_kwargs
            )
        except (OSError, ValueError):
            return False
        if resolved_config is None:
            return False
        config_file = Path(resolved_config)

    try:
        with config_file.open("r", encoding="utf-8") as file:
            model_type = json.load(file).get("model_type", "")
    except (OSError, ValueError, AttributeError):
        return False
    if not isinstance(model_type, str) or not model_type.startswith(("step4", "step5")):
        return False
    if model_path.is_dir():
        return True
    try:
        resolved_tokenizer = cached_file(
            str(path_or_repo_id), "tokenizer.json", **hub_kwargs
        )
    except (OSError, ValueError):
        return False
    return resolved_tokenizer is not None and Path(resolved_tokenizer).is_file()


def _is_deepseek_distill_llama_70b(path_or_repo_id: object) -> bool:
    return "deepseek-r1-distill-llama-70b" in str(path_or_repo_id).lower()


def _unwrap_added_token(token: object) -> object:
    if isinstance(token, dict):
        return token.get("content")
    return token


def _build_deepseek_tokenizer_kwargs(
    config: dict[str, object], tokenizer_file: Path
) -> dict[str, object]:
    kwargs: dict[str, object] = {"tokenizer_file": str(tokenizer_file)}
    for key in (
        "legacy",
        "model_max_length",
        "clean_up_tokenization_spaces",
        "add_bos_token",
        "add_eos_token",
        "use_default_system_prompt",
    ):
        value = config.get(key)
        if value is not None:
            kwargs[key] = value
    for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
        value = _unwrap_added_token(config.get(key))
        if value is not None:
            kwargs[key] = value
    return kwargs


def _load_llama_tokenizer_fast():
    from transformers.models.llama.tokenization_llama import LlamaTokenizerFast

    return LlamaTokenizerFast


def apply_deepseek_distill_tokenizer(module: ModuleType) -> bool:
    """Install the local tokenizer.json path for DeepSeek R1 Llama 70B."""

    tokenizer_module = require_exact_module(module, TARGET_MODULE)
    tokenizer_class = require_type(
        tokenizer_module,
        "CachedHfTokenizer",
        "vllm.tokenizers.hf.CachedHfTokenizer",
    )
    get_cached_tokenizer = require_callable(
        tokenizer_module,
        "get_cached_tokenizer",
        "vllm.tokenizers.hf.get_cached_tokenizer",
    )
    if getattr(tokenizer_class, _DEEPSEEK_MARKER, False):
        return False
    descriptor, original = _require_from_pretrained(tokenizer_class)

    @classmethod
    @functools.wraps(descriptor.__func__)
    def from_pretrained(
        cls,
        path_or_repo_id,
        *args,
        trust_remote_code: bool = False,
        revision: str | None = None,
        download_dir: str | None = None,
        **kwargs,
    ):
        if _is_step_bytelevel(
            path_or_repo_id, revision=revision, download_dir=download_dir, **kwargs
        ):
            from transformers import TokenizersBackend

            backend_kwargs = dict(kwargs)
            backend_kwargs.setdefault("cache_dir", download_dir)
            tokenizer = TokenizersBackend.from_pretrained(
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                **backend_kwargs,
            )
            return get_cached_tokenizer(tokenizer)

        if not _is_deepseek_distill_llama_70b(path_or_repo_id):
            return original(
                cls,
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                download_dir=download_dir,
                **kwargs,
            )

        model_path = Path(path_or_repo_id)
        tokenizer_file = model_path / "tokenizer.json"
        tokenizer_config_file = model_path / "tokenizer_config.json"
        if not tokenizer_file.is_file() or not tokenizer_config_file.is_file():
            return original(
                cls,
                path_or_repo_id,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                download_dir=download_dir,
                **kwargs,
            )

        with tokenizer_config_file.open("r", encoding="utf-8") as file:
            tokenizer_config = json.load(file)
        if not isinstance(tokenizer_config, dict):
            raise Stage3CompatibilityError(
                f"{tokenizer_config_file} must contain a JSON object"
            )

        tokenizer_factory = _load_llama_tokenizer_fast()
        tokenizer = tokenizer_factory(
            **_build_deepseek_tokenizer_kwargs(tokenizer_config, tokenizer_file)
        )
        if "chat_template" in tokenizer_config:
            tokenizer.chat_template = tokenizer_config["chat_template"]
        tokenizer.name_or_path = str(model_path)
        return get_cached_tokenizer(tokenizer)

    setattr(
        tokenizer_class,
        "_hcu_deepseek_r1_distill_llama_70b_original_from_pretrained",
        original,
    )
    setattr(tokenizer_class, "from_pretrained", from_pretrained)
    setattr(tokenizer_class, _DEEPSEEK_MARKER, True)
    return True


def register_tokenizer_callbacks(
    coordinator: ExactImportCoordinator = IMPORT_COORDINATOR,
) -> tuple[ImportRegistration, ...]:
    """Patch the cache factory before the DeepSeek/Step wrapper captures it."""

    max_token_id = coordinator.register_callback(
        MAX_TOKEN_ID_PATCH_ID,
        TARGET_MODULE,
        apply_cached_tokenizer_max_token_id,
        targets="vllm.tokenizers.hf.get_cached_tokenizer",
    )
    kimi = coordinator.register_callback(
        KIMI_PATCH_ID,
        TARGET_MODULE,
        apply_kimi_k25_tokenizer,
        targets="vllm.tokenizers.hf.CachedHfTokenizer.from_pretrained",
    )
    deepseek = coordinator.register_callback(
        DEEPSEEK_PATCH_ID,
        TARGET_MODULE,
        apply_deepseek_distill_tokenizer,
        targets=(
            "vllm.tokenizers.hf.CachedHfTokenizer.from_pretrained",
            "vllm.tokenizers.hf.get_cached_tokenizer",
        ),
    )
    return max_token_id, kimi, deepseek


__all__ = [
    "apply_cached_tokenizer_max_token_id",
    "apply_deepseek_distill_tokenizer",
    "apply_kimi_k25_tokenizer",
    "register_tokenizer_callbacks",
]
