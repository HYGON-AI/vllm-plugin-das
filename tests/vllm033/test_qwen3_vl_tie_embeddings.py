# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Contract tests for the Qwen3-VL ``tie_word_embeddings`` guard.

Runs without a GPU and without importing vLLM: synthetic modules carry the
same attribute graph Core 0.33 exposes, so the guard logic is checked against
missing, present, and contradictory configs.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from hcu_vllm_das import qwen3_vl_tie_embeddings as guard


@pytest.fixture(autouse=True)
def isolated_guard_state(monkeypatch):
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.setattr(guard, "_finder", None)
    monkeypatch.setattr(guard, "_publication", {})
    for name in (guard.DENSE_MODULE, guard.MOE_MODULE):
        monkeypatch.delitem(sys.modules, name, raising=False)


def check(name, condition):
    assert condition, name


def raises(name, error, body):
    with pytest.raises(error):
        body()


def make_dense_module():
    """Text backbone reading the flat ``tie_word_embeddings``."""
    module = types.ModuleType(guard.DENSE_MODULE)
    seen = {}

    class Qwen3LLMForCausalLM:
        def __init__(self, *, vllm_config, prefix=""):
            self.config = vllm_config.model_config.hf_config
            seen["tie"] = self.config.tie_word_embeddings

    module.Qwen3LLMForCausalLM = Qwen3LLMForCausalLM
    return module, seen


def make_moe_module():
    """Text backbone plus the container that builds it from ``text_config``."""
    module = types.ModuleType(guard.MOE_MODULE)

    class Qwen3MoeLLMForCausalLM:
        def __init__(self, *, vllm_config, prefix=""):
            self.tie = vllm_config.model_config.hf_config.tie_word_embeddings

    class Qwen3VLMoeForConditionalGeneration:
        def __init__(self, *, vllm_config, prefix=""):
            config = vllm_config.model_config.hf_config
            self.flat = config.tie_word_embeddings

    module.Qwen3MoeLLMForCausalLM = Qwen3MoeLLMForCausalLM
    module.Qwen3VLMoeForConditionalGeneration = Qwen3VLMoeForConditionalGeneration
    return module


def wrap(config):
    return SimpleNamespace(model_config=SimpleNamespace(hf_config=config))


def test_dense_defaults_missing_to_false() -> None:
    module, seen = make_dense_module()
    check("dense: first apply reports a change", guard.apply_to_module(module) is True)
    text_config = SimpleNamespace(vocab_size=152064)
    module.Qwen3LLMForCausalLM(vllm_config=wrap(text_config))
    check(
        "dense: missing attribute becomes False",
        text_config.tie_word_embeddings is False,
    )
    check("dense: constructor saw the default", seen["tie"] is False)


def test_dense_preserves_declared_value() -> None:
    module, _ = make_dense_module()
    guard.apply_to_module(module)
    text_config = SimpleNamespace(tie_word_embeddings=True)
    module.Qwen3LLMForCausalLM(vllm_config=wrap(text_config))
    check("dense: declared True survives", text_config.tie_word_embeddings is True)


def test_dense_is_idempotent() -> None:
    module, _ = make_dense_module()
    guard.apply_to_module(module)
    wrapped = module.Qwen3LLMForCausalLM.__init__
    check(
        "dense: second apply reports no change", guard.apply_to_module(module) is False
    )
    check(
        "dense: init is not wrapped twice",
        module.Qwen3LLMForCausalLM.__init__ is wrapped,
    )


def test_dense_requires_hf_config() -> None:
    module, _ = make_dense_module()
    guard.apply_to_module(module)
    raises(
        "dense: absent hf_config is fatal",
        guard.Qwen3VLTieEmbeddingsError,
        lambda: module.Qwen3LLMForCausalLM(vllm_config=SimpleNamespace()),
    )


def test_moe_forwards_top_level_value() -> None:
    module = make_moe_module()
    guard.apply_to_module(module)
    text_config = SimpleNamespace(tie_word_embeddings=True)
    config = SimpleNamespace(text_config=text_config, tie_word_embeddings=False)
    module.Qwen3VLMoeForConditionalGeneration(vllm_config=wrap(config))
    check(
        "moe: top-level False reaches text_config",
        text_config.tie_word_embeddings is False,
    )


def test_moe_text_backbone_defaults_missing() -> None:
    module = make_moe_module()
    guard.apply_to_module(module)
    text_config = SimpleNamespace()
    module.Qwen3MoeLLMForCausalLM(vllm_config=wrap(text_config))
    check(
        "moe: text backbone missing attribute becomes False",
        text_config.tie_word_embeddings is False,
    )


def test_moe_without_text_config_is_fatal() -> None:
    module = make_moe_module()
    guard.apply_to_module(module)
    raises(
        "moe: container without text_config is fatal",
        guard.Qwen3VLTieEmbeddingsError,
        lambda: module.Qwen3VLMoeForConditionalGeneration(
            vllm_config=wrap(SimpleNamespace(tie_word_embeddings=False))
        ),
    )


def test_foreign_module_is_ignored() -> None:
    check(
        "guard ignores unrelated modules",
        guard.apply_to_module(types.ModuleType("vllm.model_executor.models.llama"))
        is False,
    )


def test_install_and_health() -> None:
    before = list(sys.meta_path)
    check("install: first call installs", guard.install() is True)
    check(
        "install: finder is first in meta_path",
        isinstance(sys.meta_path[0], guard.PostImportFinder),
    )
    guard.check_health()
    check("install: health passes after install", True)
    check("install: second call is a no-op", guard.install() is False)

    saved = sys.meta_path[:]
    sys.meta_path[:] = [
        f for f in sys.meta_path if not isinstance(f, guard.PostImportFinder)
    ]
    raises(
        "install: health fails after removal",
        guard.Qwen3VLTieEmbeddingsError,
        guard.check_health,
    )
    sys.meta_path[:] = saved
    guard.check_health()
    check("install: health recovers once restored", True)
    check(
        "install: meta_path restored to original length",
        len(sys.meta_path) == len(before) + 1,
    )


@pytest.mark.parametrize(
    "module_name,missing",
    [
        (guard.DENSE_MODULE, "Qwen3LLMForCausalLM"),
        (guard.MOE_MODULE, "Qwen3MoeLLMForCausalLM"),
        (guard.MOE_MODULE, "Qwen3VLMoeForConditionalGeneration"),
    ],
)
def test_missing_target_rejects_before_any_constructor_is_wrapped(module_name, missing):
    module = (
        make_dense_module()[0]
        if module_name == guard.DENSE_MODULE
        else make_moe_module()
    )
    delattr(module, missing)
    remaining = {
        name: cls.__init__
        for name, cls in vars(module).items()
        if isinstance(cls, type)
    }
    with pytest.raises(guard.Qwen3VLTieEmbeddingsError, match=missing):
        guard.apply_to_module(module)
    for name, constructor in remaining.items():
        assert getattr(module, name).__init__ is constructor


@pytest.mark.parametrize("invalid", [None, object(), type("NoInit", (), {})])
def test_incompatible_constructor_fails_closed(invalid):
    module, _ = make_dense_module()
    module.Qwen3LLMForCausalLM = invalid
    with pytest.raises(guard.Qwen3VLTieEmbeddingsError):
        guard.apply_to_module(module)


@pytest.mark.parametrize("change", ["constructor", "class", "missing", "marker"])
def test_health_rejects_replaced_or_missing_constructor(monkeypatch, change):
    module, _ = make_dense_module()
    monkeypatch.setitem(sys.modules, guard.DENSE_MODULE, module)
    guard.install()
    guard.check_health()
    cls = module.Qwen3LLMForCausalLM
    if change == "constructor":
        cls.__init__ = lambda self, **kwargs: None
    elif change == "class":
        module.Qwen3LLMForCausalLM = type("Replacement", (), {"__init__": cls.__init__})
    elif change == "missing":
        del module.Qwen3LLMForCausalLM
    else:
        delattr(cls.__init__, guard._WRAPPER_MARKER)
    with pytest.raises(guard.Qwen3VLTieEmbeddingsError):
        guard.check_health()


def test_repeated_install_retains_valid_publication(monkeypatch):
    module = make_moe_module()
    monkeypatch.setitem(sys.modules, guard.MOE_MODULE, module)
    assert guard.install()
    published = guard._publication[guard.MOE_MODULE]
    assert not guard.install()
    assert guard._publication[guard.MOE_MODULE] == published
    guard.check_health()


def test_post_import_hook_wraps_all_targets_and_rejects_missing(monkeypatch):
    from importlib.machinery import ModuleSpec

    class Loader:
        def __init__(self, valid):
            self.valid = valid

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if self.valid:
                module.Qwen3LLMForCausalLM = make_dense_module()[0].Qwen3LLMForCausalLM

    class Finder:
        valid = True

        def find_spec(self, fullname, path=None, target=None):
            if fullname == guard.DENSE_MODULE:
                return ModuleSpec(fullname, Loader(self.valid))
            return None

    finder = Finder()
    monkeypatch.setattr(sys, "meta_path", [finder])
    guard.install()
    spec = guard._finder.find_spec(guard.DENSE_MODULE)
    module = types.ModuleType(guard.DENSE_MODULE)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, guard.DENSE_MODULE, module)
    guard.check_health()
    monkeypatch.delitem(sys.modules, guard.DENSE_MODULE)
    finder.valid = False
    spec = guard._finder.find_spec(guard.DENSE_MODULE)
    with pytest.raises(guard.Qwen3VLTieEmbeddingsError):
        spec.loader.exec_module(types.ModuleType(guard.DENSE_MODULE))


@pytest.mark.parametrize("top_tie", [False, True])
@pytest.mark.parametrize("text_tie", [None, False, True])
def test_core_config_forwarding_preserves_dense_binding(top_tie, text_tie):
    """Exercise Core's real method with Transformers' materialized defaults."""
    import ast
    import copy
    from dataclasses import dataclass, replace
    from importlib.util import find_spec
    from pathlib import Path

    from transformers import PretrainedConfig

    core_spec = find_spec("vllm")
    assert core_spec is not None and core_spec.origin is not None
    source = Path(core_spec.origin).parent / "config" / "vllm.py"
    tree = ast.parse(source.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VllmConfig"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "with_hf_config"
    )
    # Execute the actual Core method without importing its GPU dependencies.
    scope = {"copy": copy, "replace": replace, "PretrainedConfig": PretrainedConfig}
    code = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(code), str(source), "exec"), scope)  # noqa: S102 - execute the installed Core method in isolation

    @dataclass
    class CoreConfig:
        model_config: object

    class ModelConfig:
        is_multimodal_model = True

        def __init__(self, config):
            self.hf_config = config

        def get_model_arch_config(self):
            return None

    CoreConfig.with_hf_config = scope["with_hf_config"]
    results = []
    for guarded in (False, True):
        text = PretrainedConfig(
            **({} if text_tie is None else {"tie_word_embeddings": text_tie})
        )
        parent = PretrainedConfig(tie_word_embeddings=top_tie)
        parent.text_config = text
        config = CoreConfig(ModelConfig(parent))
        nested = config.with_hf_config(text, architectures=["Qwen3ForCausalLM"])
        module, seen = make_dense_module()
        if guarded:
            guard.apply_to_module(module)
        module.Qwen3LLMForCausalLM(vllm_config=nested)
        results.append(seen["tie"])
    assert results == [top_tie, top_tie]
