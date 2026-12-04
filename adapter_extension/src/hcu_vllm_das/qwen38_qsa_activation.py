# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Publish an HCU QSA layer at the audited Core model construction call site."""

from __future__ import annotations

import hashlib
from importlib import import_module
import inspect
import os
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .extension import _require_vllm_033_release_line
from .environment import qwen38_qsa_enabled

CAPABILITY = "qwen38-qsa-fp8"
FACTOR = "VLLM_HCU_DAS_QWEN38_QSA_IDENTITY"
CORE = "vllm.models.qwen4_exp.amd.model"
_lock = RLock()
_publication = None
_failure = None
_publishing = False


def _after_fork():
    global _lock, _failure
    _lock = RLock()
    if _publishing:
        _failure = "fork inherited unfinished QSA publication; use spawn"


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _fatal(reason):
    global _failure
    _failure = _failure or reason
    raise ExtensionCommitError(_failure)


def _owned():
    _, core, provider, backend, reader, original, caller, code, bindings, digest = (
        _publication
    )
    return (
        import_module(CORE) is core
        and import_module("hcu_vllm_das.qwen38_qsa") is provider
        and core.Qwen4ExpQSAAttention is provider.Qwen38QSAAttention
        and provider._CORE_ATTENTION is original
        and provider.Qwen38QSABackend is backend
        and backend.get_impl_cls() is provider.Qwen38QSAImpl
        and provider.load_fp8_reader() is reader
        and provider.validate_attention_binding() is None
        and _construction_site(core) is caller
        and caller.__code__ is code
        and all(
            getattr(owner, name) is value and getattr(value, "__code__", None) is code
            for owner, name, value, code in bindings
        )
        and hashlib.sha256(inspect.getsource(provider).encode()).hexdigest() == digest
        and import_module("vllm.envs").environment_variables.get(FACTOR)
        is compile_factor
    )


def _construction_site(core):
    decoder = getattr(core, "Qwen4ExpDecoderLayer", None)
    caller = inspect.unwrap(getattr(decoder, "__init__", None))
    if (
        not inspect.isfunction(caller)
        or caller.__globals__ is not vars(core)
        or "Qwen4ExpQSAAttention" not in caller.__code__.co_names
    ):
        raise RuntimeError("Core QSA model construction call site changed")
    return caller


def _capture_bindings(provider):
    targets = [
        (provider, name)
        for name in (
            "Qwen38QSAAttention",
            "Qwen38QSAImpl",
            "Qwen38QSABackend",
            "load_fp8_reader",
            "validate_attention_binding",
        )
    ]
    targets.extend(
        (provider.Qwen38QSAImpl, name)
        for name in ("__init__", "forward_qsa", "do_kv_cache_update")
    )
    targets.extend(
        [
            (provider.Qwen38QSAAttention, "__init__"),
            (provider.Qwen38QSABackend, "get_impl_cls"),
        ]
    )
    return tuple(
        (
            owner,
            name,
            getattr(owner, name),
            getattr(getattr(owner, name), "__code__", None),
        )
        for owner, name in targets
    )


def check_health():
    with _lock:
        if _failure is not None:
            _fatal(_failure)
        if _publication is None:
            raise RuntimeError("QSA provider has not activated")
        if not qwen38_qsa_enabled():
            _fatal("QSA rollback policy changed after publication; restart the process")
        try:
            owned = _owned()
        except BaseException:
            _fatal("QSA published ownership check failed")
        if not owned:
            _fatal("QSA provider ownership changed; restart the process")
        if _publication[0] != os.getpid():
            raise RuntimeError(
                "QSA provider requires activation in this process after fork"
            )


def compile_factor():
    check_health()
    return "qwen38-qsa-e5m2-v1:" + _publication[-1]


def activate(context):
    global _publication, _publishing
    with _lock:
        if _failure is not None:
            _fatal(_failure)
        if _publishing:
            _fatal("recursive QSA provider publication")
        if _publication is not None:
            if not qwen38_qsa_enabled():
                _fatal("QSA rollback policy changed after publication")
            try:
                _require_vllm_033_release_line(context.vllm_version)
            except BaseException:
                _fatal("QSA release line changed after publication")
            try:
                if not _owned():
                    _fatal("QSA provider drift before activation")
            except BaseException:
                _fatal("QSA provider ownership check failed during activation")
            _publication = (os.getpid(), *_publication[1:])
            return
        if not qwen38_qsa_enabled():
            raise RuntimeError("QSA provider disabled by the master rollback switch")
        _require_vllm_033_release_line(context.vllm_version)
        _publishing = True
        try:
            core = import_module(CORE)
            provider = import_module("hcu_vllm_das.qwen38_qsa")
            backend = provider.Qwen38QSABackend
            original = provider._CORE_ATTENTION
            if getattr(core, "Qwen4ExpQSAAttention", None) is not original:
                raise RuntimeError("Core QSA backend already has another provider")
            provider.validate_attention_binding()
            caller = _construction_site(core)
            reader = provider.load_fp8_reader()
            bindings = _capture_bindings(provider)
            digest = hashlib.sha256(inspect.getsource(provider).encode()).hexdigest()
            envs = import_module("vllm.envs")
            existing = envs.environment_variables.get(FACTOR)
            if existing is not None and existing is not compile_factor:
                raise RuntimeError("QSA compile factor has another owner")
            # All preparation above is read-only. A failed publication below
            # has uncertain shared effects and must remain fatal.
            try:
                core.Qwen4ExpQSAAttention = provider.Qwen38QSAAttention
                envs.environment_variables[FACTOR] = compile_factor
                _publication = (
                    os.getpid(),
                    core,
                    provider,
                    backend,
                    reader,
                    original,
                    caller,
                    caller.__code__,
                    bindings,
                    digest,
                )
                check_health()
            except BaseException:
                _fatal("QSA provider publication failed; restart the process")
        finally:
            _publishing = False


def extension_spec():
    return ExtensionSpec(
        name="das-qwen38-qsa",
        api_version=1,
        priority=75,
        capabilities=frozenset({CAPABILITY}),
        activate=activate,
        check_health=check_health,
    )
