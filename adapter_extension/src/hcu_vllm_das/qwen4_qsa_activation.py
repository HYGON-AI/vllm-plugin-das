# SPDX-License-Identifier: Apache-2.0
"""Discover the Qwen4Exp QSA providers without importing Core models."""

import os
from threading import RLock

from hcu_adapter.extensions import (
    ExtensionCommitError, ExtensionSpec, is_fatal_extension_error,
)
from .environment import (
    owns_qsa_compile_factor, register_qsa_compile_factor, validate_qsa_compile_factor,
)

_lock = RLock()
_provider_health = None
_active_pid = None
_failure = None
_publishing = False


def _after_fork():
    global _lock, _failure
    _lock = RLock()
    if _publishing:
        _failure = "fork inherited incomplete QSA publication"


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _check_bindings():
    from vllm import envs

    _provider_health()
    if not owns_qsa_compile_factor(envs):
        raise RuntimeError("QSA selector compile factor changed")


def check_health():
    global _failure
    with _lock:
        if _failure:
            raise ExtensionCommitError(_failure)
        if _provider_health is None:
            raise RuntimeError("QSA provider has not activated")
        if _active_pid != os.getpid():
            raise RuntimeError("activate QSA in this process after fork")
        try:
            _check_bindings()
        except BaseException as error:
            _failure = "QSA selector policy or binding changed; restart the process"
            raise ExtensionCommitError(_failure) from error


def activate(context):
    global _provider_health, _active_pid, _failure, _publishing
    with _lock:
        if _failure:
            raise ExtensionCommitError(_failure)
        if _publishing:
            _failure = "recursive QSA publication; restart the process"
            raise ExtensionCommitError(_failure)
        try:
            _activate(context)
        except BaseException as error:
            if _provider_health is not None or is_fatal_extension_error(error):
                _failure = "QSA activation failed after publication; restart the process"
                raise ExtensionCommitError(_failure) from error
            raise
        finally:
            _publishing = False


def _activate(context):
    global _provider_health, _active_pid, _publishing
    from packaging.version import Version
    from vllm.platforms import current_platform
    from vllm import envs

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU QSA requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU QSA requires the HCU platform")
    if _provider_health is not None:
        _check_bindings()
        _active_pid = os.getpid()
        return
    validate_qsa_compile_factor(envs)

    from .attention.qwen4_qsa import install
    from .attention.qwen4_qsa_bf16 import install as install_bf16_reader
    from .moe.qwen4_softmax import install_qwen4_packed_dp_router

    _publishing = True
    _provider_health = install()
    register_qsa_compile_factor(envs)
    install_bf16_reader()
    install_qwen4_packed_dp_router()
    _active_pid = os.getpid()
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-qwen4-qsa",
        api_version=1,
        priority=54,
        # Preserve the deployment assertion used by the earlier Qwen3.8
        # candidate without registering a second QSA execution owner.
        capabilities=frozenset({"qwen4-qsa-e5m2", "qwen38-qsa-fp8"}),
        activate=activate,
        check_health=check_health,
    )
