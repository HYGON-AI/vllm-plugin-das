# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Process-local, serialized admission of the optional native RMS provider."""
from __future__ import annotations

from .adapter_api import adapter_module as _adapter_module

ProcessLocalLifecycle = _adapter_module('runtime_lifecycle').ProcessLocalLifecycle

from .extension import DasExtensionError

_ACTION = "das-lightop-rms-provider"
_lifecycle = ProcessLocalLifecycle(runtime_action=_ACTION, error_type=DasExtensionError)
_providers = {}
_GEMMA_ACTION = "das-lightop-gemma-provider"
_gemma_lifecycle = ProcessLocalLifecycle(
    runtime_action=_GEMMA_ACTION, error_type=DasExtensionError)
_GATED_ACTION = "das-lightop-gated-rms-provider"
_gated_lifecycle = ProcessLocalLifecycle(
    runtime_action=_GATED_ACTION, error_type=DasExtensionError)


def get_provider(importer, validate, *, capability="rms"):
    """Admit each API set independently; an earlier API cannot validate another."""
    action, lifecycle = {
        "rms": (_ACTION, _lifecycle),
        "gemma": (_GEMMA_ACTION, _gemma_lifecycle),
        "gated": (_GATED_ACTION, _gated_lifecycle),
    }[capability]

    def resolve():
        try:
            candidate = importer("lightop.norm")
        except Exception as error:
            raise DasExtensionError(
                f"cannot import required LightOp norm module: {error}"
            ) from error
        validate(candidate)
        _providers[capability] = candidate

    check_provider_health()
    lifecycle.run_once(action, resolve)
    return _providers[capability]


def check_provider_health() -> None:
    """Report prior resolution failures without loading or repairing a provider."""
    _lifecycle.require_runtime_healthy()
    _gemma_lifecycle.require_runtime_healthy()
    _gated_lifecycle.require_runtime_healthy()
