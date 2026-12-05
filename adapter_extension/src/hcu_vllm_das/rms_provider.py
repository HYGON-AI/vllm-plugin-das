# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Process-local, serialized admission of the optional native RMS provider."""
from __future__ import annotations

from .adapter_api import adapter_module as _adapter_module

ProcessLocalLifecycle = _adapter_module('runtime_lifecycle').ProcessLocalLifecycle

from .extension import DasExtensionError

_ACTION = "das-lightop-rms-provider"
_lifecycle = ProcessLocalLifecycle(runtime_action=_ACTION, error_type=DasExtensionError)
_provider = None
_GEMMA_ACTION = "das-lightop-gemma-provider"
_gemma_lifecycle = ProcessLocalLifecycle(
    runtime_action=_GEMMA_ACTION, error_type=DasExtensionError)


def get_provider(importer, validate):
    def resolve():
        global _provider
        try:
            candidate = importer("lightop.norm")
        except Exception as error:
            raise DasExtensionError(
                f"cannot import required LightOp norm module: {error}"
            ) from error
        validate(candidate)
        _provider = candidate

    check_provider_health()
    _lifecycle.run_once(_ACTION, resolve)
    return _provider


def validate_gemma_provider(provider, validate):
    """Serialize optional admission and retain late failures for health checks."""
    _gemma_lifecycle.run_once(_GEMMA_ACTION, lambda: validate(provider))


def check_provider_health() -> None:
    """Report prior resolution failures without loading or repairing a provider."""
    _lifecycle.require_runtime_healthy()
    _gemma_lifecycle.require_runtime_healthy()
