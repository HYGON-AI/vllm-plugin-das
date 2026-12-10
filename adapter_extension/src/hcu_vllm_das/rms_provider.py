# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Process-local, serialized admission of the optional native RMS provider."""
from __future__ import annotations

from .adapter_api import adapter_module as _adapter_module

ProcessLocalLifecycle = _adapter_module('runtime_lifecycle').ProcessLocalLifecycle

from .extension import DasExtensionError

_ACTION = "das-lightop-rms-provider"
_lifecycle = ProcessLocalLifecycle(runtime_action=_ACTION, error_type=DasExtensionError)
_GATED_ACTION = "das-lightop-gated-rms-provider"
_gated_lifecycle = ProcessLocalLifecycle(
    runtime_action=_GATED_ACTION, error_type=DasExtensionError,
)
_provider = None
_gated_provider = None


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

    _lifecycle.run_once(_ACTION, resolve)
    return _provider


def get_gated_provider(importer, validate):
    def resolve():
        global _gated_provider
        try:
            candidate = importer("lightop.norm")
        except Exception as error:
            raise DasExtensionError(
                f"cannot import required LightOp gated norm module: {error}"
            ) from error
        validate(candidate)
        _gated_provider = candidate

    _gated_lifecycle.run_once(_GATED_ACTION, resolve)
    return _gated_provider


def check_provider_health() -> None:
    """Report prior resolution failures without loading or repairing a provider."""
    _lifecycle.require_runtime_healthy()
    _gated_lifecycle.require_runtime_healthy()
