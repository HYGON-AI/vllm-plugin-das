# SPDX-License-Identifier: Apache-2.0
"""Publish the SlimQuant checkpoint format through the public registry."""

from __future__ import annotations

import os
from contextlib import contextmanager
from importlib import import_module
from threading import RLock

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .extension import _require_vllm_release_line

CAPABILITY = "hcu-slimquant-w4a8"
METHOD = "slimquant_w4a8"
W8_METHOD = "slimquant_w8a8"
MARLIN_METHOD = "slimquant_marlin"
_SPECIALIZED_EXTENSIONS = frozenset({"minimax31_slimquant", "kimi31_slimquant_exp"})
_SPECIALIZED_CAPABILITIES = frozenset({
    "minimax31-slimquant", "kimi31-slimquant-preload-experimental",
})
_lock = RLock()
_published = None
_failure = False
_activating = False


def _after_fork_child():
    global _lock, _failure
    _lock = RLock()
    if _activating:
        _failure = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


@contextmanager
def _attempt():
    global _activating
    if _failure:
        raise ExtensionCommitError("SlimQuant activation failed; restart the process")
    if _activating:
        raise RuntimeError("SlimQuant activation re-entered before completion")
    _activating = True
    try:
        yield
    finally:
        _activating = False


def activate(context):
    global _published, _failure
    _require_vllm_release_line(context.vllm_version)
    if (_SPECIALIZED_EXTENSIONS.intersection(context.requested_extensions)
            or _SPECIALIZED_CAPABILITIES.intersection(context.requested_capabilities)):
        # Those explicitly selected extensions own the same checkpoint method.
        # Do not publish or advertise a healthy second owner.
        raise RuntimeError("Default registration yields to specialized SlimQuant")
    with _lock, _attempt():
        if _failure:
            raise ExtensionCommitError(
                "SlimQuant publication failed; restart the process"
            )
        if _published is not None:
            check_health()
            return
        implementation = import_module("hcu_vllm_das.slimquant")
        configs = {
            METHOD: implementation.SlimQuantConfig,
            W8_METHOD: implementation.SlimQuantW8A8Config,
            MARLIN_METHOD: implementation.SlimQuantMarlinConfig,
        }
        policy = import_module("hcu_vllm_das.quantization.deepseek_v3_fp8_policy")
        policy.prepare()
        registry = import_module("vllm.model_executor.layers.quantization")
        for method, config in configs.items():
            try:
                existing = registry.get_quantization_config(method)
            except ValueError:
                existing = None
            if existing is not None and existing is not config:
                raise RuntimeError(
                    f"SlimQuant quantization method {method} already has another owner"
                )
        try:
            for method, config in configs.items():
                registry.register_quantization_config(method)(config)
            from hcu_adapter.bridges.vllm_model_load import register_post_model_load

            from .quantization.channel_projections import bind_latent_transfer, uses_latent_transfer

            register_post_model_load("slimquant.latent-transfer", bind_latent_transfer,
                                     applies_to=uses_latent_transfer)
            policy.publish()
            _published = configs
            check_health()
        except BaseException as error:
            _failure = True
            raise ExtensionCommitError(
                "SlimQuant publication failed; restart the process"
            ) from error


def check_health():
    if _failure or _published is None:
        raise RuntimeError("SlimQuant has no healthy publication")
    registry = import_module("vllm.model_executor.layers.quantization")
    for method, config in _published.items():
        try:
            owner = registry.get_quantization_config(method)
        except BaseException as error:
            raise ExtensionCommitError(
                "SlimQuant registry unavailable; restart the process"
            ) from error
        if owner is not config:
            raise ExtensionCommitError(
                "SlimQuant registry owner changed; restart the process"
            )
    import_module("hcu_vllm_das.quantization.deepseek_v3_fp8_policy").check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-slimquant",
        api_version=1,
        priority=70,
        capabilities=frozenset({
            CAPABILITY, "hcu-slimquant-w8a8", "hcu-slimquant-marlin",
        }),
        activate=activate,
        check_health=check_health,
    )
