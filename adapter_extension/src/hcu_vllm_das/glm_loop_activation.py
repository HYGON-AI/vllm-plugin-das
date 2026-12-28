# SPDX-License-Identifier: Apache-2.0
"""Publish the HCU GLM-5.4 backport only for missing vLLM 0.36 models."""

from packaging.version import Version
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

_publication = None


def check_health():
    if _publication is None:
        raise RuntimeError("GLM Loop extension has not activated")
    for mapping, name, owner in _publication:
        if mapping.get(name) is not owner:
            raise ExtensionCommitError(f"GLM Loop registration changed for {name}")


def activate(context):
    global _publication
    if _publication is not None:
        check_health()
        return
    from hcu_adapter.infra.hcu_env import vllm_custom_ops_allowed

    version = Version(context.vllm_version or "0")
    if version.epoch or version.release[:2] != (0, 36) or not vllm_custom_ops_allowed():
        _publication = ()
        return

    from .models.glm_loop.registration import register

    _publication = register()
    check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-glm-loop",
        api_version=1,
        priority=72,
        capabilities=frozenset({"glm-loop-model"}),
        activate=activate,
        check_health=check_health,
    )
