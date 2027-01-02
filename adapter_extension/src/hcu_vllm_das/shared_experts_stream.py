# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Default VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 on HCU under master switch.

Inside FULL HIP graphs on HCU (measured across gfx936 and gfx938), launching
MoE shared experts on a separate auxiliary stream adds ~17-22 us/layer
(~0.7-0.9 ms per 40-layer decode step) of inter-stream event synchronization
overhead across batch sizes B=1..64. Defaulting vLLM Core's official
``VLLM_DISABLE_SHARED_EXPERTS_STREAM=1`` when ``optional_custom_ops_allowed()``
is True removes those graph barriers for all MoE models with shared experts
while honoring explicit user overrides (``VLLM_DISABLE_SHARED_EXPERTS_STREAM=0``)
and ``VLLM_HCU_USE_CUSTOM_OPS=0``.
"""

from __future__ import annotations

import logging
import os

from .environment import optional_custom_ops_allowed

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_ENV_NAME = "VLLM_DISABLE_SHARED_EXPERTS_STREAM"
_APPLIED_LOGGED = False


def install(*, platform=None, envs_mod=None) -> bool:
    """Apply reversible HCU single-stream default for MoE shared experts via vllm.envs."""
    global _APPLIED_LOGGED
    if platform is None:
        try:
            from vllm.platforms import current_platform as platform
        except Exception:
            return False
    if not (
        getattr(platform, "is_rocm", lambda: False)()
        and getattr(platform, "device_name", None) == "hcu"
    ):
        return False
    if envs_mod is None:
        try:
            import vllm.envs as envs_mod
        except Exception:
            return False
    env_vars = getattr(envs_mod, "environment_variables", None)
    if not isinstance(env_vars, dict) or _ENV_NAME not in env_vars:
        return False
    orig = env_vars[_ENV_NAME]
    if getattr(orig, "_hcu_shared_experts_stream", False):
        return optional_custom_ops_allowed() and _ENV_NAME not in os.environ

    def _hcu_disable_shared_experts_stream() -> bool:
        if _ENV_NAME in os.environ:
            return bool(orig())
        return bool(optional_custom_ops_allowed())

    _hcu_disable_shared_experts_stream._hcu_shared_experts_stream = True
    _hcu_disable_shared_experts_stream._hcu_original = orig
    env_vars[_ENV_NAME] = _hcu_disable_shared_experts_stream

    active = _hcu_disable_shared_experts_stream()
    if active and not _APPLIED_LOGGED:
        _APPLIED_LOGGED = True
        logger.info(
            "HCU defaulted %s=1 (reversible via %s=0 or VLLM_HCU_USE_CUSTOM_OPS=0) "
            "to eliminate FULL HIP graph shared-experts aux-stream barriers",
            _ENV_NAME,
            _ENV_NAME,
        )
    return active


__all__ = ["install"]
