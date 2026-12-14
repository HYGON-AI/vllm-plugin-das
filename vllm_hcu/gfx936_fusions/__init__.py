# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 text, expert and vision fusions."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import ModuleType


_LOG = logging.getLogger(__name__)


def _install_flash_interface(module: ModuleType) -> None:
    from .attention.dispatch import wrap

    native = module.flash_attn_varlen_func
    optimized = wrap(native)
    for name in ("flash_attn_varlen_func", "hg_flash_attn_varlen_func", "varlen_fwd_unified"):
        if getattr(module, name, None) is native:
            setattr(module, name, optimized)


def _install_flash_geometry(module: ModuleType) -> None:
    from .attention.dispatch import install_hcu_metadata

    install_hcu_metadata(module)


def _install_marlin_bridge(module):
    from .moe.dispatch import install

    policy = Path(__file__).resolve().parent / "policy" / "moe.json"
    install(module, policy, os.environ.get("VLLM_HCU_GFX936_MOE_AUDIT"),
            os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER"))


def _install_model_fusions(module: ModuleType) -> None:
    from .gdn import install as install_gdn
    from .moe.reduction import install as install_moe_reduction
    from .vision import install as install_vision
    from .model import install

    install(module, (install_gdn, install_moe_reduction, install_vision))


def _register_callbacks() -> None:
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR

    from .aot import install

    install()
    callbacks = (
        ("flash_attn.flash_attn_interface", _install_flash_interface),
        ("vllm_hcu.v1.attention.backends.flash_attn", _install_flash_geometry),
        ("aiter.fused_moe_c", _install_marlin_bridge),
        ("vllm.model_executor.models.qwen3_5", _install_model_fusions),
    )
    with IMPORT_COORDINATOR.registration_batch():
        IMPORT_COORDINATOR.install()
        for module, callback in callbacks:
            IMPORT_COORDINATOR.register_callback(
                f"gfx936_fusions.{callback.__name__}", module, callback
            )
    _LOG.info("Registered gfx936 fusion dispatch")


def activate() -> None:
    from vllm_hcu.patch.runtime_state import run_patch

    run_patch("gfx936_fusions.bootstrap", ("vllm_hcu.gfx936_fusions",), _register_callbacks)
