# SPDX-License-Identifier: Apache-2.0
"""Opt-in gfx936 dispatch for Marlin expert fusions."""

import os
from pathlib import Path


def _install_marlin_bridge(module):
    from .moe.dispatch import install

    policy = Path(__file__).resolve().parent / "policy" / "moe.json"
    install(module, policy, os.environ.get("VLLM_HCU_GFX936_MOE_AUDIT"),
            os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER"))


def _install_model_fusions(module):
    from .model import install
    from .moe.reduction import install as install_fusion

    install(module, (install_fusion,))


def _register_callbacks():
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR

    from .aot import install

    install()
    with IMPORT_COORDINATOR.registration_batch():
        IMPORT_COORDINATOR.install()
        IMPORT_COORDINATOR.register_callback(
            "gfx936_fusions._install_marlin_bridge", "aiter.fused_moe_c", _install_marlin_bridge
        )
        IMPORT_COORDINATOR.register_callback(
            "gfx936_fusions._install_model_fusions",
            "vllm.model_executor.models.qwen3_5",
            _install_model_fusions,
        )


def activate():
    from vllm_hcu.patch.runtime_state import run_patch

    run_patch("gfx936_fusions.bootstrap", ("vllm_hcu.gfx936_fusions",), _register_callbacks)
