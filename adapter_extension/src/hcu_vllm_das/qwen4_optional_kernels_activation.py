# SPDX-License-Identifier: Apache-2.0
"""W8A8-derived single-card kernel integrations for Qwen4 W4A8.

Only the dependency-free HC BoltOPs paths are enabled here.  Other W8A8
installers in :mod:`hcu_vllm_das.qwen4_new_kernels` need external kernel
binaries/directories that are not present in the W4A8 image and are skipped.
"""

from __future__ import annotations

import os

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("Qwen4 optional kernels require vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("Qwen4 optional kernels require the HCU platform")
    if os.environ.get("VLLM_HCU_QWEN4_OPTIONAL_KERNELS", "1") == "0":
        return

    # HC mix on TP1 uses the installed BoltOPs package; this is the only
    # selector that does not require the missing /jsyadmin kernel directory.
    os.environ.setdefault("VLLM_HCU_QWEN4_HC_TP1", "boltops")

    from . import qwen4_new_kernels

    qwen4_new_kernels.install_hc_combine_norm_boltops()
    qwen4_new_kernels.install_hc_combine_mix_tp1()

    if os.environ.get("VLLM_HCU_QWEN4_MTP_LOCAL_ARGMAX", "1") != "0":
        from .qwen4_mtp_local_argmax import install as _install_mtp_local_argmax

        _install_mtp_local_argmax()

    qwen4_new_kernels.install_qsa_output_gate()

    from .qwen4_fast_qsa_select import install_fast_qsa_select

    install_fast_qsa_select()

    from .qwen4_fast_metadata import install_fast_metadata

    install_fast_metadata()

    from .qwen4_skinny_lm_head import install_skinny_lm_head

    install_skinny_lm_head()

    from .qwen4.low_latency_qsa_top512_hip import enable as _enable_qsa_top512_hip

    _enable_qsa_top512_hip()


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-qwen4-optional-kernels",
        api_version=1,
        priority=54,
        capabilities=frozenset({"qwen4-optional-kernels"}),
        activate=activate,
    )
