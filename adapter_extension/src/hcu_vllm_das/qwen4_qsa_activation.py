# SPDX-License-Identifier: Apache-2.0
"""Discover the Qwen4Exp QSA providers without importing Core models."""

from hcu_adapter.extensions import ExtensionSpec


def activate(context):
    from packaging.version import Version
    from vllm.platforms import current_platform

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU QSA requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU QSA requires the HCU platform")

    from .attention.qwen4_qsa import install
    from .attention.qwen4_qsa_bf16 import install as install_bf16_reader
    from .attention.qwen4_mtp_prefill import install as install_mtp_prefill
    from .moe.qwen4_softmax import install_qwen4_packed_dp_router
    from .moe.qwen4_shared_activation import install_qwen4_shared_activation
    from .qwen4_mtp_local_argmax import install as install_mtp_local_argmax

    install()
    install_bf16_reader()
    install_qwen4_packed_dp_router()
    install_qwen4_shared_activation()
    install_mtp_local_argmax()
    install_mtp_prefill()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-qwen4-qsa",
        api_version=1,
        priority=54,
        # Preserve the deployment assertion used by the earlier Qwen3.8
        # candidate without registering a second QSA execution owner.
        capabilities=frozenset({"qwen4-qsa-e5m2", "qwen38-qsa-fp8"}),
        activate=activate,
    )
