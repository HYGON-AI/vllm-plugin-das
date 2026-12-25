# SPDX-License-Identifier: Apache-2.0
"""Discover the Qwen4Exp QSA providers without importing Core models."""

from hcu_adapter.extensions import ExtensionSpec


def activate(context):
    import os
    import torch
    from packaging.version import Version
    from vllm.platforms import current_platform
    from .environment import qwen4_optional_ops_enabled

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU QSA requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU QSA requires the HCU platform")

    # On gfx936, SharedExperts aux_stream inside FULL HIP graphs serializes with
    # routed MoE and adds ~27 us/layer (~1.16 ms/step) of inter-stream barriers.
    optional = qwen4_optional_ops_enabled()
    if optional and torch.cuda.is_available():
        arch = getattr(
            torch.cuda.get_device_properties(torch.cuda.current_device()),
            "gcnArchName",
            "",
        ).split(":")[0]
        if arch == "gfx936":
            from pathlib import Path

            directory = Path(__file__).parent / "_gfx936"
            for key, name in (
                ("VLLM_HCU_FAST_METADATA_LIB", "fast_metadata"),
                ("VLLM_HCU_SKINNY_LM_HEAD_LIB", "skinny_lm_head"),
                ("VLLM_HCU_GDN_NT_SSM_LIB", "gdn_conv_ssm_mtp_nt"),
            ):
                library = directory / f"lib{name}_v1.so"
                if library.is_file():
                    os.environ.setdefault(key, str(library))
            os.environ.setdefault("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "1")

    from .attention.qwen4_qsa import install
    from .attention.qwen4_qsa_bf16 import install as install_bf16_reader
    from .moe.qwen4_softmax import install_qwen4_packed_dp_router
    from .qwen4_mtp_local_argmax import install as install_mtp_local_argmax
    from .qwen4_skinny_lm_head import install_skinny_lm_head
    from .qwen4_ipc_agrs import install_ipc_agrs
    from .qwen4_fast_metadata import install_fast_metadata, install_ple_graph_boundaries
    from .qwen4_fast_qsa_select import install_fast_qsa_select
    from .qwen4_dmtp import install_qwen4_dmtp
    from .qwen4_new_kernels import (
        install_gdn_conv_ssm_mtp_decode,
        install_hc_combine_mix_tp1,
        install_hc_combine_norm_boltops,
        install_moe_router_topk,
        install_moe_shared_expert_gated,
        install_mtp_share_qsa_indices,
        install_qsa_output_gate,
    )

    install()
    from . import qwen4_w4a8_policy

    qwen4_w4a8_policy.install()
    if os.environ.get("VLLM_HCU_QWEN4_DSPINE2") == "1":
        from . import dspine2, mooncake_divergent, qwen4_aux

        qwen4_aux.install()
        dspine2.install()
        mooncake_divergent.install()
    # Register the resolved GDN mode even when the master switch disables it.
    install_gdn_conv_ssm_mtp_decode()
    if optional:
        install_fast_metadata()
    # Both Core and the HIP metadata provider write only the active slice.
    install_ple_graph_boundaries()
    if not optional:
        install_qwen4_dmtp()
        return
    install_bf16_reader()
    install_fast_qsa_select()
    install_qwen4_packed_dp_router()
    install_mtp_local_argmax()
    install_skinny_lm_head()
    install_ipc_agrs()
    install_moe_shared_expert_gated()
    if os.environ.get("VLLM_HCU_QWEN4_STABLE_PREFIX") == "1":
        from .qwen4_stable_prefix import install as install_stable_prefix

        install_stable_prefix()
    else:
        install_hc_combine_norm_boltops()
        install_hc_combine_mix_tp1()
    install_moe_router_topk()
    install_qsa_output_gate()
    install_mtp_share_qsa_indices()
    install_qwen4_dmtp()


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
