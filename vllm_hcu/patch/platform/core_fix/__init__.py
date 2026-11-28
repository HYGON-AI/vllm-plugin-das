# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Explicit platform/core callback ordering for the audited target vLLM API.

Importing this package is side-effect free.  The dispatcher calls
``register_platform_core_callbacks`` after the exact import coordinator is
installed; callbacks then run immediately for already-loaded exact targets or
after the first successful load of an as-yet-unloaded target.
"""

from __future__ import annotations

from vllm_hcu.patch.import_coordinator import (
    IMPORT_COORDINATOR,
    ExactImportCoordinator,
    ImportRegistration,
)

from . import (
    patch_deep_gemm_foundation,
    patch_step5_envs,
    patch_step5_config_exports,
    patch_step5_config_registry,
    patch_step5_speculative_config,
    patch_step5_splitting_ops,
    patch_step5_compile_prefix,
    patch_step5_ep_graph_capture,
    patch_compilation_config,
    patch_engram_config,
    patch_engine_args,
    patch_envs,
    patch_hy_v3_reasoning_parser,
    patch_hy_v3_tool_parser,
    patch_import_utils,
    patch_kv_connector_fallback,
    patch_hisparse_kv_limits,
    patch_hisparse_sparse_gather,
    patch_hisparse_kv_limits,
    patch_hisparse_sparse_gather,
    patch_hisparse_wheel_bridge,
    patch_kimi_k31_kv_groups,
    patch_kimi_tiktoken_encode,
    patch_gdn_conv_probe,
    patch_smoke_layer_filter,
    patch_decode_bench_connector,
    patch_layer_name,
    patch_lightop_indexer_clean_logits,
    patch_nixl_utils,
    patch_qwen4_exp_pp,
    patch_slimquant_registry,
    patch_vllm_config,
)


# This tuple is deliberately hand-ordered.  Do not replace it with package or
# directory discovery: ordering is part of the plugin contract and must remain
# reviewable when vLLM is upgraded.
_ORDERED_ADAPTERS = (
    patch_deep_gemm_foundation,
    patch_envs,
    patch_engram_config,
    patch_import_utils,
    patch_layer_name,
    patch_nixl_utils,
    patch_engine_args,
    patch_compilation_config,
    patch_vllm_config,
    patch_qwen4_exp_pp,
    patch_slimquant_registry,
    patch_hy_v3_reasoning_parser,
    patch_hy_v3_tool_parser,
    patch_step5_envs,
    patch_step5_config_exports,
    patch_step5_config_registry,
    patch_step5_speculative_config,
    patch_step5_splitting_ops,
    patch_step5_compile_prefix,
    patch_step5_ep_graph_capture,
    patch_smoke_layer_filter,
    patch_gdn_conv_probe,
    patch_decode_bench_connector,
    patch_lightop_indexer_clean_logits,
    patch_kimi_k31_kv_groups,
    patch_kimi_tiktoken_encode,
)


def register_platform_core_callbacks(
    coordinator: ExactImportCoordinator = IMPORT_COORDINATOR,
) -> tuple[ImportRegistration, ...]:
    """Arm every platform/core adapter in deterministic order."""

    registrations: list[ImportRegistration] = []
    for adapter in _ORDERED_ADAPTERS:
        if adapter is patch_layer_name:
            patch_layer_name.arm_partial_import_bridge()
        if adapter is patch_engine_args:
            # ``arg_utils`` itself can trigger the first platform discovery
            # before EngineArgs/AsyncEngineArgs are defined.  Arm its exact
            # decorator boundary before publishing the normal post-import
            # callback; the public patch registry keeps both paths one-shot.
            patch_engine_args.arm_partial_import_bridge()
        registrations.append(
            coordinator.register_callback(
                adapter.PATCH_ID,
                adapter.TARGET_MODULE,
                adapter.apply_to_module,
                targets=adapter.TARGETS,
            )
        )
    # HiSparseConnector must be registered before VllmConfig validates the
    # connector name; importing the wheel factory here would re-enter vllm while
    # this platform patch is still running, so arm it on the factory import
    # boundary instead (the coordinator runs it after the module loads).
    try:
        registrations.append(
            patch_hisparse_wheel_bridge.arm_factory_callback(coordinator)
        )
    except Exception:  # pragma: no cover - wheel without connector framework
        pass
    return tuple(registrations)


def platform_core_callback_names() -> tuple[tuple[str, str], ...]:
    """Return the frozen callback inventory for doctor/tests."""

    return tuple(
        (adapter.PATCH_ID, adapter.TARGET_MODULE) for adapter in _ORDERED_ADAPTERS
    )


__all__ = [
    "platform_core_callback_names",
    "register_platform_core_callbacks",
]
