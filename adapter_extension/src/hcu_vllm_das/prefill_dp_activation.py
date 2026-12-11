# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Discover DP prefill delayer and EP idle providers without framework imports."""

from __future__ import annotations

from hcu_adapter.extensions import ExtensionSpec


def activate(context) -> None:
    from packaging.version import Version
    from vllm.platforms import current_platform

    from .environment import (
        _MASTER_SWITCH,
        _flag,
        deepep_num_sms,
        prefill_delayer_enabled,
        prefill_ep_idle_enabled,
    )

    if Version(context.vllm_version).release[:2] != (0, 33):
        raise RuntimeError("HCU prefill DP extension requires vLLM 0.33")
    if not current_platform.is_rocm() or current_platform.device_name != "hcu":
        raise RuntimeError("HCU prefill DP extension requires the HCU platform")

    requested = getattr(context, "requested_capabilities", frozenset())
    delayer_on = prefill_delayer_enabled()
    ep_idle_on = prefill_ep_idle_enabled()
    ht_sms = deepep_num_sms()

    if "prefill-delayer" in requested and not delayer_on:
        raise ValueError("prefill-delayer capability requires VLLM_HCU_PREFILL_DELAYER=1")
    if "prefill-ep-idle" in requested and not ep_idle_on:
        raise ValueError("prefill-ep-idle capability requires VLLM_HCU_PREFILL_EP_IDLE=1")
    if "deepep-ht-sm" in requested and ht_sms is None:
        raise ValueError("deepep-ht-sm capability requires VLLM_HCU_DEEPEP_NUM_SMS")

    if delayer_on:
        from . import prefill_delayer

        prefill_delayer.apply()

    if ht_sms is not None:
        from . import deepep_ht_sm

        deepep_ht_sm.apply()

    if _flag(_MASTER_SWITCH, default=True):
        from . import deepep_ht_sm

        deepep_ht_sm.apply_ht_per_token_quant()
        deepep_ht_sm.apply_ht_opt_layout()

    if ep_idle_on:
        from hcu_adapter.bridges.vllm_model_load import register_post_model_load

        from .prefill_ep_idle import on_post_model_load

        register_post_model_load("das-hcu-prefill-ep-idle", on_post_model_load)


def extension_spec() -> ExtensionSpec:
    return ExtensionSpec(
        name="das-hcu-prefill-dp",
        api_version=1,
        priority=56,
        capabilities=frozenset({"prefill-delayer", "prefill-ep-idle", "deepep-ht-sm"}),
        activate=activate,
    )
