# SPDX-License-Identifier: Apache-2.0
"""Require the Adapter Worker before retaining non-reloadable packed storage."""


def require_update_preflight():
    from hcu_adapter.bridges import vllm_model_load
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or not callable(getattr(vllm_model_load, "validate_model_weight_update", None)):
        raise RuntimeError("Packed experts require an active HCU weight update preflight")
    vllm_model_load.require_model_mutation_guard(config)
