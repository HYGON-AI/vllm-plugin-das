# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Host-only scale qualification for the optional legacy E5M2 PA path."""
import os
from contextvars import ContextVar
from functools import wraps

legacy_k_scale_unit: ContextVar[bool] = ContextVar("hcu_legacy_k_scale_unit", default=False)


def legacy_pa_requested() -> bool:
    # Switching the attention kernel can change rounding during decode.
    return os.environ.get("VLLM_HCU_QWEN_LEGACY_E5M2_PA") == "1"


def with_legacy_unit_k_scale(forward):
    @wraps(forward)
    def wrapped(self, layer, *args, **kwargs):
        if not legacy_pa_requested():
            return forward(self, layer, *args, **kwargs)
        value = getattr(layer, "_k_scale_float", None)
        token = legacy_k_scale_unit.set(type(value) in (float, int) and value == 1.0)
        try:
            return forward(self, layer, *args, **kwargs)
        finally:
            legacy_k_scale_unit.reset(token)
    return wrapped
