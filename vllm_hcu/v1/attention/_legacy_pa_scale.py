# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Host-only scale qualification for the optional legacy E5M2 PA path."""
from contextvars import ContextVar
from functools import wraps

legacy_k_scale_unit: ContextVar[bool] = ContextVar("hcu_legacy_k_scale_unit", default=False)


def with_legacy_unit_k_scale(forward):
    @wraps(forward)
    def wrapped(self, layer, *args, **kwargs):
        value = getattr(layer, "_k_scale_float", None)
        token = legacy_k_scale_unit.set(type(value) in (float, int) and value == 1.0)
        try:
            return forward(self, layer, *args, **kwargs)
        finally:
            legacy_k_scale_unit.reset(token)
    return wrapped
