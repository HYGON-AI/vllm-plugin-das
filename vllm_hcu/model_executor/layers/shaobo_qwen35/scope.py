# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Scope the shared vLLM launch hooks to a bound 27B layer, even on exceptions."""

from contextvars import ContextVar
from functools import wraps

_active = ContextVar("shaobo_qwen35_device", default=None)


def scoped(fn, device):
    @wraps(fn)
    def call(*args, **kwargs):
        token = _active.set(device)
        try:
            return fn(*args, **kwargs)
        finally:
            _active.reset(token)

    return call


def active(tensor):
    device = _active.get()
    return device is not None and getattr(tensor, "device", None) == device


_pages = ContextVar("q27_forward_pages", default=None)


def page_scope(fn):
    """Own the remap only within this model invocation, including graph capture."""

    @wraps(fn)
    def call(*args, **kwargs):
        token = _pages.set([])
        try:
            return fn(*args, **kwargs)
        finally:
            _pages.reset(token)

    return call


def remap_pages(table):
    slot = _pages.get()
    if slot and slot[0] is table:
        return slot[1], True
    pages = (table * 2).contiguous()
    if slot is not None:
        slot[:] = [table, pages]
    return pages, False
