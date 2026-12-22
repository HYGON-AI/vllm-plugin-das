# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep import identifiers intact and normalize only HCU diagnostics."""

import importlib
import re
from types import ModuleType

_BACKEND = re.compile(r"(?<=[_./\\])amd(?=[./\\'\"]|$)", re.IGNORECASE)


def display_path(value: object) -> str:
    return _BACKEND.sub("<backend>", str(value))


def import_target(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        message = display_path(exc)
        if message == str(exc):
            raise
        error = ModuleNotFoundError if isinstance(exc, ModuleNotFoundError) else ImportError
        raise error(message, name=exc.name, path=exc.path) from None
