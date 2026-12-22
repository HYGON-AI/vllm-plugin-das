# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep import identifiers intact and normalize only HCU diagnostics."""

import importlib
import re
from types import ModuleType

_BACKEND = re.compile(
    r"(?<![a-z0-9])(?:lib)?amd(?:hip64|smi|gpu)?(?![a-z0-9])", re.IGNORECASE
)


def display_path(value: object) -> str:
    return _BACKEND.sub("<backend>", str(value))


def safe_cause(exc: BaseException) -> BaseException:
    """Replace unsafe diagnostics only. Leave unrelated exceptions untouched."""
    if not isinstance(exc, Exception):
        return exc
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        frame = current.__traceback__
        while frame is not None and not _BACKEND.search(frame.tb_frame.f_code.co_filename):
            frame = frame.tb_next
        if frame is not None or _BACKEND.search(str(current)) or any(
            _BACKEND.search(str(note)) for note in getattr(current, "__notes__", ())
        ):
            message = display_path(exc)
            if isinstance(exc, ImportError):
                kind = (
                    ModuleNotFoundError if isinstance(exc, ModuleNotFoundError) else ImportError
                )
                return kind(message, name=exc.name, path=exc.path)
            if isinstance(exc, OSError):
                return OSError(message) if exc.errno is None else OSError(exc.errno, message)
            return RuntimeError(message)
        current = current.__cause__ or (
            None if current.__suppress_context__ else current.__context__
        )
    return exc


def check_failure(exc: BaseException) -> None:
    error = safe_cause(exc)
    if error is not exc:
        raise error from None


def import_target(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except Exception as exc:
        check_failure(exc)
        raise
