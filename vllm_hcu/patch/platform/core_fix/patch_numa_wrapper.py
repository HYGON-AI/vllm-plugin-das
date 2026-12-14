# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep NUMA subprocess launch usable with nonexecutable wheel data files."""

from __future__ import annotations

import functools
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import tempfile
import threading
from types import ModuleType

from ._common import (
    apply_once,
    load_exact_module,
    require_callable,
    require_positional_signature,
)

TARGET_MODULE = "vllm.utils.numa_utils"
PATCH_ID = "platform.core_fix.numa.wrapper_executable"
TARGETS = (f"{TARGET_MODULE}._mp_set_executable",)
_MARKER = "_vllm_hcu_numa_wrapper_executable_applied"
_LOCK = threading.Lock()
_WRAPPERS: dict[str, tuple[tempfile.TemporaryDirectory, Path]] = {}
logger = logging.getLogger(__name__)


def _executable_copy(source: str) -> str:
    with _LOCK:
        cached = _WRAPPERS.get(source)
        if cached is not None and os.access(cached[1], os.X_OK):
            return str(cached[1])

        directory = tempfile.TemporaryDirectory(prefix="vllm-hcu-numa-")
        wrapper = Path(directory.name) / "numa_wrapper.sh"
        try:
            wrapper.write_bytes(Path(source).read_bytes())
            wrapper.chmod(0o700)
            if not os.access(wrapper, os.X_OK):
                raise RuntimeError(
                    "NUMA wrapper staging directory does not allow execution; "
                    "set TMPDIR to a writable directory that permits execution"
                )
        except BaseException:
            directory.cleanup()
            raise

        # Retain the private directory while child processes may still use it.
        _WRAPPERS[source] = (directory, wrapper)
        logger.warning(
            "NUMA wrapper %s is not executable; using private copy %s",
            source,
            wrapper,
        )
        return str(wrapper)


def apply_to_module(module: ModuleType) -> bool:
    numa_utils = load_exact_module(TARGET_MODULE, module)
    if getattr(numa_utils, _MARKER, False):
        return False
    original = require_callable(numa_utils, "_mp_set_executable", TARGETS[0])
    require_positional_signature(original, TARGETS[0], ("executable", "debug_str"))

    @functools.wraps(original)
    @contextmanager
    def hcu_mp_set_executable(executable: str, debug_str: str):
        # Core reaches this context only after resolving a nonempty binding.
        if numa_utils.envs.VLLM_WORKER_MULTIPROC_METHOD == "spawn" and not os.access(
            executable, os.X_OK
        ):
            source = executable
            executable = _executable_copy(source)
            debug_str = f"{executable} (private copy of {source})"
        with original(executable, debug_str):
            yield

    numa_utils._mp_set_executable = hcu_mp_set_executable
    setattr(numa_utils, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    numa_utils = load_exact_module(TARGET_MODULE, module)
    return apply_once(
        patch_id=PATCH_ID,
        targets=TARGETS,
        marker_owner=numa_utils,
        marker=_MARKER,
        callback=lambda: apply_to_module(numa_utils),
    )


__all__ = ["PATCH_ID", "TARGETS", "TARGET_MODULE", "apply", "apply_to_module"]
