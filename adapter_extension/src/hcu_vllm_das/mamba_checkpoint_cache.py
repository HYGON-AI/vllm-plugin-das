# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Use Core's detached checkpoints and retain only the opt-in chunk optimization.

The upstream manager owns validation, allocation, publication and lifetime.
A detached checkpoint can cross a resumed state slot without overwriting it.
"""

from __future__ import annotations

import __future__
import ast
import functools
from importlib import import_module
import inspect
import linecache
import textwrap
from types import ModuleType

SCHEDULER_MODULE = "vllm.v1.core.sched.scheduler"

_SCHEDULER_MARKER = "_hcu_mamba_checkpoint_scheduler_applied"
_SCHEDULER_WRAPPER = "_hcu_mamba_checkpoint_scheduler_wrapper"


class MambaCheckpointCompatibilityError(RuntimeError):
    """Raised when an audited vLLM 0.36 Mamba checkpoint seam drifts."""


def _load_exact_module(expected_name: str, module: ModuleType | None) -> ModuleType:
    target = import_module(expected_name) if module is None else module
    if not isinstance(target, ModuleType) or target.__name__ != expected_name:
        raise MambaCheckpointCompatibilityError(
            f"expected module {expected_name}, got {target!r}"
        )
    return target


def _require_class(module: ModuleType, name: str, label: str) -> type:
    cls = getattr(module, name, None)
    if not isinstance(cls, type):
        raise MambaCheckpointCompatibilityError(f"{label} is unavailable")
    return cls


def _require_callable(owner: object, name: str, label: str):
    fn = getattr(owner, name, None)
    if not callable(fn):
        raise MambaCheckpointCompatibilityError(f"{label} is unavailable")
    return fn


def _require_signature_prefix(fn, label: str, prefix: tuple[str, ...]) -> None:
    params = tuple(inspect.signature(fn).parameters)
    if params[: len(prefix)] != prefix:
        raise MambaCheckpointCompatibilityError(
            f"{label} signature changed: expected prefix {prefix}, got {params}"
        )


def _adapt_split(function):
    """Rewrite one audited resumed-block stop condition in memory."""
    label = f"{SCHEDULER_MODULE}.Scheduler._mamba_block_aligned_split"
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise MambaCheckpointCompatibilityError(f"cannot inspect {label}") from exc
    if (
        function.__closure__
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        raise MambaCheckpointCompatibilityError(
            f"unsupported function contract for {label}"
        )
    old = ast.parse(
        "start % block_size != 0 and not use_internal_checkpoint", mode="eval"
    ).body
    new = ast.parse(
        "start % block_size != 0 and not self.mamba_has_prefill_checkpoint_blocks",
        mode="eval",
    ).body
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.IfExp)
        and isinstance(node.body, ast.Name)
        and node.body.id == "next_block_boundary"
        and isinstance(node.orelse, ast.Constant)
        and node.orelse.value == 0
    ]
    if len(candidates) != 1:
        raise MambaCheckpointCompatibilityError(
            f"expected one resumed-block stop in {label}"
        )
    stop = candidates[0]
    if ast.dump(stop.test) == ast.dump(new):
        return function
    if ast.dump(stop.test) != ast.dump(old):
        raise MambaCheckpointCompatibilityError(f"unknown resumed-block stop in {label}")
    stop.test = new
    tree.body[0].decorator_list = []
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    filename = "<hcu_vllm_das.mamba_checkpoint_scheduler>"
    namespace: dict[str, object] = {}
    exec(
        compile(
            source,
            filename,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        function.__globals__,
        namespace,
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return functools.wraps(function)(namespace[function.__name__])


def apply_scheduler(module: ModuleType | None = None) -> bool:
    target = _load_exact_module(SCHEDULER_MODULE, module)
    scheduler = _require_class(target, "Scheduler", f"{SCHEDULER_MODULE}.Scheduler")
    name = "_mamba_block_aligned_split"
    current = getattr(scheduler, name, None)
    if getattr(target, _SCHEDULER_MARKER, False) and getattr(
        current, _SCHEDULER_WRAPPER, False
    ):
        return False
    original = _require_callable(
        scheduler, name, f"{SCHEDULER_MODULE}.Scheduler.{name}"
    )
    _require_signature_prefix(
        original,
        f"{SCHEDULER_MODULE}.Scheduler.{name}",
        (
            "self",
            "request",
            "num_new_tokens",
            "num_new_local_computed_tokens",
            "num_external_computed_tokens",
        ),
    )
    adapted = _adapt_split(original)

    @functools.wraps(original)
    def split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        return adapted(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    setattr(split, _SCHEDULER_WRAPPER, True)
    target._hcu_original_checkpoint_split = original
    setattr(scheduler, name, split)
    setattr(target, _SCHEDULER_MARKER, True)
    return True
