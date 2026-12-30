# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Strict helpers shared by worker op-optimization callbacks."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Callable, Sequence
from types import MethodType, ModuleType
from typing import Any


class PatchCompatibilityError(RuntimeError):
    """The imported vLLM module does not expose the audited target API."""


def _changed_method(obj, name, expected):
    # Read the bound method so Dynamo guards instance replacements too.
    bound = getattr(obj, name, None)
    return (not isinstance(bound, MethodType) or bound.__func__ is not expected
            or bound.__self__ is not obj)


def has_vision_call_override(layer):
    """A direct kernel also skips PyTorch's call dispatch before forward."""
    from torch.nn import Module

    if not isinstance(layer, Module):
        state = getattr(layer, "__dict__", None)
        return state is None or "forward" in state
    return (
        type(layer).__call__ is not Module._wrapped_call_impl
        or type(layer)._call_impl is not Module._call_impl
        or layer._compiled_call_impl is not None
        or _changed_method(layer, "_call_impl", Module._call_impl)
        or _changed_method(layer, "forward", type(layer).forward)
    )


def has_vision_quant_override(layer):
    """Avoid bypassing a custom W8A8 implementation or changing its bias."""
    # Direct GEMMs also skip the helper called by the HCU linear forward.
    snapshot = getattr(type(layer), "_vllm_hcu_quanted_forward", None)
    if snapshot is not None:
        helper, code = snapshot
        if helper.__code__ is not code or _changed_method(
            layer, "_forward_with_hcu_quanted", helper
        ):
            return True

    def changed(obj, name, saved):
        expected = getattr(type(obj), saved, None)
        return expected is not None and _changed_method(obj, name, expected)

    return changed(
        getattr(layer, "quant_method", None), "apply", "_vllm_hcu_slimquant_apply"
    ) or changed(
        getattr(layer, "scheme", None), "apply_weights", "_vllm_hcu_w8a8_apply_weights"
    )


def declared_forward(cls, *, inherited=False):
    """Identify the declared method without looking past a plugin override."""
    if inherited:
        # QKVParallelLinear inherits ColumnParallelLinear.forward. A proxy on
        # the subclass must stop the search before that parent declaration.
        cls = next((base for base in cls.__mro__ if "forward" in vars(base)), cls)
    fn = inspect.unwrap(vars(cls).get("forward"))
    if (inspect.isfunction(fn) and fn.__module__ == cls.__module__
            and fn.__qualname__ == f"{cls.__qualname__}.forward"):
        return fn
    return None


def require_vision_forward(
    cls, target, *, positional=(
        "self", "x", "cu_seqlens", "rotary_pos_emb_cos", "rotary_pos_emb_sin",
        "max_seqlen", "sequence_lengths",
    ),
):
    """Check Core's signature, leaving any plugin's calling convention intact."""
    original = require_callable(cls, "forward", target)
    native = declared_forward(cls)
    if native is not None:
        require_exact_signature(native, target, positional=positional)
    return original, original is native


def passthrough_forward(original):
    """Keep an adapter's own marker without changing a decorator's arguments."""
    @functools.wraps(original)
    def forward(*args, **kwargs):
        return original(*args, **kwargs)

    return forward


def load_exact_module(target: str, module: ModuleType | None) -> ModuleType:
    if module is None:
        try:
            module = importlib.import_module(target)
        except Exception as exc:
            raise PatchCompatibilityError(
                f"required HCU patch target {target!r} could not be imported"
            ) from exc
    actual = getattr(module, "__name__", None)
    if actual != target:
        raise PatchCompatibilityError(
            f"required HCU patch expected module {target!r}, got {actual!r}"
        )
    return module


def require_callable(owner: object, name: str, target: str) -> Callable[..., Any]:
    value = getattr(owner, name, None)
    if not callable(value):
        raise PatchCompatibilityError(f"required HCU patch target {target} is missing")
    return value


def require_class(owner: object, name: str, target: str) -> type:
    value = getattr(owner, name, None)
    if not isinstance(value, type):
        raise PatchCompatibilityError(f"required HCU patch target {target} is missing")
    return value


def require_exact_signature(
    function: Callable[..., Any],
    target: str,
    *,
    positional: Sequence[str] = (),
    keyword_only: Sequence[str] = (),
    defaults: dict[str, object] | None = None,
    var_positional: str | None = None,
    var_keyword: str | None = None,
) -> None:
    defaults = defaults or {}
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError) as exc:
        raise PatchCompatibilityError(
            f"cannot inspect required HCU patch target {target}"
        ) from exc

    parameters = tuple(signature.parameters.values())
    expected: list[tuple[str, inspect._ParameterKind]] = [
        (name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in positional
    ]
    expected.extend(
        (name, inspect.Parameter.KEYWORD_ONLY) for name in keyword_only
    )
    if var_positional is not None:
        expected.append((var_positional, inspect.Parameter.VAR_POSITIONAL))
    if var_keyword is not None:
        expected.append((var_keyword, inspect.Parameter.VAR_KEYWORD))

    actual = [(parameter.name, parameter.kind) for parameter in parameters]
    if actual != expected:
        raise PatchCompatibilityError(
            f"required HCU patch target {target} has incompatible signature "
            f"{signature}"
        )

    for parameter in parameters:
        expected_default = defaults.get(parameter.name, inspect.Parameter.empty)
        if parameter.default != expected_default:
            raise PatchCompatibilityError(
                f"required HCU patch target {target} has incompatible signature "
                f"{signature}"
            )


def require_unpatched(
    owner: object,
    name: str,
    target: str,
    wrapper_marker: str,
) -> Callable[..., Any]:
    function = require_callable(owner, name, target)
    if getattr(function, wrapper_marker, False):
        raise PatchCompatibilityError(
            f"required HCU patch target {target} is wrapped without its owner marker"
        )
    return function


def already_applied(
    owner: object,
    marker: str,
    wrapped: Sequence[tuple[object, str, str, str]],
) -> bool:
    """Validate idempotency markers and detect stale/reloaded targets."""

    if not getattr(owner, marker, False):
        return False
    for target_owner, name, target, wrapper_marker in wrapped:
        function = require_callable(target_owner, name, target)
        if not getattr(function, wrapper_marker, False):
            raise PatchCompatibilityError(
                f"required HCU patch marker for {target} is stale; restart the process"
            )
    return True


__all__ = [
    "PatchCompatibilityError",
    "already_applied",
    "declared_forward",
    "load_exact_module",
    "passthrough_forward",
    "require_callable",
    "require_class",
    "require_exact_signature",
    "require_vision_forward",
    "require_unpatched",
]
