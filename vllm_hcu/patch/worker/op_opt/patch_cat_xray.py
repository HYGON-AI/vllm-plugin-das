# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Capture-time ``torch.cat`` X-ray probe (diagnosis; kill switch provided).

Why: inside FULL-graph replay the ``aten::cat`` owners are unreadable
from a trace (replay executes no python; the recorded stack is
``graphs.py replay`` only). The 12L dp2tp4 window (B0, nmz16
0.28.1+das.77acaf6) counts only 56 cpu-op ``aten::cat`` per window
(~10-11 ms), so on this deployment cat is a LOW-FREQUENCY family: the
target is attribution, not volume — anchoring the few owners (a
32-launch slice inside the DFlash proposer's
``combine_hidden_states(torch.cat(aux, -1))`` feed, per
dflash/speculator.py propose) decides whether any residual cat work is
worth a follow-up. Capture is the only phase those calls run as python:
this adapter swaps ``torch.cat`` and, while
``torch.cuda.is_current_stream_capturing()`` is true, logs each unique
(signature, vllm stack head) pair — shapes, dtypes, contiguity flags,
``out=`` presence, and the nearest vllm/lightop frames.

Instrument semantics and safety (cudagraph-capture-safety review):

- Eager traffic only pays wrapper dispatch plus a cheap host query; the
  log path is capture-gated, so replay is untouched by construction.
- The wrapper performs no device writes, no tensor creation, and no D2H
  sync: ``shape``/``dtype``/``is_contiguous()`` are host metadata, and
  the whole logging body is wrapped in ``try/except`` so the probe can
  never raise into an active capture.
- Known blind spot: modules binding ``from torch import cat`` before
  worker patch application keep the unpatched symbol. vLLM model code
  uses ``torch.cat`` attribute access, which is what the audited call
  sites do.

Default armed (user ruling 2026-11-18): one instrumented B0c run
collects the full attribution, after which the probe disarms ITSELF —
when the signature budget (``_MAX_SIGNATURES`` distinct call sites) is
exhausted the wrapper logs one summary line and turns into a permanent
pass-through, so nobody has to remember to flip the kill switch on a
later deploy. The kill switch remains for early aborts:
``VLLM_HCU_CAT_XRAY=0`` disables both logging and arming.
"""

from __future__ import annotations

import logging
import os
import traceback
from collections.abc import Callable
from types import ModuleType

import torch

from ._common import already_applied, load_exact_module, require_callable

# The "vllm." prefix is required for serve visibility: vLLM's dictConfig
# attaches its handler to the vllm logger only (propagate=False), so a plain
# logging.getLogger(__name__) record is silently dropped and the capture probe
# would be unknowable from server logs (same fix as patch_kimi_k3_eager_ar.py).
_logger = logging.getLogger("vllm.hcu.cat_xray")

TARGET_MODULE = "torch"
PATCH_ID = "worker.op_opt.cat_capture_xray"
TARGETS = ("torch.cat",)
_MARKER = "_vllm_hcu_cat_xray_applied"
_WRAPPER = "_vllm_hcu_cat_xray_wrapper"
_ORIGINAL_ATTR = "_vllm_hcu_cat_xray_original"

_ENV = "VLLM_HCU_CAT_XRAY"
_MAX_SIGNATURES = 24
_STACK_LINES = 8

_ORIGINAL: Callable[..., object] | None = None
_SEEN: set[tuple[str, str]] = set()
_AUTO_DISARMED = False


def _enabled() -> bool:
    if _AUTO_DISARMED:
        return False
    return os.environ.get(_ENV, "1").strip().lower() not in ("0", "false", "off")


def _disarm(reason: str) -> None:
    global _AUTO_DISARMED
    if _AUTO_DISARMED:
        return
    _AUTO_DISARMED = True
    _logger.warning(
        "CAT-XRAY disarmed (%s) after %d signatures; wrapper is now a "
        "pass-through",
        reason,
        len(_SEEN),
    )


def _signature_of(tensors, dim, out) -> str:
    parts = [f"dim={dim}"]
    for index, tensor in enumerate(tensors):
        try:
            parts.append(
                f"in{index}{tuple(tensor.shape)}:"
                f"{str(tensor.dtype).replace('torch.', '')}"
                f":{'C' if tensor.is_contiguous() else 'S'}"
            )
        except Exception:  # pragma: no cover - defensive
            parts.append(f"in{index}<?>")
    if out is not None:
        try:
            parts.append(f"out{tuple(out.shape)}")
        except Exception:  # pragma: no cover - defensive
            parts.append("out<?>")
    return " ".join(parts)


def _vllm_stack_head() -> str:
    keep = []
    for frame in traceback.extract_stack()[:-1]:
        if "vllm" in frame.filename or "lightop" in frame.filename:
            keep.append(
                f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}: {frame.name}"
            )
    return " <- ".join(keep[-_STACK_LINES:])


def reset_state() -> None:
    """Drop the dedup set and re-arm (test isolation / post-mortem re-run)."""
    global _AUTO_DISARMED
    _SEEN.clear()
    _AUTO_DISARMED = False


def _hcu_cat(tensors, dim=0, *, out=None, **kwargs):
    try:
        if _enabled() and torch.cuda.is_current_stream_capturing():
            signature = _signature_of(tensors, dim, out)
            key = (signature, _vllm_stack_head())
            if key not in _SEEN and len(_SEEN) < _MAX_SIGNATURES:
                _SEEN.add(key)
                _logger.warning(
                    "CAT-XRAY sig %d/%d: %s | stack: %s",
                    len(_SEEN),
                    _MAX_SIGNATURES,
                    signature,
                    key[1] or "(no vllm frames)",
                )
                if len(_SEEN) >= _MAX_SIGNATURES:
                    _disarm("signature budget exhausted")
    except Exception:  # pragma: no cover - probe must never break capture
        pass
    assert _ORIGINAL is not None
    return _ORIGINAL(tensors, dim, out=out, **kwargs)


def apply_to_module(module: ModuleType) -> bool:
    global _ORIGINAL
    torch_mod = load_exact_module(TARGET_MODULE, module)
    wrapped = ((torch_mod, "cat", TARGETS[0], _WRAPPER),)
    if already_applied(torch_mod, _MARKER, wrapped):
        return False

    # torch.cat is a C builtin without an inspectable signature; the wrapper
    # below preserves the documented ``(tensors, dim=0, *, out=None)`` surface
    # and forwards anything else untouched.
    _ORIGINAL = require_callable(torch_mod, "cat", TARGETS[0])
    setattr(_hcu_cat, _WRAPPER, True)
    setattr(torch_mod, _ORIGINAL_ATTR, _ORIGINAL)
    torch_mod.cat = _hcu_cat
    setattr(torch_mod, _MARKER, True)
    return True


__all__ = [
    "PATCH_ID",
    "TARGETS",
    "TARGET_MODULE",
    "apply_to_module",
    "reset_state",
]
