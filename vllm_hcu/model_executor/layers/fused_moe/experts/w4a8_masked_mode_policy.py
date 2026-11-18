# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Vendor ``MODE`` pin for the K3 W4A8 masked MoE GEMMs.

Why this exists
---------------
The deployed gfx938 DeepGEMM wheel selects its masked-GEMM kernel through
``select_w4a8_hipc_masked_mode(expected_m, n, k)``. Its table keys the
*expected envelope* and under-serves the real shapes: on both layouts the
vendor pick is beaten by a mode a consumer can pass explicitly, and in the
32-rank production layout it is beaten at every decode envelope.

Measured on the wheel pinned in :data:`MEASURED_DEEPGEMM_VERSION`
(container ``lwc-kimik31-test``, dev0, median of 20 iterations, empirical HBM
copy bandwidth 1379 GB/s, K3.1 Pro W4A8). Layout A is the 32-rank production
service (dp8 x tp4, EP=32: 28 experts per rank, expert weights not
tensor-sharded); layout B is the 8-rank 12-layer service (dp2 x tp4, EP=8:
112 experts per rank, weights TP4-sharded).

Layout A -- 32-rank production service, ``E=28``, gate_up ``6144x3584``
(308 MB/call), down ``3584x3072`` (154 MB/call). The vendor selector returns
MODE 1162 for every envelope <= 16 on *every* shape, so at the deployed
decode envelope (16) the pin is a **no-op on device**; the gain starts at
envelope 32, where the vendor switches to the slower 1322/1642 tiles
(times below are per call, explicit-vs-explicit so no host selector cost is
included)::

    GEMM    envelope  vendor MODE  vendor ms   pinned 1162 pin ms   gain
    gate_up 16        1162         0.1995       1162        0.1995      --
    gate_up 32        1322         0.2190       1162        0.2079   -5.1%
    gate_up 64        1642         0.2908       1162        0.2238  -23.0%
    down    16        1162         0.1203       1162        0.1203      --
    down    32        1322         0.1458       1162        0.1248  -14.4%
    down    64        1642         0.1846       1162        0.1348  -27.0%

Layout B -- 8-rank 12-layer service, ``E=112``, gate_up ``1536x3584``
(308 MB/call), down ``3584x768`` (154 MB/call). Here the vendor's
small-envelope pick is genuinely slower, including at the deployed envelope
16::

    GEMM    envelope  vendor MODE  vendor ms   pinned     pin ms   gain
    down    16        1162         0.2036       1002       0.1318  -35.3%
    down    32        1322         0.2736       1002       0.1392  -49.1%
    down    64        1642         0.3418       1002       0.1411  -58.7%
    gate_up 16/32     1162         0.2490       (vendor)   0.2490      --
    gate_up 64        1642         0.3600       1644       0.2472  -31.3%

A note on `auto` vs explicit timing: `select_w4a8_hipc_masked_mode()` runs on
the host for every launch when no ``config`` is passed (it resolves the table
each time), which inflates wall-clock measurements by ~20-30 us per call. That
host cost disappears inside a captured graph, so it is **not** counted as a
gain here -- only mode changes that alter the kernel are.

The masked GEMM is weight-bandwidth bound (moving the per-expert routed peak
from 1 to 16 changes a call by <2 %), so the gain is not "more math per
byte", it is a tile that streams weights closer to HBM read bandwidth.

Gating model (no runtime probe)
-------------------------------
An earlier draft armed the pin with a "first eager call" probe and disarmed
on error. That cannot work for the decode path: decode graphs are captured
before any eager decode call, and a captured graph keeps whichever kernel
was recorded at capture time, so a probe that waits for an eager decode call
would never arm in time. The pin is therefore gated statically:

1. ``VLLM_HCU_K3_MOE_W4A8_MODE_PIN`` (default **off**; the operator
   turns it on for a production A/B -- the production decode envelope is 16
   and the pin is a device no-op there),
2. the installed DeepGEMM identity equals :data:`MEASURED_DEEPGEMM_VERSION`
   (MODE ids are internal vendor constants; a different build keeps the
   vendor selector and logs one WARNING),
3. the launcher advertises a ``config`` parameter (checked with
   ``inspect.signature`` once per launcher; otherwise one WARNING),
4. the measured ``(n, k)`` shape and the measured envelope window.

The launcher call is never wrapped in ``try/except``: with the wheel identity
pinned, a rejected MODE is a real launch error and must surface as itself
instead of being silently downgraded after some graphs already captured the
pinned kernel.
"""

from __future__ import annotations

import functools
import importlib.metadata
import inspect
import logging

logger = logging.getLogger("vllm.hcu.k3_moe_mode")

#: The DeepGEMM wheel the table above was measured against. The pin is a
#: no-op on any other build: MODE numbers are internal vendor constants.
MEASURED_DEEPGEMM_VERSION = "2.1.0+dtk2604.torch2110.2610081222.g4327ec"

#: Measured shapes and the vendor MODE pinned for each, with the envelope
#: window the measurement covers:
#: ``(kind, (n, k)) -> (MODE, min_envelope, max_envelope)``.
#: Two expert layouts occur in the fleet and both were measured:
#:  * 32-rank production (dp8 x tp4, EP=32): 28 experts per rank and expert
#:    weights are NOT tensor-sharded -> gate_up (6144, 3584), down (3584, 3072);
#:  * 8-rank 12-layer service (dp2 x tp4, EP=8): 112 experts per rank and the
#:    weights are TP4-sharded -> gate_up (1536, 3584), down (3584, 768).
MODE_TABLE: dict[tuple[str, tuple[int, int]], tuple[int, int, int]] = {
    # Production layout (28 experts/rank, weights unsharded). The deployed
    # decode envelope is 16, where the vendor selector ALREADY returns 1162 --
    # the pin changes nothing on device there; it only pays from envelope 32
    # on, where the vendor picks the slower 1322/1642 tiles.
    ("up", (6144, 3584)): (1162, 32, 64),
    ("down", (3584, 3072)): (1162, 32, 64),
    # Sharded layout (112 experts/rank, weights TP4-sharded).
    ("up", (1536, 3584)): (1644, 64, 64),
    ("down", (3584, 768)): (1002, 0, 64),
}

_WHEEL_LOGGED = False
_CONFIG_SUPPORT: dict[int, bool] = {}
_CONFIG_UNSUPPORTED_LOGGED = False
_LOGGED_KEYS: set[tuple[str, int]] = set()


def reset_state() -> None:
    """Forget one-shot logs and launcher probes (tests)."""

    global _WHEEL_LOGGED, _CONFIG_UNSUPPORTED_LOGGED
    _WHEEL_LOGGED = False
    _CONFIG_UNSUPPORTED_LOGGED = False
    _CONFIG_SUPPORT.clear()
    _LOGGED_KEYS.clear()
    clear = getattr(_installed_deepgemm_version, "cache_clear", None)
    if clear is not None:
        clear()


def pin_enabled() -> bool:
    from vllm_hcu.platforms.envs import k3_moe_w4a8_masked_mode_pin_enabled

    return k3_moe_w4a8_masked_mode_pin_enabled()


@functools.lru_cache(maxsize=1)
def _installed_deepgemm_version() -> str:
    """Installed DeepGEMM distribution version, or ``""`` when unknown.

    Deliberately not overridable from the environment: a MODE pin must only
    ever be armed for a build that was actually measured.
    """

    try:
        return importlib.metadata.version("deepgemm")
    except Exception:
        return ""


def wheel_matches_measurement() -> bool:
    """True when the installed DeepGEMM build is the measured one."""

    global _WHEEL_LOGGED
    installed = _installed_deepgemm_version()
    if installed == MEASURED_DEEPGEMM_VERSION:
        return True
    if not _WHEEL_LOGGED:
        _WHEEL_LOGGED = True
        logger.warning(
            "HCU W4A8 masked MoE MODE pin is disabled: installed deepgemm "
            "wheel %r is not the measured %r (MODE ids are internal vendor "
            "constants); keeping the vendor selector",
            installed or "<unknown>",
            MEASURED_DEEPGEMM_VERSION,
        )
    return False


def supports_config(fn) -> bool:
    """True when ``fn`` advertises the vendor ``config`` keyword."""

    global _CONFIG_UNSUPPORTED_LOGGED
    key = id(fn)
    cached = _CONFIG_SUPPORT.get(key)
    if cached is not None:
        return cached
    try:
        accepts = "config" in inspect.signature(fn).parameters
    except (TypeError, ValueError) as exc:
        # A launcher without an inspectable signature cannot be checked; keep
        # the vendor selector and say so instead of silently no-op'ing.
        if not _CONFIG_UNSUPPORTED_LOGGED:
            _CONFIG_UNSUPPORTED_LOGGED = True
            logger.warning(
                "HCU W4A8 masked MoE MODE pin is disabled: cannot inspect %r "
                "for a 'config' parameter (%s); keeping the vendor selector",
                getattr(fn, "__name__", fn),
                exc,
            )
        _CONFIG_SUPPORT[key] = False
        return False
    _CONFIG_SUPPORT[key] = accepts
    if not accepts and not _CONFIG_UNSUPPORTED_LOGGED:
        _CONFIG_UNSUPPORTED_LOGGED = True
        logger.warning(
            "HCU W4A8 masked MoE MODE pin is disabled: %r has no 'config' "
            "parameter, so this wheel cannot take a pinned MODE",
            getattr(fn, "__name__", fn),
        )
    return accepts


def desired_mode(kind: str, expected_m: int, n: int, k: int) -> int | None:
    """Vendor MODE to pin for one masked GEMM call, or ``None`` for auto.

    ``None`` means "let the vendor selector decide" (feature disabled, not the
    measured wheel, or the shape/envelope is outside the measured table in
    :data:`MODE_TABLE`).
    """

    if not pin_enabled():
        return None
    if not wheel_matches_measurement():
        return None
    entry = MODE_TABLE.get((kind, (int(n), int(k))))
    if entry is None:
        return None
    mode, low, high = entry
    if expected_m < low or expected_m > high:
        return None
    return mode


def note_use(kind: str, mode: int, expected_m: int, n: int, k: int) -> None:
    """Log one INFO evidence line per (GEMM kind, envelope) on first use.

    Keyed by envelope as well as kind on purpose: graph capture and the
    profile run exercise several envelopes, and a single per-kind line would
    not prove that the decode envelope (where the win lives) was pinned.
    """

    key = (kind, int(expected_m))
    if key in _LOGGED_KEYS:
        return
    _LOGGED_KEYS.add(key)
    logger.info(
        "HCU W4A8 masked %s GEMM pinned to MODE=%d (n=%d k=%d expected_m=%d; "
        "deepgemm %s) -- launcher advertises 'config'; the pin is gated by "
        "wheel identity, not by a runtime probe",
        kind,
        mode,
        n,
        k,
        expected_m,
        _installed_deepgemm_version() or "<unknown>",
    )


__all__ = [
    "MEASURED_DEEPGEMM_VERSION",
    "MODE_TABLE",
    "desired_mode",
    "note_use",
    "pin_enabled",
    "reset_state",
    "supports_config",
    "wheel_matches_measurement",
]
