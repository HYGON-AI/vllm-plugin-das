# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Masked-GEMM ``expected_m`` envelope policy for the K3 MoE experts.

``expected_m`` is the host-side launch envelope handed to the proprietary
DeepGEMM/LightOp masked kernels alongside the device-side ``masked_m``
per-expert row counts. Upstream derives it from an even-load-balancing
assumption; real decode traffic is hot-expert skewed, so the envelope (and
the kernel duration, which traces show scales with it) is routinely several
times the true peak.

Iron rule: the tightened envelope never sits below the per-expert peak
OBSERVED for the call it serves (eager: this call's exact ``max``;
capture: the running max recorded for the cache slot that call site
supplies). Rows beyond
``masked_m`` are never consumed downstream (beta=0 / skip-zero contract,
see ``docs/vendor_deepgemm_masked_expected_m.md``), so shrinking the
envelope removes only dead compute. The residual case — production
routing skew exceeds what the shape's warmup batch showed — is bounded
by the same vendor contract (``expected_m`` may only bound
scheduling/launch, never clamp ``masked_m`` reads); should a wheel
violate that, the kill switch below restores the upstream envelope.

This module imports nothing from vLLM or torch so unit tests and the shim
tree can exercise the policy without the fused-MoE dependency closure.

Anchoring witness (deployed base vllm 0.28.1+das.77acaf6, container
lwc-kimik31-test, source read 2026-11-18): the DeepEP-LL receiver
(vllm ``.../moe/prepare_finalize/deepep_ll.py::_receiver``) hardcodes
``expert_num_tokens_cpu=None`` when it builds ``ExpertTokensMetadata``,
and ``deep_ep.Buffer.low_latency_dispatch`` returns
``(recv_x, packed_recv_count, handle, EventOverlap, hook)`` — the fourth
element is an event object, not per-expert host counts. So on the LL path
this policy's device-count fallback is THE data path: per-expert counts
only ever exist as a device tensor, the eager path pays one host sync per
call to read the true peak, and a graph capture must reuse the seed from
those synced calls (baked-constant capture legality: no host sync may run
inside a capture -- night-20261118 attempt-7 aborted exactly that way).

Coverage witness: every masked-GEMM kernel invocation in
``batched_deep_gemm_moe.py::apply`` (fp8 ``w8a8``, channel ``w4a8``, and
the SiTU specialization alike) consumes the single ``expected_m`` value
this policy tightens — there is exactly one choke point, so tightening
this value covers all quant variants by construction.
"""

from __future__ import annotations

import logging

ALIGNMENT = 16
_FLOOR = 16

# The "vllm." prefix keeps the digest visible in a serve log: vLLM's
# dictConfig only attaches its handler to the vllm logger, so a plain
# logging.getLogger(__name__) record is silently dropped.
_logger = logging.getLogger("vllm.hcu.k3_moe_tighten")

_TELEMETRY_LOG_EVERY = 4096
# One early digest keeps a short serve/bench run self-describing: the first
# decode steps are enough to show whether tightening engaged, while the
# periodic line covers long runs without flooding the log.
_TELEMETRY_LOG_FIRST = 64

# Host-side counters (pure observability): touched only from the host code
# that already computes the envelope decision, never from device streams.
# Keys: calls, tightened (synced eager path), capture_seed (capture hit on
# a previously synced peak), capture_noseed (capture fell back to the
# upstream envelope), passthrough (no counts available), max_peak /
# last_envelope (last computed values).
_telemetry: dict = {
    "calls": 0,
    "tightened": 0,
    "capture_seed": 0,
    "capture_noseed": 0,
    "passthrough": 0,
    "max_peak": 0,
    "last_envelope": 0,
}


def reset_telemetry() -> None:
    """Zero the counters (test isolation helper; also usable per-benchmark)."""

    for key in _telemetry:
        _telemetry[key] = 0


def telemetry_snapshot() -> dict:
    """Return a copy of the current counters."""

    return dict(_telemetry)


def _record(mode: str, peak: int, envelope: int) -> None:
    from vllm_hcu.platforms.envs import k3_moe_tighten_telemetry_enabled

    _telemetry["calls"] += 1
    _telemetry[mode] += 1
    if peak > _telemetry["max_peak"]:
        _telemetry["max_peak"] = peak
    _telemetry["last_envelope"] = envelope
    if (
        _telemetry["calls"] == _TELEMETRY_LOG_FIRST
        or _telemetry["calls"] % _TELEMETRY_LOG_EVERY == 0
    ) and k3_moe_tighten_telemetry_enabled():
        _logger.info(
            "HCU K3 MoE expected_m tighten digest: %s", telemetry_snapshot()
        )


def tighten_expected_m(
    expected_m: int,
    expert_num_tokens_cpu=None,
    expert_num_tokens=None,
    max_tokens_per_expert: int = 0,
    sync_ok: bool = True,
    peak_cache: dict | None = None,
    shape_key=None,
) -> int:
    """Return the tightened launch envelope (default-OFF policy).

    Default OFF since the 2026-11-18 controlled A/B on nmz22: tightening
    made the vendor dispatch pick the slower ``MT64x128`` masked GEMM
    (+3.4 ms/step at bs16 decode), so the upstream estimate passes through
    unless ``VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M=1`` is set explicitly.

    ``expert_num_tokens_cpu`` is preferred: a host tensor costs nothing.
    The device-tensor fallback performs one host sync and exists for the
    DeepEP-LL path whose metadata never lands on the CPU. With the flag
    set to ``0`` (default) or no counts available, the upstream
    estimate is returned untouched.

    ``sync_ok=False`` marks a CUDA-graph capture context: a device-count
    ``.item()`` sync there is illegal (HIP aborts the capture with
    "operation not permitted when stream is capturing"), so the envelope
    falls back to the ``peak_cache`` slot the CALL SITE identifies via
    ``shape_key``, or to the untouched upstream envelope when that slot
    was never warmed. The slot holds a running maximum of synced eager
    observations, so a later smaller batch can never shrink the seed and
    a capture can never bake a value below a peak already observed in
    that slot.

    ``shape_key`` is the call site's bucket id; this policy only stores
    and looks it up. On the deployed 0.28.1 K3 MoE site the key is the
    module's fixed workspace capacity (``max_num_tokens``), which is
    constant per module, so today the cache degenerates to one
    running-max slot per module: monotone-safe (the seed covers every
    shape's observed peak, so no capture under-covers) but conservative
    (a large-batch peak also warms small-batch captures). The observed
    effect is tracked in the B0c trace comparison. A site whose key does
    vary per graph bucket gets real per-shape isolation from the same
    API.

    This bakes a constant at capture, which is exactly what a graph
    captures; the pre-P1 behavior is the conservative fallback.
    """
    from vllm_hcu.platforms.envs import k3_moe_tighten_expected_m_enabled

    if not k3_moe_tighten_expected_m_enabled():
        return expected_m
    counts = expert_num_tokens_cpu
    if counts is None:
        counts = expert_num_tokens
    if counts is None or counts.numel() == 0:
        _record("passthrough", 0, expected_m)
        return expected_m
    if not sync_ok:
        cached = None
        if peak_cache is not None and shape_key is not None:
            cached = peak_cache.get(shape_key)
        if cached is None:
            _record("capture_noseed", 0, expected_m)
            return expected_m
        actual_peak = int(cached)
        mode = "capture_seed"
    else:
        actual_peak = int(counts.max().item())
        if peak_cache is not None and shape_key is not None:
            previous = peak_cache.get(shape_key)
            peak_cache[shape_key] = (
                actual_peak
                if previous is None
                else max(int(previous), actual_peak)
            )
        mode = "tightened"
    # round_up(peak, 16) >= peak by construction: the iron rule holds even
    # when imbalance pushes the real peak ABOVE today's estimate — the
    # envelope then grows, never silently shrinks.
    tightened = ((actual_peak + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
    tightened = max(tightened, _FLOOR)
    if max_tokens_per_expert > 0:
        tightened = min(tightened, int(max_tokens_per_expert))
    _record(mode, actual_peak, tightened)
    return tightened


__all__ = [
    "ALIGNMENT",
    "reset_telemetry",
    "telemetry_snapshot",
    "tighten_expected_m",
]
