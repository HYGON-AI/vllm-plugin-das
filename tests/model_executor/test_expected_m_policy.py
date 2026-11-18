# SPDX-License-Identifier: Apache-2.0
"""CPU regressions: P1 masked-GEMM expected_m tightening policy."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.model_executor.layers.fused_moe.experts.expected_m_policy import (
    reset_telemetry,
    telemetry_snapshot,
    tighten_expected_m,
)


@pytest.fixture
def tightened(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", "1")
    reset_telemetry()
    yield
    monkeypatch.delenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", raising=False)
    reset_telemetry()


def _cpu(counts):
    return torch.tensor(counts, dtype=torch.int32)


def test_flag_off_returns_estimate_untouched(monkeypatch):
    # explicit kill switch: the upstream estimate passes through untouched
    monkeypatch.setenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", "0")
    assert (
        tighten_expected_m(96, expert_num_tokens_cpu=_cpu([128, 3]))
        == 96
    )


def test_default_off_without_env(monkeypatch):
    # Measured regression: enabling the tighten policy made the vendor
    # dispatch pick the slower MT64x128 masked GEMM (+3.4 ms/step), so the
    # default is OFF and the upstream estimate passes through untouched.
    monkeypatch.delenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", raising=False)
    assert (
        tighten_expected_m(
            96, expert_num_tokens_cpu=_cpu([37, 4]), max_tokens_per_expert=128
        )
        == 96
    )


def test_tightens_to_padded_peak(tightened):
    # peak 37 -> round_up 16 -> 48: above the actual peak, below estimate
    assert (
        tighten_expected_m(
            96, expert_num_tokens_cpu=_cpu([37, 4, 0, 2]), max_tokens_per_expert=128
        )
        == 48
    )


def test_never_below_actual_peak_rule(tightened):
    # imbalanced step: real peak exceeds the upstream estimate -> envelope
    # GROWS to the padded peak instead of silently shrinking below it
    counts = _cpu([0] * 380 + [210])
    out = tighten_expected_m(32, expert_num_tokens_cpu=counts, max_tokens_per_expert=256)
    assert out == 224 and out >= 210


def test_floor_and_workspace_cap(tightened):
    # empty routing: peak 0 -> floor 16
    assert tighten_expected_m(32, expert_num_tokens_cpu=_cpu([0, 0])) == 16
    # envelope can never escape the allocated workspace M — the cap wins
    # even over the 16 floor (indexing past max_num_tokens is corruption)
    assert (
        tighten_expected_m(16, expert_num_tokens_cpu=_cpu([9999]), max_tokens_per_expert=64)
        == 64
    )
    assert (
        tighten_expected_m(32, expert_num_tokens_cpu=_cpu([0, 0]), max_tokens_per_expert=8)
        == 8
    )


def test_gpu_fallback_and_missing_metadata(tightened):
    # LL path: only the device tensor exists -> same padded peak
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens_cpu=None,
            expert_num_tokens=torch.tensor([70, 5], dtype=torch.int32),
            max_tokens_per_expert=128,
        )
        == 80
    )
    # no metadata at all: leave the upstream estimate alone
    assert tighten_expected_m(64) == 64


def test_capture_context_refuses_device_sync(tightened):
    """night-20261118 attempt-7: the device fallback's ``.item()`` inside a
    CUDA-graph capture aborts with 'operation not permitted when stream is
    capturing'. With sync_ok=False and no cached peak the policy must
    return the upstream envelope WITHOUT touching the device tensor."""
    boom = SimpleNamespace(
        numel=lambda: 2,
        max=lambda: (_ for _ in ()).throw(
            AssertionError("device sync attempted during capture")
        ),
    )
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens_cpu=None,
            expert_num_tokens=boom,
            max_tokens_per_expert=128,
            sync_ok=False,
        )
        == 96
    )


def test_capture_context_reuses_seeded_peak(tightened):
    cache: dict = {}
    counts = _cpu([70, 5])
    # eager seed call: sync + record under the shape bucket
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens_cpu=None,
            expert_num_tokens=counts,
            max_tokens_per_expert=128,
            peak_cache=cache,
            shape_key=128,
        )
        == 80
    )
    assert cache[128] == 70
    # capture replay of the same shape bucket: seeded constant, no device read
    boom = SimpleNamespace(
        numel=lambda: 2,
        max=lambda: (_ for _ in ()).throw(
            AssertionError("device sync attempted during capture")
        ),
    )
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens_cpu=None,
            expert_num_tokens=boom,
            max_tokens_per_expert=128,
            sync_ok=False,
            peak_cache=cache,
            shape_key=128,
        )
        == 80
    )


def test_capture_seed_is_per_shape_bucket(tightened):
    """One module serves many capture buckets: a different bucket's peak
    must never leak into this bucket's baked constant, and a bucket with
    no warmup seed must keep the upstream envelope."""
    cache: dict = {}
    # bucket 128 warmed up with a hot peer (peak 70) ...
    tighten_expected_m(
        96, expert_num_tokens=_cpu([70, 5]), peak_cache=cache, shape_key=128
    )
    # ... bucket 64 warmed up with a cold peer (peak 30)
    tighten_expected_m(
        96, expert_num_tokens=_cpu([30, 2]), peak_cache=cache, shape_key=64
    )
    assert cache == {128: 70, 64: 30}
    # capture of bucket 64 bakes ITS OWN peak, not bucket 128's
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens=_cpu([0, 0]),
            sync_ok=False,
            peak_cache=cache,
            shape_key=64,
        )
        == 32
    )
    # a bucket that was never warmed up keeps the conservative envelope
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens=_cpu([0, 0]),
            sync_ok=False,
            peak_cache=cache,
            shape_key=8,
        )
        == 96
    )


def test_capture_seed_is_running_max_within_a_bucket(tightened):
    cache: dict = {}
    tighten_expected_m(
        96, expert_num_tokens=_cpu([70, 5]), peak_cache=cache, shape_key=128
    )
    # a later smaller batch must not shrink the bucket's baked seed
    tighten_expected_m(
        96, expert_num_tokens=_cpu([40, 1]), peak_cache=cache, shape_key=128
    )
    assert cache[128] == 70
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens=_cpu([0, 0]),
            sync_ok=False,
            peak_cache=cache,
            shape_key=128,
        )
        == 80
    )


# ---------------------------------------------------------------------------
# v1.1: host-side telemetry counters (VLLM_HCU_K3_MOE_TIGHTEN_TELEMETRY)


def test_telemetry_counts_paths(tightened):
    # passthrough: no metadata -> untouched envelope
    assert tighten_expected_m(64) == 64
    # capture without a seed -> noseed fallback
    boom = SimpleNamespace(numel=lambda: 2, max=lambda: 0)
    assert (
        tighten_expected_m(96, expert_num_tokens=boom, sync_ok=False) == 96
    )
    # seeded capture then synced eager path (same shape bucket)
    cache: dict = {}
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens=_cpu([70, 5]),
            peak_cache=cache,
            shape_key=64,
        )
        == 80
    )
    assert (
        tighten_expected_m(
            96,
            expert_num_tokens=SimpleNamespace(numel=lambda: 2, max=lambda: 0),
            sync_ok=False,
            peak_cache=cache,
            shape_key=64,
        )
        == 80
    )
    snap = telemetry_snapshot()
    assert snap["passthrough"] == 1
    assert snap["capture_noseed"] == 1
    assert snap["tightened"] == 1
    assert snap["capture_seed"] == 1
    assert snap["calls"] == 4
    assert snap["max_peak"] == 70 and snap["last_envelope"] == 80


def test_telemetry_reset_and_snapshot_isolation(tightened):
    tighten_expected_m(64)
    reset_telemetry()
    snap = telemetry_snapshot()
    assert snap["calls"] == 0
    # the snapshot is a copy: mutating it must not corrupt the counters
    snap["calls"] = 999
    assert telemetry_snapshot()["calls"] == 0


def test_digest_is_default_on_and_bounded(monkeypatch, caplog):
    """A plain serve run must print the tighten digest without any env var."""

    import logging

    from vllm_hcu.model_executor.layers.fused_moe.experts import (
        expected_m_policy as policy,
    )

    monkeypatch.delenv("VLLM_HCU_K3_MOE_TIGHTEN_TELEMETRY", raising=False)
    monkeypatch.setenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", "1")
    assert policy._logger.name.startswith("vllm."), (
        "evidence must use a serve-visible vllm.* logger (a plain "
        "logging.getLogger(__name__) record is dropped by vLLM's dictConfig)"
    )
    reset_telemetry()
    try:
        with caplog.at_level(logging.INFO, logger=policy._logger.name):
            for _ in range(64):
                tighten_expected_m(64)
        digests = [
            record for record in caplog.records
            if "tighten digest" in record.getMessage()
        ]
        # exactly one digest: no digest before the first window, one at 64
        assert len(digests) == 1
        assert "'calls': 64" in digests[0].getMessage()
        assert digests[0].name.startswith("vllm.")
    finally:
        reset_telemetry()
