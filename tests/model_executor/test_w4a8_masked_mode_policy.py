# SPDX-License-Identifier: Apache-2.0
"""CPU regressions: pinned vendor MODE policy for the W4A8 masked MoE GEMMs.

No GPU is touched here: the policy is a host-side decision table plus static
gates (env flag, installed wheel identity, launcher signature), and the
call-site wrapper is exercised with fake launchers. Kernel-level numbers
behind the pin live in ``docs/vendor_deepgemm_w4a8_masked_mode.md``.
"""

from __future__ import annotations

import logging

import pytest

from vllm_hcu.model_executor.layers.fused_moe.experts import (
    w4a8_masked_mode_policy as policy,
)

# Layout A: 32-rank production (EP=32, weights not tensor-sharded).
PROD_UP = (6144, 3584)
PROD_DOWN = (3584, 3072)
# Layout B: 8-rank 12-layer service (EP=8, weights TP4-sharded).
SHARDED_UP = (1536, 3584)
SHARDED_DOWN = (3584, 768)


class _CaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    # the feature is opt-in: the decision-table tests arm it explicitly
    monkeypatch.setenv("VLLM_HCU_K3_MOE_W4A8_MODE_PIN", "1")
    policy.reset_state()
    yield
    policy.reset_state()


@pytest.fixture
def captured():
    handler = _CaptureHandler()
    logger = logging.getLogger("vllm.hcu.k3_moe_mode")
    logger.addHandler(handler)
    level = logger.level
    logger.setLevel(logging.INFO)
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(level)


@pytest.fixture
def measured_wheel(monkeypatch):
    monkeypatch.setattr(
        policy,
        "_installed_deepgemm_version",
        lambda: policy.MEASURED_DEEPGEMM_VERSION,
    )


# --- decision table --------------------------------------------------------


def test_production_layout_pinned_only_where_the_vendor_pick_differs(
    measured_wheel,
):
    # envelope 16: the vendor already returns 1162, so no pin (device no-op)
    assert policy.desired_mode("up", 16, *PROD_UP) is None
    assert policy.desired_mode("down", 16, *PROD_DOWN) is None
    # envelopes 32/64: vendor picks 1322/1642, pin buys 5-27 %
    for expected_m in (32, 64):
        assert policy.desired_mode("up", expected_m, *PROD_UP) == 1162
        assert policy.desired_mode("down", expected_m, *PROD_DOWN) == 1162


def test_production_layout_stops_above_the_measured_envelope(measured_wheel):
    for expected_m in (65, 128, 1024):
        assert policy.desired_mode("up", expected_m, *PROD_UP) is None
        assert policy.desired_mode("down", expected_m, *PROD_DOWN) is None


def test_sharded_layout_keeps_the_measured_windows(measured_wheel):
    # down: the vendor pick is slower at the deployed envelope too (1162 -> 1002)
    for expected_m in (1, 16, 64):
        assert (
            policy.desired_mode("down", expected_m, *SHARDED_DOWN) == 1002
        )
    assert policy.desired_mode("down", 65, *SHARDED_DOWN) is None
    # gate_up: only the measured wide envelope (vendor picks 1642 there)
    for expected_m in (1, 16, 32):
        assert policy.desired_mode("up", expected_m, *SHARDED_UP) is None
    assert policy.desired_mode("up", 64, *SHARDED_UP) == 1644
    assert policy.desired_mode("up", 128, *SHARDED_UP) is None


def test_unmeasured_shapes_keep_the_vendor_selector(measured_wheel):
    # TP8 / other shard factors and neighbouring widths must not match.
    assert policy.desired_mode("down", 16, 3584, 384) is None
    assert policy.desired_mode("up", 64, 3072, 3584) is None
    assert policy.desired_mode("up", 64, 1024, 3584) is None
    assert policy.desired_mode("down", 16, 3584, 1536) is None
    # an unknown kind never pins
    assert policy.desired_mode("gate", 16, *PROD_UP) is None


def test_default_is_off(monkeypatch, measured_wheel):
    """The pin is opt-in; the operator enables it for a production A/B."""

    monkeypatch.delenv("VLLM_HCU_K3_MOE_W4A8_MODE_PIN", raising=False)
    assert policy.desired_mode("up", 32, *PROD_UP) is None
    assert policy.desired_mode("down", 32, *PROD_DOWN) is None
    assert policy.desired_mode("down", 16, *SHARDED_DOWN) is None


def test_flag_off_restores_vendor_selector(monkeypatch, measured_wheel):
    monkeypatch.setenv("VLLM_HCU_K3_MOE_W4A8_MODE_PIN", "0")
    assert policy.desired_mode("up", 16, *PROD_UP) is None
    assert policy.desired_mode("down", 16, *PROD_DOWN) is None


def test_flag_values_follow_the_boolean_convention(measured_wheel):
    """Only 1/true arm the pin; every other value is an opt-out."""

    import os

    for value in ("0", "false", "off", "vendor"):
        os.environ["VLLM_HCU_K3_MOE_W4A8_MODE_PIN"] = value
        try:
            assert policy.desired_mode("down", 32, *PROD_DOWN) is None
        finally:
            del os.environ["VLLM_HCU_K3_MOE_W4A8_MODE_PIN"]
    for value in ("1", "true"):
        os.environ["VLLM_HCU_K3_MOE_W4A8_MODE_PIN"] = value
        try:
            assert policy.desired_mode("down", 32, *PROD_DOWN) == 1162
        finally:
            del os.environ["VLLM_HCU_K3_MOE_W4A8_MODE_PIN"]


# --- static gates ----------------------------------------------------------


def test_foreign_wheel_disables_the_pin_with_one_warning(monkeypatch, captured):
    monkeypatch.setattr(policy, "_installed_deepgemm_version", lambda: "9.9.9+other")
    assert policy.desired_mode("down", 16, *PROD_DOWN) is None
    assert policy.desired_mode("up", 64, *PROD_UP) is None
    warnings = [r for r in captured if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "not the measured" in warnings[0].getMessage()


def test_missing_wheel_metadata_disables_the_pin(monkeypatch, captured):
    monkeypatch.setattr(policy, "_installed_deepgemm_version", lambda: "")
    assert policy.desired_mode("down", 16, *PROD_DOWN) is None
    assert len([r for r in captured if r.levelno == logging.WARNING]) == 1


def test_wheel_version_is_not_environment_overridable(monkeypatch):
    """A MODE pin must only arm for an actually measured build."""

    monkeypatch.setenv(
        "VLLM_HCU_DEEPGEMM_VERSION", policy.MEASURED_DEEPGEMM_VERSION
    )
    policy.reset_state()
    import importlib.metadata

    try:
        expected = importlib.metadata.version("deepgemm")
    except Exception:
        expected = ""
    assert policy._installed_deepgemm_version() == expected


def test_measured_wheel_launcher_really_advertises_config():
    """Pins the assumption behind the whole policy on the measured wheel."""

    deepgemm = pytest.importorskip("deepgemm")
    launcher = deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc
    assert policy.supports_config(launcher) is True


def test_supports_config_detects_older_launchers(captured):
    def old_launcher(a, b, d, masked_m, expected_m):  # pragma: no cover
        return d

    def new_launcher(a, b, d, masked_m, expected_m, config=None):  # pragma: no cover
        return d

    assert policy.supports_config(new_launcher) is True
    assert policy.supports_config(old_launcher) is False
    assert policy.supports_config(old_launcher) is False  # cached, one warning
    warnings = [r for r in captured if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "no 'config' parameter" in warnings[0].getMessage()


def test_supports_config_logs_uninspectable_launchers(captured):
    class Opaque:
        @property
        def __signature__(self):
            raise ValueError("signature not available")

    assert policy.supports_config(Opaque()) is False
    warnings = [r for r in captured if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "cannot inspect" in warnings[0].getMessage()


def test_evidence_log_is_one_line_per_kind_and_envelope(captured, measured_wheel):
    policy.note_use("down", 1162, 16, *PROD_DOWN)
    policy.note_use("down", 1162, 16, *PROD_DOWN)
    policy.note_use("up", 1162, 64, *PROD_UP)
    infos = [r for r in captured if r.levelno == logging.INFO]
    assert len(infos) == 2
    assert "pinned to MODE=1162" in infos[0].getMessage()
    assert "expected_m=16" in infos[0].getMessage()
    assert policy.MEASURED_DEEPGEMM_VERSION in infos[0].getMessage()
    # a new capture envelope gets its own line, so the decode envelope is
    # provable from a serve log
    policy.note_use("down", 1162, 32, *PROD_DOWN)
    assert len([r for r in captured if r.levelno == logging.INFO]) == 3


# --- call-site wrapper -----------------------------------------------------


class _FakeGeometry:
    def __init__(self, n: int, k: int) -> None:
        import torch

        self.a = (torch.zeros(2, 16, k, dtype=torch.int8), None)
        self.b = (torch.zeros(2, n, 1, dtype=torch.int8), None)
        self.d = torch.zeros(2, 16, n, dtype=torch.bfloat16)
        self.masked_m = torch.zeros(2, dtype=torch.int32)


@pytest.fixture
def wrapper():
    pytest.importorskip("torch")
    from vllm_hcu.model_executor.layers.fused_moe.experts import (
        batched_deep_gemm_moe as bdg,
    )

    return bdg


def test_wrapper_pins_with_keyword_config(wrapper, measured_wheel):
    calls: list[dict | None] = []

    def fake(a, b, d, masked_m, expected_m, config=None):
        calls.append(config)
        return d

    geom = _FakeGeometry(*PROD_DOWN)
    wrapper._call_w4a8_masked_hipc(
        fake, "down", geom.a, geom.b, geom.d, geom.masked_m, 32
    )
    wrapper._call_w4a8_masked_hipc(
        fake, "down", geom.a, geom.b, geom.d, geom.masked_m, 64
    )
    assert calls == [{"MODE": 1162}, {"MODE": 1162}]


def test_wrapper_does_not_probe_or_swallow_when_already_desired(
    wrapper, measured_wheel
):
    """The pinned call is plain: no capture check, no try/except."""

    calls: list[dict | None] = []

    def fake(a, b, d, masked_m, expected_m, config=None):
        calls.append(config)
        return d

    geom = _FakeGeometry(*PROD_UP)
    wrapper._call_w4a8_masked_hipc(
        fake, "up", geom.a, geom.b, geom.d, geom.masked_m, 64
    )
    assert calls == [{"MODE": 1162}]


def test_wrapper_surfaces_launcher_errors_instead_of_falling_back(
    wrapper, measured_wheel
):
    def fake(a, b, d, masked_m, expected_m, config=None):
        raise RuntimeError("real launch failure")

    geom = _FakeGeometry(*PROD_DOWN)
    with pytest.raises(RuntimeError, match="real launch failure"):
        wrapper._call_w4a8_masked_hipc(
            fake, "down", geom.a, geom.b, geom.d, geom.masked_m, 16
        )


def test_wrapper_uses_vendor_selector_without_config_support(
    wrapper, measured_wheel, captured
):
    calls: list[dict | None] = []

    def old_launcher(a, b, d, masked_m, expected_m):  # pragma: no cover
        calls.append(None)
        return d

    geom = _FakeGeometry(*PROD_DOWN)
    wrapper._call_w4a8_masked_hipc(
        old_launcher, "down", geom.a, geom.b, geom.d, geom.masked_m, 32
    )
    assert calls == [None]
    warnings = [r for r in captured if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "no 'config' parameter" in warnings[0].getMessage()


def test_wrapper_with_foreign_wheel_uses_vendor_selector(
    wrapper, monkeypatch, captured
):
    monkeypatch.setattr(policy, "_installed_deepgemm_version", lambda: "0.0.0+other")
    calls: list[dict | None] = []

    def fake(a, b, d, masked_m, expected_m, config=None):
        calls.append(config)
        return d

    geom = _FakeGeometry(*PROD_DOWN)
    wrapper._call_w4a8_masked_hipc(
        fake, "down", geom.a, geom.b, geom.d, geom.masked_m, 16
    )
    assert calls == [None]
