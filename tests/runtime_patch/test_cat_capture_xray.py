# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the capture-time torch.cat X-ray probe.

GPU capture smoke (a real ``torch.cuda.graph`` NEG/POS pair per the
cudagraph-capture-safety checklist item 13) is deliberately deferred to
the first instrumented service start: the probe's whole surface is
capture-gated, so these tests simulate capture by stubbing
``torch.cuda.is_current_stream_capturing`` and exercise the wrapper's
logging, dedup, kill-switch, and pass-through contracts on CPU tensors.
"""

from __future__ import annotations

import logging
from types import ModuleType

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_cat_xray as xray


@pytest.fixture(autouse=True)
def _reset_probe_state():
    xray.reset_state()
    yield
    xray.reset_state()


def _capturing(monkeypatch, enabled: bool):
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: enabled
    )


def _cat_xray_records(caplog):
    return [r for r in caplog.records if "CAT-XRAY" in r.getMessage()]


def _signature_records(caplog):
    return [r for r in caplog.records if "CAT-XRAY sig" in r.getMessage()]


def _fake_torch_module():
    """A module named 'torch' whose cat records dispatch facts."""
    module = ModuleType("torch")
    module.zeros = torch.zeros
    calls: list[tuple[int, int, bool]] = []

    def fake_cat(tensors, dim=0, *, out=None):
        calls.append((len(tensors), dim, out is not None))
        joined = torch.cat(tensors, dim=dim)
        if out is not None:
            return out.copy_(joined)
        return joined

    module.cat = fake_cat
    return module, calls


def _apply():
    module, calls = _fake_torch_module()
    assert xray.apply_to_module(module) is True
    # house contract: idempotent reapplication must be a no-op
    assert xray.apply_to_module(module) is False
    return module, calls


def test_wrapper_installed_and_passthrough_eager(monkeypatch):
    module, calls = _apply()
    a = torch.zeros(2, 3)
    b = torch.ones(2, 5)
    joined = module.cat([a, b], dim=-1)
    assert joined.shape == (2, 8)
    assert joined[:, :3].sum() == 0 and joined[:, 3:].sum() == 10
    assert calls == [(2, -1, False)]


def test_positional_dim_and_out_forms_pass_through(monkeypatch):
    module, calls = _apply()
    a = torch.zeros(3, 2)
    b = torch.ones(3, 4)
    joined = module.cat((a, b), -1)  # positional dim, tuple input
    out = torch.empty(3, 6)
    module.cat([a, b], 1, out=out)  # positional dim plus out kwarg
    assert joined.shape == (3, 6)
    assert calls == [(2, -1, False), (2, 1, True)]


def test_capture_mode_logs_signature_and_dedups(monkeypatch, caplog):
    module, _ = _apply()
    monkeypatch.setenv(xray._ENV, "1")
    _capturing(monkeypatch, True)
    a = torch.zeros(4, 8)
    b = torch.ones(4, 2)
    with caplog.at_level(logging.WARNING, logger=xray._logger.name):
        for _ in range(2):  # same statement: identical line-level stack key
            module.cat([a, b], dim=-1)
    records = _cat_xray_records(caplog)
    assert len(records) == 1
    message = records[0].getMessage()
    assert "sig 1/24" in message
    assert "dim=-1" in message
    assert "in0(4, 8):float32:C" in message
    assert "out(4, 10)" not in message  # fresh-allocation call: no out=
    # The stack head records the nearest vllm/lightop frames; this CPU test
    # runs outside the vllm tree, so the wrapper frame is the attribution
    # anchor here (a real capture adds the model-path frames above it).
    assert "stack:" in message


def test_out_shape_and_distinct_signature_get_own_records(monkeypatch, caplog):
    module, _ = _apply()
    _capturing(monkeypatch, True)
    a = torch.zeros(2, 8)
    b = torch.ones(2, 2)
    out = torch.empty(2, 10)
    with caplog.at_level(logging.WARNING, logger=xray._logger.name):
        module.cat([a, b], dim=-1)  # fresh allocation
        module.cat([a, b], dim=-1, out=out)  # staging write
    records = _cat_xray_records(caplog)
    assert len(records) == 2
    assert "out(2, 10)" in records[1].getMessage()


def test_kill_switch_disables_logging_but_not_dispatch(monkeypatch, caplog):
    module, calls = _apply()
    monkeypatch.setenv(xray._ENV, "0")
    _capturing(monkeypatch, True)
    a = torch.zeros(2, 3)
    b = torch.ones(2, 4)
    with caplog.at_level(logging.WARNING, logger=xray._logger.name):
        joined = module.cat([a, b], dim=-1)
    assert joined.shape == (2, 7)
    assert calls == [(2, -1, False)]  # original still invoked
    assert not _cat_xray_records(caplog)


def test_signature_cap_bounds_log_volume(monkeypatch, caplog):
    module, _ = _apply()
    monkeypatch.setattr(xray, "_MAX_SIGNATURES", 2)
    _capturing(monkeypatch, True)
    with caplog.at_level(logging.WARNING, logger=xray._logger.name):
        for rows in (2, 3, 4, 5):
            module.cat(
                [torch.zeros(rows, 8), torch.ones(rows, 2)], dim=-1
            )
    records = _signature_records(caplog)
    assert len(records) == 2
    assert "sig 2/2" in records[-1].getMessage()


def test_probe_auto_disarms_after_signature_budget(monkeypatch, caplog):
    """Deploy hygiene: the probe must stop paying wrapper cost by itself.

    Once the signature budget is exhausted the wrapper logs one summary
    line and becomes a permanent pass-through — no operator action.
    """
    module, calls = _apply()
    monkeypatch.setattr(xray, "_MAX_SIGNATURES", 2)
    _capturing(monkeypatch, True)
    with caplog.at_level(logging.WARNING, logger=xray._logger.name):
        for rows in (2, 3, 4):
            module.cat([torch.zeros(rows, 8), torch.ones(rows, 2)], dim=-1)
    assert xray._enabled() is False
    assert any(
        "disarmed" in r.getMessage() for r in _cat_xray_records(caplog)
    )
    # dispatch keeps working, and no further signature lines are emitted
    before = len(_signature_records(caplog))
    module.cat([torch.zeros(6, 8), torch.ones(6, 2)], dim=-1)
    assert len(_signature_records(caplog)) == before
    assert len(calls) == 4
    # reset re-arms the probe for a fresh capture run
    xray.reset_state()
    assert xray._enabled() is True


def test_capturing_query_failure_cannot_break_dispatch(monkeypatch):
    module, calls = _apply()

    def _boom():
        raise RuntimeError("cuda not initialized")

    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", _boom
    )
    a = torch.zeros(2, 3)
    b = torch.ones(2, 2)
    joined = module.cat([a, b], dim=-1)
    assert joined.shape == (2, 5)
    assert calls == [(2, -1, False)]


def test_missing_cat_target_refuses_patch():
    module = ModuleType("torch")
    from vllm_hcu.patch.worker.op_opt._common import PatchCompatibilityError

    with pytest.raises(PatchCompatibilityError):
        xray.apply_to_module(module)


def test_real_torch_roundtrip_and_restore(monkeypatch):
    original = torch.cat
    try:
        assert xray.apply_to_module(torch) is True
        assert torch.cat is not original
        assert torch.cat([torch.zeros(2, 3), torch.ones(2, 4)], dim=-1).shape == (
            2,
            7,
        )
        assert torch.cat([torch.zeros(3), torch.ones(4)]).shape[0] == 7
    finally:
        torch.cat = original
        if getattr(torch, xray._MARKER, False):
            delattr(torch, xray._MARKER)
    assert torch.cat is original
    xray.reset_state()
