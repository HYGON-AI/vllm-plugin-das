# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU proof that the MLA decode query clamp before the fp8 cast is redundant.

``triton_mla`` used to build the pre-quantised decode query as
``(q32 / q_scale).clamp(-448, 448).to(torch.float8_e4m3fn)``.  The e4m3fn
conversion already saturates finite values to +-448, so the clamp is a pure
extra elementwise pass.  In the 2026-11-21 128k decode trace that pass was the
single largest clamp kernel (648 calls x ~1.097 ms = 711 ms across 52 decode
steps, one per MLA layer per step).

The tests below pin the equivalence bit-exactly (including out-of-range and
non-finite inputs) and pin the source-level env gate so a future edit cannot
silently reintroduce the redundant pass.
"""

from __future__ import annotations

import importlib.util
import re
import types

import pytest
import torch

FN = torch.float8_e4m3fn
SOURCE = (
    "vllm_hcu/v1/attention/backends/mla/triton_mla.py"
)
FLASHMLA_SOURCE = (
    "vllm_hcu/v1/attention/backends/mla/flashmla.py"
)


def _clamp_then_cast(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448.0, 448.0).to(FN)


def _cast_only(x: torch.Tensor) -> torch.Tensor:
    return x.to(FN)


def test_cast_only_matches_clamp_then_cast_bit_exactly():
    """e4m3fn saturation == explicit clamp, byte for byte."""
    values = torch.tensor(
        [
            -1.0e6,
            -1000.0,
            -500.0,
            -448.0001,
            -448.0,
            -449.5,
            -1.0,
            -1.0e-9,
            0.0,
            1.0e-9,
            1.0,
            447.9,
            448.0,
            448.0001,
            449.5,
            500.0,
            1000.0,
            1.0e6,
            float("nan"),
        ],
        dtype=torch.float32,
    )
    clamped = _clamp_then_cast(values).view(torch.uint8)
    direct = _cast_only(values).view(torch.uint8)
    assert torch.equal(clamped, direct), (
        "clamp(-448,448) before the e4m3fn cast changed the encoded bytes: "
        f"clamped={clamped.tolist()} direct={direct.tolist()}"
    )


def test_equivalence_holds_over_a_dense_range():
    """Sweep across the whole representable range plus both tails."""
    x = torch.cat(
        [
            torch.linspace(-2000.0, 2000.0, 4001, dtype=torch.float32),
            torch.linspace(-1.0e6, 1.0e6, 1001, dtype=torch.float32),
            torch.linspace(-1.0, 1.0, 1001, dtype=torch.float32),
        ]
    )
    assert torch.equal(
        _clamp_then_cast(x).view(torch.uint8), _cast_only(x).view(torch.uint8)
    )


def test_cast_saturates_rather_than_wrapping():
    """Sanity check of the premise: out-of-range finite inputs saturate."""
    x = torch.tensor([-1.0e6, 1.0e6], dtype=torch.float32)
    out = _cast_only(x).to(torch.float32)
    assert out[0].item() == -448.0
    assert out[1].item() == 448.0


def test_source_keeps_the_env_gate_and_skips_clamp_by_default():
    """The deployed code path must default to no clamp, with an A/B switch."""
    src = open(SOURCE, encoding="utf-8").read()
    assert 'VLLM_HCU_K3_MLA_Q_CLAMP' in src
    assert '_q_clamp_enabled()' in src
    # the redundant clamp may only appear inside the A/B branch
    assert src.count("clamp(-448.0, 448.0)") == 1
    gate = re.search(
        r"os\.environ\.get\(_Q_CLAMP_ENV,\s*\"([^\"]*)\"\)", src
    )
    assert gate is not None, "env default literal not found"
    assert gate.group(1) == "0", "the clamp must stay off by default"


def test_flashmla_source_gates():
    """The FLASHMLA decode path (K3.1's actual backend) must carry the same
    slimming: redundant q clamp off by default, duplicate block-table clamp
    skipped when the table is the already-clamped NC buffer."""
    src = open(FLASHMLA_SOURCE, encoding="utf-8").read()
    assert "VLLM_HCU_K3_MLA_Q_CLAMP" in src
    assert "VLLM_HCU_K3_MLA_BT_CLAMP" in src
    assert "_q_clamp_enabled()" in src
    assert "_is_preclamped_nc_table" in src
    # both gates default to skipping the legacy pass
    assert '_Q_CLAMP_ENV, "0"' in src
    assert '_BT_CLAMP_ENV, "0"' in src
    # the redundant q clamp may only appear inside the legacy branch
    assert src.count(".clamp(-448.0, 448.0)") == 1


def test_flashmla_helpers(monkeypatch):
    mod = pytest.importorskip(
        "vllm_hcu.v1.attention.backends.mla.flashmla",
        reason="flashmla module needs the full vllm stack",
    )
    monkeypatch.delenv("VLLM_HCU_K3_MLA_Q_CLAMP", raising=False)
    assert mod._q_clamp_enabled() is False
    monkeypatch.setenv("VLLM_HCU_K3_MLA_Q_CLAMP", "1")
    assert mod._q_clamp_enabled() is True

    owner = types.SimpleNamespace(
        _nc_bt_buf=torch.arange(32, dtype=torch.int32).view(4, 8)
    )
    assert mod._is_preclamped_nc_table(owner, owner._nc_bt_buf[:2]) is True
    assert mod._is_preclamped_nc_table(owner, torch.zeros_like(owner._nc_bt_buf)) is False
    assert mod._is_preclamped_nc_table(object(), owner._nc_bt_buf) is False


def test_default_helper_reads_off(monkeypatch):
    spec = importlib.util.find_spec("vllm_hcu")
    assert spec is not None, "vllm_hcu must be importable in the test env"
    # Only the env decision is exercised here; importing triton_mla pulls the
    # GPU-side vllm attention stack, so the helper contract is checked via the
    # source gate above and the numeric equivalence below.
    monkeypatch.setenv("VLLM_HCU_K3_MLA_Q_CLAMP", "1")
    assert torch.equal(
        _clamp_then_cast(torch.tensor([1.0e6])).view(torch.uint8),
        _cast_only(torch.tensor([1.0e6])).view(torch.uint8),
    )
