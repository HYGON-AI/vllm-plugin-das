# SPDX-License-Identifier: Apache-2.0
"""One QSA owner must satisfy both capability names at the Adapter boundary.

These are discovery/selection contracts, not native execution qualification.
"""

from importlib.metadata import EntryPoint
from pathlib import Path
import tomllib

import pytest

from hcu_adapter.extensions import (
    ExtensionContext,
    ExtensionStatus,
    activate_extensions,
)
from hcu_vllm_das import qwen4_qsa_activation as activation


@pytest.mark.parametrize(
    "required",
    [
        (),
        ("qwen4-qsa-e5m2",),
        ("qwen38-qsa-fp8",),
        ("qwen4-qsa-e5m2", "qwen38-qsa-fp8"),
    ],
)
def test_one_qsa_entry_point_satisfies_both_capability_names(monkeypatch, required):
    project = Path(__file__).resolve().parents[2] / "adapter_extension/pyproject.toml"
    table = tomllib.loads(project.read_text())["project"]["entry-points"][
        "hcu_adapter.extensions"
    ]
    points = [
        EntryPoint(name, value, "hcu_adapter.extensions")
        for name, value in table.items()
        if "qsa" in value
    ]
    assert [point.name for point in points] == ["das_hcu_qwen4_qsa"]
    calls = []
    # Isolate the native publication callback; keep the actual entry-point
    # loader, factory, ExtensionSpec and Adapter capability resolution.
    monkeypatch.setattr(activation, "activate", calls.append)
    context = ExtensionContext("0.0.1", "0.33.0", requested_capabilities=required)
    reports = activate_extensions(context, entry_points=points)
    assert calls == [context]
    assert len(reports) == 1
    assert reports[0].status is ExtensionStatus.ACTIVE
    assert reports[0].extension_name == "das-hcu-qwen4-qsa"
    assert reports[0].capabilities == {"qwen4-qsa-e5m2", "qwen38-qsa-fp8"}


def test_both_names_use_the_merged_activation_callback():
    spec = activation.extension_spec()
    assert spec.activate is activation.activate
    assert spec.capabilities == {"qwen4-qsa-e5m2", "qwen38-qsa-fp8"}
    assert spec.priority == 54
