# SPDX-License-Identifier: Apache-2.0
"""Check Engram storage configuration without importing the accelerator runtime."""

import ast
from collections import UserDict
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def offload():
    path = Path(__file__).resolve().parents[2] / (
        'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/engram_ops.py'
    )
    tree = ast.parse(path.read_bytes())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'get_engram_cpu_offload')
    scope = {"Mapping": Mapping}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), scope)
    return scope[function.name]


def test_offload_is_opt_in_and_preserves_the_core_configuration(offload):
    key = 'hyv4_flash_engram_cpu_offload'
    assert not offload(None)
    assert not offload(None, additional_config={key: False})
    assert offload(None, additional_config={key: True})
    assert offload(SimpleNamespace(cpu_offload=True))
    custom = SimpleNamespace(compute_hash=lambda: "custom")
    assert not offload(None, additional_config=custom)
    assert offload(SimpleNamespace(cpu_offload=True), additional_config=custom)


class HashableOptions(UserDict):
    def compute_hash(self):
        return repr(sorted(self.items()))


@pytest.mark.parametrize("enabled", [True, False])
def test_offload_reads_hashable_mapping_without_mutating_it(offload, enabled):
    options = HashableOptions(hyv4_flash_engram_cpu_offload=enabled)
    original = options.compute_hash()
    assert offload(None, additional_config=options) is enabled
    assert offload(SimpleNamespace(cpu_offload=enabled), additional_config=options) is enabled
    with pytest.raises(ValueError, match="conflicts"):
        offload(SimpleNamespace(cpu_offload=not enabled), additional_config=options)
    assert options.compute_hash() == original


def test_offload_mapping_missing_or_invalid(offload):
    assert not offload(None, additional_config=HashableOptions())
    assert offload(SimpleNamespace(cpu_offload=True), additional_config=HashableOptions())
    with pytest.raises(ValueError, match="boolean"):
        offload(None, additional_config=HashableOptions(hyv4_flash_engram_cpu_offload=1))


def test_offload_rejects_invalid_and_conflicting_configuration(offload):
    key = 'hyv4_flash_engram_cpu_offload'
    with pytest.raises(ValueError, match='boolean'):
        offload(None, additional_config={key: 1})
    with pytest.raises(ValueError, match='conflicts'):
        offload(SimpleNamespace(cpu_offload=False), additional_config={key: True})
    with pytest.raises(ValueError, match='TP-local'):
        offload(SimpleNamespace(cpu_offload=True, embedding_across_dp=True))
