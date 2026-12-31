# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for checkpoint-declared module exclusions."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

from hcu_vllm_das.quantization.module_ignore import for_ignored_module


@pytest.fixture
def config():
    quant = object.__new__(CompressedTensorsConfig)
    quant.ignore = ["branch.tower"]
    quant.packed_modules_mapping = {}
    quant.target_scheme_map = {"Linear": {"weights": "test", "format": "float-quantized"}}
    return quant


def test_scope_is_private_and_anchored(config):
    scoped = for_ignored_module(config, "branch.tower")
    assert scoped is not config
    assert for_ignored_module(scoped, "branch.tower") is scoped
    layer = torch.nn.Linear(1, 1)
    for name in ("linear_1", "nested.linear_2"):
        assert scoped.get_scheme_dict(layer, "branch.tower." + name) is None
    for sibling in ("branch.tower2", "branchXtower", "peer.branch.tower"):
        assert scoped.get_scheme_dict(layer, sibling + ".linear_1") is not None
    assert config.ignore == ["branch.tower"]
    assert config.get_scheme_dict(layer, "branch.tower.linear_1") is not None


@pytest.mark.parametrize("target", ["branch.tower.linear_1", r"re:^branch\.tower\."])
def test_preserve_explicit_rules(config, target):
    config.target_scheme_map[target] = {}
    assert for_ignored_module(config, "branch.tower") is config


def test_no_implicit_subtree(config):
    assert for_ignored_module(config, "tower") is config
    assert for_ignored_module(None, "tower") is None
