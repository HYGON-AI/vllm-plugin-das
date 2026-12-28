# SPDX-License-Identifier: Apache-2.0
"""Gather MoE backend selection is independent of the size of the group."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hcu_vllm_das.models.hy_v4_flash import quantization


def config(backend, recipe, use_model):
    hf = SimpleNamespace(quantization_config=recipe if use_model else None)
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=backend),
        model_config=SimpleNamespace(hf_text_config=hf),
        quant_config=None if use_model else SimpleNamespace(config=recipe),
    )


@pytest.mark.parametrize("use_model", [False, True])
@pytest.mark.parametrize("backend", ["auto", "triton", "aiter", "deep_gemm_mega_moe"])
def test_int8_gather_consults_recipe_classifier(monkeypatch, backend, use_model):
    classify = Mock(return_value="channel_int8")
    monkeypatch.setattr(quantization, "validate_flash_quant_config", classify)
    recipe = {"format": "int-quantized"}
    cfg = config(backend, recipe, use_model)
    before = deepcopy(cfg)
    expected = backend in ("auto", "triton")
    assert quantization.supports_gather_moe(cfg) is expected
    classify.assert_called_once_with(recipe)
    assert cfg == before


def test_unsupported_int8_recipe_is_not_silently_reinterpreted():
    cfg = config("auto", {"format": "int-quantized"}, False)
    with pytest.raises(ValueError):
        quantization.supports_gather_moe(cfg)


@pytest.mark.parametrize("backend", ["aiter", "auto", "triton"])
def test_preserve_packed_expert_backend(backend):
    cfg = config(backend, {"format": "pack-quantized"}, True)
    assert quantization.supports_gather_moe(cfg) is (backend == "aiter")
