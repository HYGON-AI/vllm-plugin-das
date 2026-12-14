# SPDX-License-Identifier: Apache-2.0
"""Preserve Core dispatch outside the local, unquantized Qwen4 output layer."""
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("rows", [1, 32, 63, 64, 128, 513])
def test_cpu_and_unsupported_layouts_keep_default(monkeypatch, rows):
    from hcu_vllm_das.qwen4 import w4a8_head as head

    marker = object()
    monkeypatch.setattr(head.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(head.UnquantizedEmbeddingMethod, "apply",
                        lambda self, layer, x, bias: (marker, bias))
    layer = SimpleNamespace(weight=torch.empty(8, 2048))
    x = torch.empty(rows, 2048)
    bias = torch.empty(8)
    with torch.inference_mode():
        for b in (None, bias):
            assert head._GroupedHead().apply(layer, x, b) == (marker, b)


def test_non_ct_head_is_untouched():
    from hcu_vllm_das.qwen4.w4a8_head import configure_head

    head = SimpleNamespace(quant_method=object())
    original = head.quant_method
    configure_head(SimpleNamespace(lm_head=head), SimpleNamespace(quant_config=None))
    assert head.quant_method is original
