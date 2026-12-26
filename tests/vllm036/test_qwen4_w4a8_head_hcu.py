# SPDX-License-Identifier: Apache-2.0
"""Exercise the real gfx936 vocabulary projection and contiguous logits ABI."""
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(os.getenv("VLLM036_HCU_TEST") != "1", reason="needs HCU runtime"),
]


@torch.inference_mode()
def test_projection_matches_unsharded_linear(monkeypatch):
    from hcu_vllm_das.qwen4 import w4a8_head as head

    monkeypatch.setattr(head.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(
        head.UnquantizedEmbeddingMethod, "apply",
        lambda *a, **kw: pytest.fail("expected grouped projection"),
    )
    g = torch.Generator(device="cuda").manual_seed(73)
    w = torch.randn(248320, 2048, device="cuda", dtype=torch.bfloat16, generator=g)
    layer = SimpleNamespace(weight=w)
    method = head._GroupedHead()
    for m in (64, 96, 127, 128, 256, 512):
        x = torch.randn(m, 2048, device=w.device, dtype=w.dtype, generator=g)
        actual = method.apply(layer, x)
        assert actual.is_contiguous()
        expected = torch.nn.functional.linear(x, w)
        assert torch.equal(actual, expected)
        del actual, expected
