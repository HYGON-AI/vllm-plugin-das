# SPDX-License-Identifier: Apache-2.0
"""Dynamic vision tracing must bypass all concrete row lookups."""

import functools
import sys

import pytest
import torch

from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries


def test_dynamic_fullgraph_matches_native_block(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    lookups = []

    class Policy:
        def config(self, kind, rows):
            # Match the real lookup operations that fail on symbolic rows.
            lookups.append((kind, str(rows), (rows - 1).bit_length()))
            return None

    class Attention(torch.nn.Module):
        apply_rotary_emb = None

        def forward(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin):
            if rotary_pos_emb_cos is not None:
                qk_reshaped = x
                q, k, v = qk_reshaped, rotary_pos_emb_cos, rotary_pos_emb_sin
            return q + k - v

    class MLP(torch.nn.Module):
        linear_fc1 = linear_fc2 = None

        def forward(self, x):
            return x * 2

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn, self.mlp = Attention(), MLP()

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return self.mlp(self.attn(x, rotary_pos_emb_cos, rotary_pos_emb_sin))

    block = Block()
    # The attention rewriter adds its helper to the original function's globals.
    monkeypatch.setattr(sys.modules[__name__], "_gfx936_vision_rope", None, raising=False)
    hooks = vision.Vision(Policy(), "gelu_pytorch_tanh")
    hooks.install_vision(block)
    compiled = torch.compile(block, backend="eager", fullgraph=True, dynamic=True)
    for rows in (1344, 5184, 5376):
        x = torch.randn(rows, 1, 1152, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(x, 0)
        args = (x, None, 1.0, 0.5, None, None)
        expected = (x + 1.0 - 0.5) * 2
        lookups.clear()
        torch.testing.assert_close(block(*args), expected, rtol=0, atol=0)
        assert [kind for kind, *_ in lookups] == ["norm_add", "rope"]
        lookups.clear()
        torch.testing.assert_close(compiled(*args), expected, rtol=0, atol=0)
        assert not lookups


@pytest.mark.parametrize("wrapper_first", [True, False])
@pytest.mark.parametrize("route", ["wrapper", "fusion", "native"])
def test_attention_preserves_existing_entry_and_fallback(monkeypatch, wrapper_first, route):
    stub_fusion_binaries(monkeypatch)
    vision = load_provider(monkeypatch, "vision")
    monkeypatch.setattr(sys.modules[__name__], "_gfx936_vision_rope", None, raising=False)

    class Attention:
        def forward(self, x, rotary_pos_emb_cos, rotary_pos_emb_sin):
            if rotary_pos_emb_cos is not None:
                qk_reshaped = x
                q, k, v = qk_reshaped, rotary_pos_emb_cos, rotary_pos_emb_sin
            return q + k + v

    class MLP:
        def forward(self, x):
            return x

    class Block:
        def forward(self, *args):
            return self.attn.forward(*args)

    block = Block()
    block.attn, block.mlp = Attention(), MLP()
    calls = []

    def install_wrapper():
        original = Attention.forward
        if getattr(original, "_wrapped_attention", False):
            return False

        @functools.wraps(original)
        def forward(*args):
            calls.append("wrapper")
            if route == "wrapper":
                return 100
            return original(*args)

        forward._wrapped_attention = True
        Attention.forward = forward
        return True

    def rope(*args):
        calls.append("fusion")
        return (10, 20, 30) if route == "fusion" else None

    hooks = vision.Vision(None, "")
    monkeypatch.setattr(hooks, "vision_rope", rope)
    if wrapper_first:
        assert install_wrapper()
    entry = Attention.forward
    hooks.install_vision(block)
    assert Attention.forward is entry
    if not wrapper_first:
        assert install_wrapper()
    installed = (Attention.forward, MLP.forward, Block.forward)
    hooks.install_vision(block)
    vision.Vision(None, "").install_vision(block)
    assert not install_wrapper()
    assert (Attention.forward, MLP.forward, Block.forward) == installed
    assert block.attn.forward(1, 2, 3) == {"wrapper": 100, "fusion": 60, "native": 6}[route]
    assert calls == (["wrapper"] if route == "wrapper" else ["wrapper", "fusion"])
