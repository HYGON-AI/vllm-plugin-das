# SPDX-License-Identifier: Apache-2.0
"""Exercise the transformed decoder loop with distinct per-layer operands."""

import unittest
from types import SimpleNamespace

from stage_cross_ihc import NEW, OLD, rewrite


class Norm:
    def __init__(self, n):
        self.weight = n

    def __call__(self, x):
        return x - self.weight


class Block:
    def __init__(self, n):
        self.hc_pre = SimpleNamespace(
            hc_fn=SimpleNamespace(weight=n),
            hc_scale=0,
            hc_base=0,
            magnitude=2,
            hc_eps=0.0,
            layernorm_epsilon=0.0,
        )

    @staticmethod
    def prepare_input(x):
        return x

    def pre(self, x):
        w = self.hc_pre.hc_fn.weight
        return (x + w, 3 * w, x)

    @staticmethod
    def post(x, r, g):
        return (x * g + r) % 131071


class CrossTests(unittest.TestCase):
    def test_carry(self):
        states = []

        def chain(x, r, g, w, s, b, n, m, e, u):
            states.append(w)
            h = Block.post(x, r, g)
            return (h + w - n, 3 * w, h)

        root = SimpleNamespace(
            ops=SimpleNamespace(vllm=SimpleNamespace(hcu_hy4_d_ihc_chain=chain))
        )
        scope = {"torch": root}
        source = "def run(self,hidden,hash_indices,positions,hashes):\n" + NEW
        exec(source, scope)  # noqa: S102 - static loop from this test package
        layers = [
            SimpleNamespace(
                hc_attn_layer=Block(2 * i + 1),
                hc_mlp_layer=Block(2 * i + 2),
                input_layernorm=Norm(3 * i + 53),
                post_attention_layernorm=Norm(4 * i + 7),
                self_attn=lambda positions, hidden_states: hidden_states + positions,
                mlp=lambda x: x * 13,
                engram_layer=lambda x, h: x + 17 * h,
            )
            for i in range(42)
        ]
        obj = SimpleNamespace(layers=layers, norm=Norm(4), hc_head=Norm(7))
        for breaks in [(1, 11, 21, 31), (0, 1, 2, 41), tuple(range(42)), ()]:
            states.clear()
            h = 33
            ids = {i: j for j, i in enumerate(breaks)}
            hashes = [i + 3 for i in breaks]
            for i, layer in enumerate(layers):
                if i in ids:
                    h = layer.engram_layer(h, hashes[ids[i]])
                a, b = layer.hc_attn_layer, layer.hc_mlp_layer
                x, g, r = a.pre(h)
                y = layer.self_attn(positions=5, hidden_states=layer.input_layernorm(x))
                x, g, r = b.pre(a.post(y, r, g))
                h = b.post(layer.mlp(layer.post_attention_layernorm(x)), r, g)
            self.assertEqual(
                scope["run"](obj, 33, ids, 5, hashes), obj.norm(obj.hc_head(h))
            )
            self.assertEqual(
                states, [i for i in range(2, 85) if not (i % 2 and i // 2 in ids)]
            )

    def test_guard(self):
        for text in ("", OLD, OLD + OLD):
            with self.assertRaises(ValueError):
                rewrite(text)
