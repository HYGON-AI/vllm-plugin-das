# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as N
from unittest import TestCase

import ep8_proof
import stage_ep8_chain as v
from test_ep8_proof import service_log, trial
from test_stage_cross_ihc import Block, Norm


class L:
    def __init__(self, i, hits):
        self.hc_attn_layer = Block(2 * i + 1)
        self.hc_mlp_layer = Block(2 * i + 2)
        self.input_layernorm = Norm(i * 2 + 8)
        self.post_attention_layernorm = Norm(i * 3 + 2)
        self.hits = hits
        self.i = i

    def engram_layer(self, hidden, h, rows=None):
        self.hits.append((self.i, h, rows))
        return hidden + h * 37 + (rows or 42)

    def self_attn(self, positions, hidden_states):
        return hidden_states * 3 + positions

    def mlp(self, x):
        return x * 13 + 7

    def __call__(self, positions, hidden, unused):
        a = self.hc_attn_layer
        b = self.hc_mlp_layer
        y, g, r = a.pre(a.prepare_input(hidden))
        h = a.post(self.self_attn(positions, self.input_layernorm(y)), r, g)
        x, g, r = b.pre(b.prepare_input(h))
        return b.post(self.mlp(self.post_attention_layernorm(x)), r, g), None


def function(body, calls):
    def chain(x, r, g, w, s, b, n, m, e, u):
        calls.append(w)
        t = Block.post(x, r, g)
        return (t + w - n, 3 * w, t)

    ctx = {"torch": N(ops=N(vllm=N(hcu_hy4_d_ihc_chain=chain)))}
    exec("def run(self,hidden,hash_indices,positions,hashes,ep_rows):\n" + body, ctx)  # noqa: S102 - constant private loop variants
    return ctx["run"]


class Tests(TestCase):
    def test_order(self):
        for slots in (
            (1, 11, 21, 31),
            (0, 1, 2, 41),
            (0, 13, 17, 35),
            tuple(range(42)),
            (),
        ):
            for sharded in (True, False):
                hits, calls = [], []
                obj = N(
                    layers=[L(i, hits) for i in range(42)],
                    hc_head=Norm(9),
                    norm=Norm(5),
                )
                ids = {idx: k for k, idx in enumerate(slots)}
                args = (
                    obj,
                    121,
                    ids,
                    77,
                    [100 + k for k in slots],
                    [k * 53 + 2 for k in slots] if sharded else None,
                )
                native = function(v.OLD, calls)(*args)
                expected = hits.copy()
                hits.clear()
                act = function(v.FUSED, calls)(*args)
                self.assertEqual(native, act)
                self.assertEqual(expected, hits)
                self.assertEqual(
                    calls, [w for w in range(2, 85) if not (w % 2 and w // 2 in ids)]
                )

    def test_sources(self):
        with self.assertRaises(ValueError):
            v.model(v.OLD)
        with self.assertRaises(ValueError):
            v.module("mismatched")
        self.assertIn("HY4_EP8_CHAIN_CAPTURE", v.backend(""))

    def test_participants(self):
        t = trial()
        t["env"]["HY4_EP8_CHAIN"] = "2048"
        info = ep8_proof.read_flags(t, "256k")
        init = (
            service_log()
            + "\n"
            + "\n".join(f"HY4_EP8_CHAIN_BOUND {p} 42" for p in range(8))
        )
        with self.assertRaises(ValueError):
            ep8_proof.check_text(init, info)
        done = (
            init
            + "\n"
            + "\n".join(
                f"HY4_EP8_CHAIN_CAPTURE {p} {m}"
                for m in range(6, 49, 6)
                for p in range(8)
            )
        )
        self.assertEqual(ep8_proof.check_text(done, info)["moe"], 328)
        t["env"]["HY4_EP8_CHAIN"] = "4096"
        with self.assertRaises(ValueError):
            ep8_proof.read_flags(t, "256k")
