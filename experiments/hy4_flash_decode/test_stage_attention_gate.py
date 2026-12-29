# SPDX-License-Identifier: Apache-2.0
import importlib.util
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import stage_attention_gate as gate


class TestAttentionGate(unittest.TestCase):
    def run_leaf(self, capture, fail=False):
        sequence = []
        main = SimpleNamespace(wait_stream=lambda s: sequence.append("join"))
        aux = SimpleNamespace(wait_stream=lambda s: sequence.append("fork"))
        cuda = SimpleNamespace(
            current_stream=lambda device: main,
            stream=lambda s: nullcontext(),
            is_current_stream_capturing=lambda: capture,
        )
        x = SimpleNamespace(is_cuda=True, dtype="bf16", shape=(32, 3072), device="gpu")

        def linear(t):
            self.assertIs(t, x)
            sequence.append("gate")
            return ("projection",)

        def attn(*args):
            sequence.append("attention")
            if fail:
                raise RuntimeError("injected")

        out = SimpleNamespace(shape=(32, 4096))
        dst = SimpleNamespace(
            shape=out.shape, copy_=lambda value: sequence.append(value)
        )
        ns = {
            "torch": SimpleNamespace(cuda=cuda, bfloat16="bf16"),
            "get_tensor_model_parallel_world_size": lambda: 4,
            "_d_seen": {(32, 4096)},
            "_d_gate_streams": {"gpu": aux},
        }
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "gate_leaf.py"
            src.write_text(
                "def f(owner, hidden_states,q_c, positions,q,kv_c_normed,k_pe,out,gate):\n"
                + gate.RUN
            )
            spec = importlib.util.spec_from_file_location("gate_leaf", src)
            module = importlib.util.module_from_spec(spec)
            vars(module).update(ns)
            spec.loader.exec_module(module)

        def call():
            module.f(
                SimpleNamespace(linear_gate=linear, _indexer_and_attn=attn),
                x,
                None,
                None,
                None,
                None,
                None,
                out,
                dst,
            )

        if fail:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                call()
        else:
            call()
        return sequence

    def test_capture_and_eager(self):
        self.assertEqual(
            self.run_leaf(True), ["fork", "gate", "projection", "attention", "join"]
        )
        self.assertEqual(self.run_leaf(False), ["attention", "gate", "projection"])
        self.assertEqual(self.run_leaf(True, True)[-1], "join")

    def test_guard(self):
        with self.assertRaises(ValueError):
            gate.rewrite("wrong ABI")
