# SPDX-License-Identifier: Apache-2.0
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from stage_d8_verified import route
from stage_reference_rates import update


class AcceptanceTest(unittest.TestCase):
    def test_reference_lengths(self):
        for b, length in (("256k", "4.4575"), ("1m", "4.042")):
            s = update('"synthetic_acceptance_length": 4.0', b, "candidate")
            self.assertEqual(s, '"synthetic_acceptance_length": ' + length)
        with self.assertRaises(KeyError):
            update("", "other", "candidate")
        with self.assertRaises(ValueError):
            update("", "256k", "config")

    def call(self, failure=None, *, capture=False, logged=True):
        code = route("""def probe(self,x,layer):
        if getattr(self, '_runner_owned', False):
            from .deepep1536_phase import is_active, mask_graph_inputs
        return self._verified_backend""")
        ns = {"torch": Mock()}
        ns["torch"].cuda.is_current_stream_capturing.return_value = capture
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "check.py"
            f.write_text(code)
            ns = runpy.run_path(str(f), init_globals=ns)
        state = SimpleNamespace(_d8mega=Mock(logged=logged), moe=Mock())
        state._d8mega.verify.side_effect = failure
        return ns["probe"](state, Mock(), Mock())

    def test_fallback_limited_to_global_error_gate(self):
        self.assertEqual(self.call(), "mls")
        self.assertEqual(
            self.call(
                RuntimeError(
                    "real checkpoint MegaMoE versus DeepEP error exceeds the numerical gate"
                )
            ),
            "deepep",
        )
        with self.assertRaisesRegex(RuntimeError, "mapped preprocess"):
            self.call(RuntimeError("mapped preprocess"))
        with self.assertRaisesRegex(RuntimeError, "graph capture"):
            self.call(capture=True)
        with self.assertRaisesRegex(RuntimeError, "Missing mapped"):
            self.call(logged=False)
