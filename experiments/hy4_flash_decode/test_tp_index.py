# SPDX-License-Identifier: Apache-2.0
"""Check scoring bounds and DFly5 graph diagnostics without GPU runtime imports."""

import json
import unittest

from stage_tp_index import ANCHOR, patch
from tp_index import chunks
from trace_trial import profile_args


class IndexTest(unittest.TestCase):
    def test_supported_rows(self):
        for bad in [None, True, 0, -6, 1, 4, 5, 52, 96.0, 192.0, 388, 390]:
            self.assertFalse(chunks(bad))
        for m in range(6, 385, 6):
            rows = chunks(m)
            self.assertEqual(len(rows), (m + 95) // 96)
            self.assertEqual(
                [i for r in rows for i in range(r.start, r.stop)], list(range(m))
            )
            self.assertTrue(
                all(
                    0 < r.stop - r.start <= 96 and not (r.stop - r.start) % 6
                    for r in rows
                )
            )

    def test_patch_guards(self):
        before = "# index\nimport torch\nclass Index:\n    def forward(self):\n        write_pool()\n"
        original = before + ANCHOR + "        fallback()\n"
        new = patch(original)
        compile(new, "indexer", "exec")
        self.assertLess(new.index("write_pool()"), new.index("try_score("))
        self.assertLess(new.index("try_score("), new.index("fallback()"))
        self.assertIn("torch.cuda.is_current_stream_capturing()", new)
        self.assertIn("km.pcp is None", new)
        self.assertIn("self.logits_budget >= min(tokens, 96)*width", new)
        for broken in [before, original + ANCHOR]:
            with self.assertRaises((ValueError, RuntimeError)):
                patch(broken)


class D5Graph(unittest.TestCase):
    def fixture(self, tp=4, dp=1, value=4.4575, **updates):
        spec = {
            "method": "dfly",
            "num_speculative_tokens": 5,
            "rejection_sample_method": "synthetic",
            "draft_sample_method": "greedy",
            "synthetic_acceptance_length": value,
        }
        spec.update(updates)
        cfg = {
            "profiler": "torch",
            "torch_profiler_dir": "/tmp/profiles",
            "torch_profiler_record_shapes": True,
            "max_iterations": 6,
        }
        return {
            "tp": tp,
            "dp": dp,
            "cards": tp * dp,
            "ep": 1 if dp == 1 else 8,
            "env": {"HIP_GRAPH_ACCUMULATE_DISPATCH": "0"},
            "argv": [
                "--host",
                "127.0.0.1",
                "--port",
                "24460",
                "--tokenizer",
                "/tmp/tokenizer",
                "--served-model-name",
                "m",
                "--tensor-parallel-size",
                str(tp),
                "--data-parallel-size",
                str(dp),
                "--speculative-config",
                json.dumps(spec),
                "--profiler-config",
                json.dumps(cfg),
                "--enable-prefix-caching",
            ]
            + (["--enable-expert-parallel"] if dp > 1 else []),
        }

    def test_supported_tiers(self):
        for tp, dp in ((1, 8), (2, 4), (4, 1)):
            for bucket, value in [("256k", 4.4575), ("1m", 4.042)]:
                t = self.fixture(tp, dp, value)
                self.assertEqual(profile_args(t, synthetic_bucket=bucket)[2], 6)
                with self.assertRaises(RuntimeError):
                    profile_args(t)

    def test_reject_other_paths(self):
        for t in [
            self.fixture(1, 4),
            self.fixture(8, 1),
            self.fixture() | {"env": {}},
            self.fixture() | {"cards": 8},
            self.fixture(1, 8) | {"ep": 1},
            self.fixture(value=4.042),
            self.fixture(num_speculative_tokens=7),
            self.fixture(draft_sample_method="probabilistic"),
            self.fixture(enable_adaptive_verification=True),
        ]:
            with self.assertRaises(RuntimeError):
                profile_args(t, synthetic_bucket="256k")


class ProfileVariant(unittest.TestCase):
    def test_profile_only(self):
        from stage_profile_d5 import adapt

        body = "def config(args,argv,env):\n    if args.profile:\n        argv.extend(['--profiler-config'])\n"
        staged = adapt(body)
        import ast

        (func,) = ast.parse(staged).body
        (guard,) = func.body
        self.assertEqual(ast.unparse(guard.test), "args.profile")
        assign, call = guard.body
        self.assertEqual(
            ast.unparse(assign), "env['HIP_GRAPH_ACCUMULATE_DISPATCH'] = '0'"
        )
        self.assertEqual(ast.unparse(call), "argv.extend(['--profiler-config'])")
        self.assertEqual(guard.orelse, [])
        with self.assertRaises(ValueError):
            adapt(staged)
