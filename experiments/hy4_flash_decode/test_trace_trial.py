# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from trace_trial import decode_shape, profile_args


class TestTrial(unittest.TestCase):
    def test_pure_live_steps(self):
        s = "execute_context_0(0)_generation_8(48)"
        self.assertEqual(decode_shape([s] * 5, 6), [8] * 5)
        for case in (
            [s] * 2,
            [s] * 4 + ["execute_context_0(0)_generation_7(42)"],
            [s] * 4 + ["execute_context_1(1024)_generation_8(48)"],
            [s] * 4 + ["execute_context_0(0)_generation_0(0)"],
        ):
            with self.assertRaises(RuntimeError):
                decode_shape(case, 6)
        with self.assertRaises(RuntimeError):
            decode_shape([s] * 5, 4)

    def test_fixed_trial(self):
        spec = {
            "method": "dfly",
            "num_speculative_tokens": 3,
            "rejection_sample_method": "standard",
        }
        cfg = {
            "profiler": "torch",
            "torch_profiler_record_shapes": True,
            "max_iterations": 6,
            "torch_profiler_dir": "/tmp/profiles",
        }
        trial = {
            "tp": 4,
            "dp": 1,
            "cards": 4,
            "argv": [
                "--port",
                "31940",
                "--host",
                "127.0.0.1",
                "--served-model-name",
                "model",
                "--tokenizer",
                "/tmp/tokenizer",
                "--profiler-config",
                json.dumps(cfg),
                "--speculative-config",
                json.dumps(spec),
            ],
        }
        self.assertEqual(profile_args(trial)[2], 4)
        for k in ("enable_adaptive_verification", "synthetic_acceptance_length"):
            trial["argv"][-1] = json.dumps({**spec, k: True})
            with self.assertRaises(RuntimeError):
                profile_args(trial)
        trial["argv"] = trial["argv"][:-4]
        with self.assertRaises(ValueError):
            profile_args(trial)
