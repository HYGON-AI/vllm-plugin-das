# SPDX-License-Identifier: Apache-2.0
"""The local consensus transport must be composed before the original execution hook."""

import unittest

from stage_ep8_shared import ANCHOR, compose, qualify


class LocalConsensusTest(unittest.TestCase):
    def test_benchmark(self):
        base = {
            "ranks": 8,
            "checks": 64,
            "median_us": {"native": 2, "shared": 1},
            "samples_us": {"native": [2] * 12, "shared": [1] * 12},
        }
        qualify(base)
        for bad in (
            {"ranks": 4},
            {"checks": 63},
            {"median_us": {"native": 2, "shared": 2}},
            {"samples_us": {"native": [2], "shared": [1] * 12}},
        ):
            with self.assertRaises(ValueError):
                qualify({**base, **bad})

    def test_anchors(self):
        body = """def bind_runner(runner, native_class, *, graph=False):
    native_execute=runner.execute_model
    @wraps(native_execute)
    def execute(this, *args, **kwargs):
        mask.fill_(True)
        return native_execute(*args, **kwargs)
    runner.execute_model=MethodType(execute,runner)

def on_model_loaded(context):
    bind_runner(context.worker.model_runner, GPUModelRunner,
                graph=ep_dfly_graph(context.vllm_config))
"""
        result = compose(body)
        compile(result, "phase", "exec")
        self.assertLess(result.index("native_execute = compose"), result.index(ANCHOR))
        self.assertEqual(result.count("runner.execute_model="), 1)
        self.assertEqual(result.count("mask.fill_(True)"), 1)
        self.assertIn("config=context.vllm_config", result)
        self.assertIn("and graph and os.environ.get", result)
        for invalid in (body.replace(ANCHOR, ""), body + body, result):
            with self.assertRaises(ValueError):
                compose(invalid)


if __name__ == "__main__":
    unittest.main()
