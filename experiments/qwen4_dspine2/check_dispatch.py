"""CPU-only checks for V2 admission and config isolation."""

import unittest
from types import SimpleNamespace as NS

import serve_dspine as bridge


def config():
    return NS(
        speculative_config=NS(
            method="custom_class", model="dbridge.DSpine2", num_speculative_tokens=7
        )
    )


class DispatchTests(unittest.TestCase):
    def test_exact_opt_in(self):
        self.assertFalse(bridge.active(NS(speculative_config=None)))
        for field, value in (
            ("method", "mtp"),
            ("model", "another.Draft"),
            ("num_speculative_tokens", 6),
        ):
            c = config()
            setattr(c.speculative_config, field, value)
            self.assertFalse(bridge.active(c))

    def test_other_rejections_survive(self):
        class Config:
            def _get_v2_model_runner_unsupported_features(self):
                return ["speculative method 'custom_class'", "other feature"]

        bridge.config_ready(NS(VllmConfig=Config))
        check = Config._get_v2_model_runner_unsupported_features
        self.assertEqual(check(config()), ["other feature"])
        self.assertEqual(len(check(NS(speculative_config=None))), 2)

    def test_config_copy(self):
        class Qwen:
            @staticmethod
            def verify_and_update_config(c):
                return c

        bridge.qwen_ready(NS(Qwen4ExpForConditionalGenerationConfig=Qwen))
        c = config()
        view = Qwen.verify_and_update_config(c)
        self.assertEqual(view.speculative_config.method, "ngram_gpu")
        self.assertTrue(bridge.active(c))
        other = NS(speculative_config=None)
        self.assertIs(Qwen.verify_and_update_config(other), other)

    def test_other_runner_passes_through(self):
        class Runner:
            vllm_config = NS(speculative_config=None)

            def load_model(self):
                return 123

        module = NS(GPUModelRunner=Runner, init_speculator=lambda c, d, r: r)
        bridge.runner_ready(module)
        self.assertEqual(module.init_speculator(Runner.vllm_config, None, 42), 42)
        self.assertEqual(Runner().load_model(), 123)


if __name__ == "__main__":
    unittest.main()
