# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

from stage_score_bank import GUARD, LIMIT, once, rewrite
from verify_score_bank import trial_module


class ScoreBankTrial(unittest.TestCase):
    def test_apc_scope(self):
        guard = trial_module(
            GUARD.replace(
                "    from .quantization import _admits_image_prefix_graph", ""
            )
        )
        guard._admits_image_prefix_graph = lambda cfg, **kw: cfg.qualified
        accept = guard._d_text_bank
        cfg = NS(
            qualified=True,
            additional_config={"hy4_flash_text_apc_trial": True},
            parallel_config=NS(tensor_parallel_size=4),
            kv_transfer_config=None,
            speculative_config=NS(
                num_speculative_tokens=3, draft_sample_method="probabilistic"
            ),
            model_config=NS(
                max_model_len=327680, multimodal_config=NS(language_model_only=True)
            ),
        )
        self.assertTrue(accept(cfg, breakable=False))
        self.assertFalse(accept(cfg, breakable=True))
        for obj, key, new in (
            (cfg, "qualified", False),
            (cfg, "additional_config", {}),
            (cfg.parallel_config, "tensor_parallel_size", 8),
            (cfg, "kv_transfer_config", object()),
            (cfg.model_config, "max_model_len", LIMIT),
            (cfg.model_config.multimodal_config, "language_model_only", False),
            (cfg.speculative_config, "num_speculative_tokens", 5),
            (cfg.speculative_config, "draft_sample_method", "greedy"),
        ):
            old = getattr(obj, key)
            setattr(obj, key, new)
            self.assertFalse(accept(cfg, breakable=False))
            setattr(obj, key, old)

    def test_unsafe_anchor(self):
        with self.assertRaises(ValueError):
            once("aa", "a", "b")
        with self.assertRaises(ValueError):
            rewrite("", "")
