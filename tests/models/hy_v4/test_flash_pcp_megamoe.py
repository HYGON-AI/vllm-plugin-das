"""CPU admission checks; these do not claim GPU or numerical validation."""

import os
import unittest
from unittest.mock import patch

from test_flash_pcp_ep_ht import COMBINED, FLAGS, GRAPH, configuration, load


MEGA = load('megamoe_runtime')


class FlashMegaMoEAdmission(unittest.TestCase):
    def setUp(self):
        context = patch.dict(os.environ, {**FLAGS, MEGA.FLAG: '1'}, clear=True)
        context.start()
        self.addCleanup(context.stop)

    def config(self):
        cfg = configuration()
        cfg.additional_config[MEGA.KEY] = True
        cfg.kernel_config.moe_backend = MEGA.BACKEND
        return cfg

    def test_flash_pcp_graph_admits_explicit_fused_backend(self):
        cfg = self.config()
        self.assertEqual(MEGA.selected_backend(cfg), MEGA.BACKEND)
        COMBINED.validate_config(cfg, require_splitting=True)
        self.assertTrue(GRAPH.bind_config(cfg))

    def test_original_deepep_configuration_is_unchanged(self):
        with patch.dict(os.environ, FLAGS, clear=True):
            cfg = configuration()
            self.assertEqual(MEGA.selected_backend(cfg), 'deep_gemm')
            COMBINED.validate_config(cfg, require_splitting=True)
            cfg.kernel_config.moe_backend = MEGA.BACKEND
            with self.assertRaises(ValueError):
                COMBINED.validate_config(cfg, require_splitting=True)

    def test_partial_or_non_boolean_opt_in_cannot_silently_fall_back(self):
        for value in (False, 'true', 1, None):
            cfg = self.config()
            cfg.additional_config[MEGA.KEY] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                COMBINED.validate_config(cfg, require_splitting=True)
        with patch.dict(os.environ, FLAGS, clear=True):
            with self.assertRaises(ValueError):
                MEGA.selected_backend(self.config())

    def test_fused_backend_does_not_admit_p03_or_whole_model_eager(self):
        cfg = self.config()
        cfg.additional_config[COMBINED.KEY] = False
        with self.assertRaisesRegex(ValueError, 'PCP8/EP8'):
            MEGA.selected_backend(cfg)
        cfg = self.config()
        cfg.model_config.enforce_eager = True
        with self.assertRaises(ValueError):
            COMBINED.validate_config(cfg, require_splitting=True)

    def test_moe_must_stay_outside_piecewise_capture(self):
        for missing in GRAPH._MOE_OPS:
            cfg = self.config()
            cfg.compilation_config.splitting_ops.remove(missing)
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                COMBINED.validate_config(cfg, require_splitting=True)


if __name__ == '__main__':
    unittest.main()
