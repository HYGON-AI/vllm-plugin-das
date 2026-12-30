import unittest

from stage_ep8_peer import cli

SOURCE = '    env["HY4_REPLAY_STRIPE_NEW"] = "1" if args.stripe_new else "0"\n'


class PeerStageTest(unittest.TestCase):
    def test_opt_in_subset(self):
        out = cli(SOURCE)
        self.assertIn('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS="1"', out)
        self.assertIn('HCU_HY4_FLASH_LL_ACTIVATION_WORKERS="16"', out)
        self.assertIn('HCU_HY4_FLASH_LL_GEMM_HINT="16"', out)
        self.assertIn('HCU_HY4_FLASH_TUNE_IHC_PRE="1"', out)
        self.assertIn('HCU_HY4_FLASH_FAST_TEXT_MROPE="1"', out)

    def test_anchor_is_required(self):
        with self.assertRaises(ValueError):
            cli("env = {}\n")
