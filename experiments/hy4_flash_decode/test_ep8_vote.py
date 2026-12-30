# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path

from ep8_proof import check_text, read_flags
from ep8_vote import validate
from stage_ep8_mix import plan
from test_ep8_proof import service_log, trial


class VoteTest(unittest.TestCase):
    def test_coverage(self):
        cfg = trial()
        cfg["env"]["HY4_EP8_CPU_VOTE"] = "1"
        info = read_flags(cfg, "256k")
        text = service_log() + "\n" + "\n".join(f"EP8_VOTE_SUM {i}" for i in range(8))
        self.assertEqual(check_text(text, info)["moe"], 328)
        with self.assertRaises(ValueError):
            check_text(text.replace("EP8_VOTE_SUM 5", ""), info)
        with self.assertRaises(ValueError):
            check_text(text, read_flags(trial(), "256k"))
        cfg["env"].update(HY41_D8_LOCAL_SUM="0", HCU_HY4_FLASH_DP_METADATA_SHM="0")
        with self.assertRaises(ValueError):
            read_flags(cfg, "256k")

    def test_build(self):
        with self.assertRaises(RuntimeError):
            validate(Path(__file__))
        mods, ext, _ = plan("sm98", ["vote", "draft"])
        self.assertIn("flash_dp_metadata.py", mods)
        self.assertIn("ep8_vote.py", ext)
