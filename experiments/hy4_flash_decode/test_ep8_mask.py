# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from pathlib import Path

from ep8_proof import check_text, read_flags
from ep8_tail_checks import ROWS
from stage_d8_peer import checked
from stage_ep8_mask import ENTRY, ROUTER, SIGMOID, gate, router
from test_ep8_proof import service_log, trial


class MaskTests(unittest.TestCase):
    def test_proof(self):
        args = trial()
        base = read_flags(args, "256k")
        args["env"]["HY4_EP8_MASK_OUT"] = "1"
        fused = read_flags(args, "256k")
        log = (
            service_log()
            + "\n"
            + "\n".join(
                f"EP8_MASKED_OUTPUT {pid} {m}" for pid in range(8) for m in ROWS
            )
        )
        self.assertEqual(check_text(log, fused)["moe"], 328)
        with self.assertRaises(ValueError):
            check_text(log.replace("EP8_MASKED_OUTPUT 0 12", ""), fused)
        with self.assertRaises(ValueError):
            check_text(log, base)

    def test_drift(self):
        compile(ENTRY, "fake.py", "exec")
        self.assertIn("torch.sigmoid(logits)", ENTRY)
        self.assertNotIn("masked_fill", ENTRY)
        for f in (router, gate):
            with self.assertRaises(ValueError):
                f("")

    @unittest.skipUnless(os.environ.get("EP8_INDEX_BASE"), "pinned EP8 source required")
    def test_order(self):
        root = Path(os.environ["EP8_INDEX_BASE"])
        orig = checked(root / "sigmoid_gate.py", SIGMOID).decode()
        index = orig.index("    row = tl.program_id")
        end = orig.index("    tl.store(Indices")
        after = gate(orig)
        self.assertIn(orig[index:end], after)
        self.assertEqual(after.count("tl.load(Padding + row)"), 1)
        compile(after, "gate.py", "exec")
        text = router(checked(root / "fused_routing.py", ROUTER).decode())
        self.assertIn("envs.VLLM_MOE_SKIP_PADDING", text)
        self.assertIn("_hcu_flash_native_ll", text)
        compile(text, "fused_routing.py", "exec")
