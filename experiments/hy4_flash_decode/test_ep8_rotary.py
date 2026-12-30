# SPDX-License-Identifier: Apache-2.0
import json
import os
import unittest
from pathlib import Path

from ep8_proof import check_text, read_flags
from ep8_rotary_plan import CHOICES, DEFAULT, parse
from ep8_tail_checks import ROWS
from stage_d8_peer import ROOT, checked
from stage_ep8_events import LAUNCHERS
from stage_ep8_mix import plan
from test_ep8_proof import service_log, trial


class MainRotary(unittest.TestCase):
    def test_config(self):
        self.assertEqual(parse(DEFAULT), {32: (8, 2), 64: (16, 2)})
        for spec in ["", None, "8x2,8x3", "4x2,4x2", "4x1", "4x2,None"]:
            with self.assertRaises(ValueError):
                parse(spec)
        with self.assertRaises(ValueError):
            plan("sm98", ["fx"], rotary=DEFAULT)
        t = trial()
        args = t["argv"]
        c = args.index("--compilation-config") + 1
        args[c] = json.dumps(dict(json.loads(args[c]), mode=3))
        t["env"]["HY4_EP8_ROTARY"] = DEFAULT
        f = read_flags(t, "256k")
        lines = [
            f"EP8_ROTARY_CAPTURE {p} {n} {h} {b} {w}\n"
            for p in range(11, 19)
            for n in ROWS
            for h, (b, w) in parse(DEFAULT).items()
        ]
        base = service_log()
        self.assertEqual(check_text("".join(lines) + base, f)["moe"], 328)
        for snippet in [lines[:-1], lines + ["EP8_ROTARY_CAPTURE 11 12 64 2 2\n"]]:
            with self.assertRaises(ValueError):
                check_text("".join(snippet) + base, f)
        with self.assertRaises(ValueError):
            check_text("".join(lines) + base, dict(f, rotary=None))

    @unittest.skipUnless(os.getenv("EP8_MIX_ROOT"), "Requires pinned trial sources")
    def test_build(self):
        root = Path(os.environ["EP8_MIX_ROOT"])
        for b in ("sm98", "lr98"):
            for width in (None, "8192p4,16384p8"):
                for features in (
                    [],
                    [
                        "ids",
                        "vote",
                        "events",
                        "api8",
                        "slots",
                        "mask",
                        "draft",
                        "score",
                        "index",
                    ],
                ):
                    changes, _, cli = plan(
                        b, features, widths=width, ceiling=128, rotary=DEFAULT
                    )
                    for name, (sha, patch) in changes.items():
                        data = patch(checked(root / b / ROOT / name, sha).decode())
                        compile(data, name, "exec")
                    n = b + "ops"
                    code = cli(
                        checked(root / (n + "_candidate.py"), LAUNCHERS[n][0]).decode()
                    )
                    self.assertIn(DEFAULT, code)
                    compile(code, n, "exec")

    @unittest.skipUnless(
        os.getenv("TRITON_INTERPRET") == "1", "Needs Triton CPU interpreter"
    )
    def test_math(self):
        import torch

        import ep8_rotary as r
        from verify_ep8_rotary import case, reference, same

        torch.manual_seed(334)
        for n, h, typ in [
            (1, 32, torch.int32),
            (7, 32, torch.int64),
            (12, 64, torch.int64),
            (24, 64, torch.int32),
            (48, 32, torch.int64),
            (128, 64, torch.int64),
        ]:
            pos, v, k, c = case("cpu", n, h, typ)
            read_only = k.clone()
            y = v.clone()
            expected = reference(pos, y, k, c)
            for tile, waves in CHOICES if n <= 24 else ((16, 2),):
                q = v.clone()
                o = torch.empty(n, 1, 64, dtype=torch.bfloat16)
                r.launch(pos, q, k, c, o, tile, waves)
                self.assertTrue(same(q, y) and same(o, expected) and same(k, read_only))
            with self.assertRaises(ValueError):
                r.validate(pos, q[:, :16, :], k, c, o, 8, 2)
