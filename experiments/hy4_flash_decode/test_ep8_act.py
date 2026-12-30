# SPDX-License-Identifier: Apache-2.0
import importlib
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ep8_act_config import DEFAULT, selection
from ep8_proof import check_text, read_flags
from ep8_tail_checks import ROWS
from stage_ep8_mix import plan
from test_ep8_proof import service_log, trial
from verify_ep8_act import recommend


class TestActivated(unittest.TestCase):
    def test_select(self):
        self.assertEqual(
            selection(DEFAULT), {1536: (True, 4), 8192: (True, 4), 16384: (True, 8)}
        )
        self.assertEqual(selection("8192f8"), {8192: (False, 8)})
        for spec in (
            "",
            "8192p2,8192p8",
            "16384p2",
            "12288p4",
            "1536p1",
            "1536x8",
            "8192p4 ",
            "8192p4,",
        ):
            with self.assertRaises(ValueError):
                selection(spec)
        with self.assertRaises(ValueError):
            plan("sm98", ["fx"], widths=DEFAULT)

    def test_recommend(self):
        records = [
            {
                "width": w,
                "rows": m,
                "baseline_us": 10,
                "trials": {
                    f"{w}p4": {"us": 8.0, "match": True},
                    f"{w}p8": {"us": 9.0, "match": True},
                },
            }
            for w in (1536, 8192, 16384)
            for m in ROWS
        ]
        self.assertEqual(recommend(records), "1536p4,8192p4,16384p4")
        records[0]["trials"]["1536p4"]["match"] = False
        records[-1]["trials"]["16384p4"]["us"] = 11.0
        records[-1]["trials"]["16384p8"]["match"] = False
        self.assertEqual(recommend(records), "1536p8,8192p4")
        with self.assertRaises(ValueError):
            recommend(records[:-1])

    def test_proof(self):
        t = trial()
        normal = read_flags(t, "256k")
        t["env"]["HY4_EP8_ACT"] = DEFAULT
        params = t["argv"]
        i = params.index("--compilation-config") + 1
        params[i] = json.dumps(dict(json.loads(params[i]), mode=3))
        meta = read_flags(t, "256k")
        lines = [service_log()]
        for pid in range(200, 208):
            lines.append(f"EP8_ACT_BOUND {pid} {DEFAULT}")
            for k, (precise, waves) in selection(DEFAULT).items():
                for r in ROWS:
                    lines.append(
                        f"EP8_ACT_CAPTURE {pid} {r} {k} {int(precise)} {waves}"
                    )
        log = "\n".join(lines)
        self.assertEqual(check_text(log, meta)["moe"], 328)
        for opts, content in [
            (normal, log),
            (meta, log[:-1] + "2"),
            (meta, "\n".join(lines[:-1])),
            (meta, log + "\n" + lines[-1]),
        ]:
            with self.assertRaises(ValueError):
                check_text(content, opts)

    @unittest.skipUnless(os.getenv("EP8_MIX_ROOT"), "requires the pinned W4A8 sources")
    def test_pinned(self):
        from stage_d8_peer import ROOT, checked
        from stage_ep8_events import LAUNCHERS

        work = Path(os.environ["EP8_MIX_ROOT"])
        for base in ("sm98", "lr98"):
            for combo in [[], ["index", "mask", "chain", "events", "score", "slots"]]:
                patches, extra, edit = plan(
                    base,
                    combo,
                    Path(os.environ["EP8_MIX_CORE"]) if combo else None,
                    widths=DEFAULT,
                )
                for name, (digest, fn) in patches.items():
                    source = checked(work / base / ROOT / name, digest).decode()
                    compile(fn(source), name, "exec")
                for name, data in extra.items():
                    compile(data, name, "exec")
                key = base + "ops"
                code = checked(
                    work / (key + "_candidate.py"), LAUNCHERS[key][0]
                ).decode()
                self.assertIn(DEFAULT, edit(code))
                compile(edit(code), key, "exec")

    @unittest.skipUnless(
        os.getenv("TRITON_INTERPRET") == "1", "requires Torch and Triton"
    )
    def test_fake(self):
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode

        package = types.ModuleType("_test_ep8_activation")
        package.__path__ = [str(Path(__file__).parent)]
        with patch.dict(sys.modules, {package.__name__: package}):
            module = importlib.import_module(package.__name__ + ".ep8_act_runtime")
            with FakeTensorMode():
                for k in (8192, 16384, 1536):
                    x = torch.empty(
                        (12, 3072 if k == 1536 else k), dtype=torch.bfloat16
                    )
                    q, s = module.activated(
                        x, None if k == 1536 else torch.empty_like(x), True, 4
                    )
                    self.assertEqual(q.shape, (12, k))
                    self.assertEqual(s.shape, (12, 1))
                    self.assertEqual((q.dtype, s.dtype), (torch.int8, torch.float32))
