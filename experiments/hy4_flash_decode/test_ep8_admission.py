# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless

from ep8_proof import check_text, read_flags
from stage_d8_peer import ROOT, checked
from stage_ep8_admission import BASE, WIDE
from stage_ep8_events import LAUNCHERS
from stage_ep8_mix import plan
from test_ep8_proof import service_log, trial


class MixedGraphs(TestCase):
    def test_record(self):
        for ceiling, sizes in ((48, BASE), (128, WIDE)):
            t = trial()
            idx = t["argv"].index("--compilation-config") + 1
            source = json.loads(t["argv"][idx])
            t["env"]["HY4_EP8_ADMISSION"] = str(ceiling)
            t["argv"][idx] = json.dumps(dict(source, cudagraph_capture_sizes=sizes))
            flags = read_flags(t, "256k")
            self.assertEqual(flags["admission"], ceiling)
            log = service_log()
            lines = [f"EP8_ADMISSION_BOUND {i} {ceiling}\n" for i in range(8)]
            self.assertEqual(check_text("".join(lines) + log, flags)["moe"], 328)
            for bad in (lines[1:], lines + ["EP8_ADMISSION_BOUND 0 60\n"]):
                with self.assertRaises(ValueError):
                    check_text("".join(bad) + log, flags)
            for invalid in (sizes[:-1], sizes + [999]):
                t["argv"][idx] = json.dumps(
                    dict(source, cudagraph_capture_sizes=invalid)
                )
                with self.assertRaises(ValueError):
                    read_flags(t, "256k")
        with self.assertRaises(ValueError):
            plan("sm98", [], ceiling=64)

    @skipUnless(os.getenv("EP8_MIX_ROOT"), "Needs pinned plugin")
    def test_admission_build(self):
        root = Path(os.environ["EP8_MIX_ROOT"])
        for base in ["lr98", "sm98"]:
            for n in [48, 128]:
                for features in [
                    [],
                    ["ids", "api8", "vote"],
                    ["events", "ids", "fx", "api8", "mask"],
                ]:
                    changes, _, cli = plan(base, features, ceiling=n)
                    for filename, (sha, patch) in changes.items():
                        result = patch(
                            checked(root / base / ROOT / filename, sha).decode()
                        )
                        compile(result, filename, "exec")
                    for name, (sha, _) in LAUNCHERS.items():
                        if name.startswith(base):
                            text = cli(
                                checked(root / (name + "_candidate.py"), sha).decode()
                            )
                            compile(text, name, "exec")
                            self.assertIn(f'env["HY4_EP8_ADMISSION"]="{n}"', text)
                            self.assertEqual("set(range(54,97,6))" in text, n == 128)
