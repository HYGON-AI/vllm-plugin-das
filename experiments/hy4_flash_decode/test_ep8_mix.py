# SPDX-License-Identifier: Apache-2.0
import json
import os
from itertools import combinations
from pathlib import Path
from unittest import TestCase, skipUnless

from ep8_proof import check_text, read_flags
from stage_d8_peer import ROOT, checked
from stage_ep8_events import LAUNCHERS
from stage_ep8_mix import OPTIONS, merge, plan
from test_ep8_proof import service_log, trial


class Combined(TestCase):
    def test_merge(self):
        f1 = ({"test.py": ("aa", str.lower)}, {"impl.py": "pass"}, str.strip)
        f2 = ({"test.py": ("aa", lambda s: s + "X")}, {}, str.upper)
        ops, files, cli = merge([f1, f2])
        self.assertEqual(ops["test.py"][0], "aa")
        self.assertEqual(ops["test.py"][1]("A"), "aX")
        self.assertEqual(files, {"impl.py": "pass"})
        self.assertEqual(cli(" test "), "TEST")
        for clash in [
            ({"test.py": ("bb", str)}, {}, str),
            ({"impl.py": ("aa", str)}, {}, str),
            ({}, {"test.py": ""}, str),
            f1,
        ]:
            with self.assertRaises(ValueError):
                merge([f1, clash])
        for pair in [
            ("sm98", []),
            ("sm98", ["chain"]),
            ("sm98", ["mask", "mask"]),
            ("lr98", ["other"]),
            ("x", ["mask"]),
        ]:
            with self.assertRaises(ValueError):
                plan(*pair)

    def test_ids(self):
        t = trial()
        sample = service_log()
        markers = "".join(f"EP8_IDS_BOUND {rank}\n" for rank in range(8))
        with self.assertRaises(ValueError):
            check_text(markers + sample, read_flags(t, "256k"))
        t["env"]["HCU_HY4_FLASH_PACKED_TOKEN_IDS"] = "1"
        f = read_flags(t, "256k")
        self.assertTrue(f["packed_ids"])
        with self.assertRaises(ValueError):
            check_text(markers[16:] + sample, f)
        self.assertEqual(328, check_text(markers + sample, f)["moe"])
        t["env"]["HCU_HY4_FLASH_PACKED_TOKEN_IDS"] = "2"
        with self.assertRaises(ValueError):
            read_flags(t, "256k")

    def test_fx(self):
        t = trial()
        args = t["argv"]
        idx = args.index("--compilation-config") + 1
        old = json.loads(args[idx])
        comp = dict(old, backend="eager", mode=3, custom_ops=["none"])
        args[idx] = json.dumps(comp)
        with self.assertRaises(ValueError):
            read_flags(t, "256k")
        t["env"].update(HY4_EP8_FX="1", VLLM_USE_AOT_COMPILE="0")
        info = read_flags(t, "256k")
        self.assertTrue(info["fx"])
        sample = service_log()
        example = "compilation_config={'mode': 3, 'backend': 'eager'}\n"
        self.assertEqual(check_text(example + sample, info)["moe"], 328)
        for wrong in (
            "",
            example.replace("eager", "inductor"),
            example + example.replace("eager", "inductor"),
        ):
            with self.assertRaises(ValueError):
                check_text(wrong + sample, info)
        for k, value in [
            ("mode", 0),
            ("cudagraph_mode", "NONE"),
            ("custom_ops", ["all"]),
            ("backend", "inductor"),
        ]:
            args[idx] = json.dumps(dict(comp, **{k: value}))
            with self.assertRaises(ValueError):
                read_flags(t, "256k")
        args[idx] = json.dumps(comp)
        args.append("--enforce-eager")
        with self.assertRaises(ValueError):
            read_flags(t, "256k")

    @skipUnless(
        os.getenv("EP8_MIX_ROOT") and os.getenv("EP8_MIX_CORE"),
        "needs local pinned sources",
    )
    def test_source_subsets(self):
        root = Path(os.environ["EP8_MIX_ROOT"])
        core = Path(os.environ["EP8_MIX_CORE"])
        compiled = set()
        for base in ("sm98", "lr98"):
            for n in range(1, len(OPTIONS) + 1):
                for choices in combinations(OPTIONS, n):
                    if sum(name.startswith("api") for name in choices) > 1:
                        with self.assertRaises(ValueError):
                            plan(base, choices, core if "chain" in choices else None)
                        continue
                    patches, extra, cli = plan(
                        base, choices, core if "chain" in choices else None
                    )
                    for name, (pin, fx) in patches.items():
                        code = fx(checked(root / base / ROOT / name, pin).decode())
                        if code not in compiled:
                            compile(code, name, "exec")
                            compiled.add(code)
                    for name, code in extra.items():
                        if code not in compiled:
                            compile(code, name, "exec")
                            compiled.add(code)
                    for name, (sha, _) in LAUNCHERS.items():
                        if not name.startswith(base) or (
                            "score" in choices and "long" in name
                        ):
                            continue
                        script = cli(
                            checked(root / (name + "_candidate.py"), sha).decode()
                        )
                        compile(script, name, "exec")
                        self.assertEqual(
                            '"backend": "eager"' in script, "fx" in choices
                        )
                        self.assertEqual(
                            "HY4_EP8_SAMPLE_EVENTS" in script, "events" in choices
                        )
