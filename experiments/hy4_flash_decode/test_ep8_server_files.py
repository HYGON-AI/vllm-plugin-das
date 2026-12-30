# SPDX-License-Identifier: Apache-2.0
"""Validate real staged launcher manifests on CPU. No server or GPU is started."""

import hashlib
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest import TestCase, skipUnless

from ep8_proof import check_sources, read_flags
from stage_d8_peer import ROOT, checked
from stage_ep8_events import LAUNCHERS
from stage_ep8_mix import plan


class ServerFiles(TestCase):
    def test_distinct_frontends(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            src = work / "private"
            for count in (1, 8):
                root = (
                    (work / "eval/experiments/hy4_flash_decode")
                    if count == 1
                    else src / ROOT
                )
                root.mkdir(parents=True)
                manifest = {}
                for name in (
                    "local_route.py",
                    "serve.py" if count == 1 else "ep8_frontend.py",
                ):
                    (root / name).write_text(name)
                    manifest[name] = hashlib.sha256(name.encode()).hexdigest()
                check_sources(work, src, manifest, count)
                with self.assertRaises(ValueError):
                    check_sources(work, src, manifest, 8 if count == 1 else 1)
                (root / "local_route.py").write_text("changed")
                with self.assertRaises(ValueError):
                    check_sources(work, src, manifest, count)

    @skipUnless(os.getenv("EP8_MIX_ROOT"), "Requires the pinned EP8 host recipes")
    def test_planned_trials(self):
        source = Path(os.environ["EP8_MIX_ROOT"])
        for key, (digest, _) in LAUNCHERS.items():
            b = key[:4]
            long = "long" in key
            for cap in (48, 128):
                with TemporaryDirectory() as tmp:
                    root = Path(tmp).resolve()
                    src = root / "candidate"
                    (src / ROOT).mkdir(parents=True)
                    _, extra, patch = plan(b, ["ids", "api8", "vote"], ceiling=cap)
                    for name, text in extra.items():
                        (src / ROOT / name).write_text(text)
                    name = key + "_candidate.py"
                    (root / name).write_text(
                        patch(checked(source / name, digest).decode())
                    )
                    make = runpy.run_path(str(root / name))["make"]
                    (root / "config.json").write_text(
                        json.dumps({"text_config": {"model_type": "hy_v4_flash"}})
                    )
                    cfg = Obj(
                        budget=128,
                        devices="0,1,2,3,4,5,6,7",
                        dp=8,
                        dp8_engram=True,
                        draft_sample="greedy",
                        drafts=5,
                        ep=True,
                        ep8_active=2,
                        ep8_count=False,
                        ep8_map=None,
                        ep8_tail=5,
                        fraction=0.9,
                        model=root,
                        offload=False,
                        port=34510,
                        private_engram=False,
                        profile=False,
                        queue_extra=8,
                        run=root / "tmp",
                        seqs=8,
                        src=src,
                        start=False,
                        stripe_new=True,
                        tokenizer=root,
                        tp=1,
                    )
                    make(cfg)
                    t = json.loads((cfg.run / "trial.json").read_text())
                    check_sources(root, src, t["replay_sources"], 8)
                    flags = read_flags(t, "1m" if long else "256k")
                    self.assertEqual(
                        (flags["api_count"], flags["admission"], flags["per_dp"]),
                        (8, cap, 2),
                    )
                    self.assertTrue(flags["vote"] and flags["packed_ids"])
