# SPDX-License-Identifier: Apache-2.0
"""Exercise the verification controller with CPU tensors and no GPU context."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import ep8_tail_checks as m

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Requires torch for the CPU oracle")
class TestVerify(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        for holder in (
            patch.dict(
                os.environ,
                HY4_EP8_CHECK_ROOT=root.name,
                DG_HY41_EP8_TAIL="5",
                DG_HY41_EP8_COOP_A="1",
            ),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.distributed, "all_reduce"),
        ):
            self.reduce = holder.start()
            self.addCleanup(holder.stop)
        self.plan = torch.arange(511, -1, -1)
        self.x = torch.ones((48, 1536), dtype=torch.bfloat16)
        self.logical = torch.arange(48 * 16).reshape(48, 16) % 512
        self.w = torch.full_like(self.logical, 1 / 16, dtype=torch.float32)
        self.ep = SimpleNamespace(world_size=8, rank_in_group=0, device_group=object())
        self.calls = []
        self.runner = SimpleNamespace(
            _probe_layer="layers.1.mlp.experts", run=self.run_one
        )
        self.bad = None

    def run_one(self, x, i, w, *, wire):
        variant = os.environ["DG_HY41_EP8_TAIL"]
        mask, p = wire
        self.assertIs(p, self.plan)
        self.calls.append((variant, x.shape[0], int(mask.sum())))
        if self.bad == "raise" and variant == "3":
            raise ValueError("interrupted")
        y = (x * mask).clone()
        if self.bad == "value" and variant == "5" and len(x) == 42:
            y[0, 1] = 3
        if self.bad == "nonfinite":
            y[0, 2] = float("inf")
        return y

    def qualify(self):
        m.qualify(self.runner, self.ep, self.plan, self.x, self.logical, self.w)

    def test_all(self):
        for r in range(8):
            self.ep.rank_in_group = r
            self.calls.clear()
            self.qualify()
            self.assertEqual(os.environ["DG_HY41_EP8_TAIL"], "5")
            report = json.loads((self.folder / f"ep{r}.jsonl").read_text())
            self.assertEqual(report["kind"], "qualified")
            counts = [*m.ROWS, 6 if r == 0 else 0, 12, 16, 36 - 3 * r, 48, 0]
            self.assertEqual(
                self.calls,
                [
                    (v, n, c)
                    for v in ("3", "5")
                    for (n, _), c in zip(m.CASES, counts, strict=True)
                ],
            )
            self.assertIs(self.reduce.call_args.kwargs["group"], self.ep.device_group)

    def test_abort(self):
        for self.bad in ("value", "raise", "nonfinite"):
            with self.assertRaises((RuntimeError, ValueError)):
                self.qualify()
            self.assertEqual(os.environ["DG_HY41_EP8_TAIL"], "5")
            self.assertEqual(list(self.folder.iterdir()), [])

    def test_other_rank_mismatch(self):
        def fail_remote(flags, **kwargs):
            flags[0] = 0

        self.reduce.side_effect = fail_remote
        with self.assertRaisesRegex(RuntimeError, "spread"):
            self.qualify()
        self.assertEqual(list(self.folder.iterdir()), [])
