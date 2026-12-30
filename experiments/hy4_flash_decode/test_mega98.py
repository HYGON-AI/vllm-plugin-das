# SPDX-License-Identifier: Apache-2.0
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ep8_tail_checks as m
from stage_mega98 import launcher, replace_runtime


class TestTailAudit(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        with patch.dict(os.environ, HY4_EP8_CHECK_ROOT=str(self.path)):
            for r in range(8):
                for layer in range(1, 42):
                    name = f"language_model.model.layers.{layer}.mlp.experts"
                    m.log(r, name, "qualified", m.CASES)
                    for s in reversed(m.ROWS):
                        m.capture(r, name, s)
        self.last = self.path / "ep7.jsonl"
        self.log = self.last.read_text().splitlines()

    def test_all(self):
        self.assertEqual(
            m.audit(self.path),
            {
                "ranks": 8,
                "layers": 41,
                "cases": 14,
                "capture_rows": [6, 12, 18, 24, 30, 36, 42, 48],
            },
        )
        with self.assertRaises(ValueError):
            m.audit(self.path, capture_rows=[7])

    def test_incomplete(self):
        for data in [
            self.log[:-1],
            self.log[:-9],
            self.log + [self.log[-1]],
            self.log[1:],
            [self.log[1], self.log[0]] + self.log[2:],
        ]:
            self.last.write_text("\n".join(data))
            with self.assertRaises(ValueError):
                m.audit(self.path)
        self.last.unlink()
        with self.assertRaises(FileNotFoundError):
            m.audit(self.path)

    def test_drift(self):
        for field, value in [
            ("rank", 0),
            ("layer", "layers.0.mlp.experts"),
            ("kind", "passed"),
            ("variant", 3),
            ("rows", m.CASES[:-1]),
        ]:
            sample = json.loads(self.log[0])
            sample[field] = value
            self.last.write_text("\n".join([json.dumps(sample), *self.log[1:]]))
            with self.assertRaises(ValueError):
                m.audit(self.path)


class TestLaunch(unittest.TestCase):
    def test_unknown_source(self):
        for src in (
            "",
            "_C.__file__ == '/foo/sm94/deepgemm/mega/_C.cpython-312-x86_64-linux-gnu.so'",
        ):
            with self.assertRaises(ValueError):
                replace_runtime(src)

    def test_native_only_disables_metadata(self):
        base = """def example():
    p.add_argument("--dp8-engram", action="store_true")
    argv=["--max-num-active-seqs", str(args.seqs)]
    env.update(HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1",VLLM_HCU_USE_CUSTOM_OPS="1")
    if args.profile:
        env["HIP_GRAPH_ACCUMULATE_DISPATCH"]="0"
"""
        native = launcher(base, False)
        shared = launcher(base, True)
        self.assertEqual(
            native,
            shared.replace(
                'HY41_D8_LOCAL_SUM="1",HCU_HY4_FLASH_DP_METADATA_SHM="1"',
                'HY41_D8_LOCAL_SUM="0",HCU_HY4_FLASH_DP_METADATA_SHM="0"',
            ),
        )
        for flag in (
            'VLLM_HCU_USE_CUSTOM_OPS="1"',
            "DG_HY41_EP8_TAIL=str(args.ep8_tail)",
            "HY4_EP8_CHECK_ROOT",
            "HIP_GRAPH_ACCUMULATE_DISPATCH",
        ):
            self.assertIn(flag, native)
        with self.assertRaises(ValueError):
            launcher("def example(): pass", True)
