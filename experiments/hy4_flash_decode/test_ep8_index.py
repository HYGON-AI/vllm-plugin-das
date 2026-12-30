# SPDX-License-Identifier: Apache-2.0
"""Test the EP8 IndexPool admission rules and replay the kernel on the CPU."""

import hashlib
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from ep8_index_plan import params
from ep8_proof import check_text, read_flags
from ep8_tail_checks import ROWS
from stage_ep8_index import PINS
from test_ep8_proof import service_log, trial


class TestIndex(unittest.TestCase):
    def test_policy(self):
        p = {"rope_theta": 10000000, "mrope_section": [12, 10, 10]}
        m = Obj(
            rope_dim=64,
            rope_parameters=p,
            num_heads=16,
            ratio=4,
            use_mx_scales=False,
            max_model_len=262144,
        )
        self.assertEqual(params(m, 12), 10000000.0)
        for attr, value in {
            "num_heads": 32,
            "ratio": 8,
            "use_mx_scales": True,
            "max_model_len": 50000,
            "rope_dim": 32,
        }.items():
            self.assertIsNone(params(Obj(**(vars(m) | {attr: value})), 6))
        for n in [0, 7, 49, 96]:
            self.assertIsNone(params(m, n))
        for attr, val in {
            "rope_type": "yarn",
            "mrope_interleaved": False,
            "mrope_section": [8, 12, 12],
            "rope_theta": 10000,
        }.items():
            m.rope_parameters = p | {attr: val}
            self.assertIsNone(params(m, 6))

    def test_proof(self):
        t = trial()
        prev = read_flags(t, "256k")
        t["env"]["HY4_EP8_INDEX_FUSED"] = "1"
        info = read_flags(t, "256k")
        lines = [
            f"EP8_INDEX_CAPTURE {pid} {m} {op}"
            for pid in range(8)
            for m in ROWS
            for op in ("query", "keys")
        ]
        log = service_log() + "\n" + "\n".join(lines)
        self.assertEqual(check_text(log, info)["moe"], 328)
        with self.assertRaises(ValueError):
            check_text(log, prev)
        with self.assertRaises(ValueError):
            check_text(log.replace(lines[5], ""), info)


@unittest.skipUnless(
    os.environ.get("TRITON_INTERPRET") == "1" and os.environ.get("EP8_INDEX_BASE"),
    "CPU interpreter and pinned EP8 sources required",
)
class TestIndexTransform(unittest.TestCase):
    def test_packed(self):
        import torch
        import triton
        import triton.language as tl

        base = Path(os.environ["EP8_INDEX_BASE"])
        self.assertEqual(
            hashlib.sha256((base / "indexpool_triton.py").read_bytes()).hexdigest(),
            PINS["indexpool_triton.py"],
        )
        helper = types.ModuleType("vllm.triton_utils")
        helper.triton, helper.tl = triton, tl
        pkg = types.ModuleType("test_ep8_pkg")
        pkg.__path__ = [str(Path(__file__).parent), str(base)]
        with patch.dict(
            sys.modules, {"test_ep8_pkg": pkg, "vllm.triton_utils": helper}
        ):
            op = importlib.import_module("test_ep8_pkg.ep8_index_op")
            baseline = importlib.import_module("test_ep8_pkg.indexpool_triton")
        torch.manual_seed(301229)
        inv = 1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)

        def ref(x, p):
            ax = torch.arange(32) % 3
            ax[30:] = 0
            fr = p[ax].T.float() * inv if p.ndim == 2 else p.float()[:, None] * inv
            if x.ndim == 3:
                fr = fr[:, None, :]
            c, s = fr.cos(), fr.sin()
            a = x[..., 64::2].float()
            b = x[..., 65::2].float()
            rot = torch.cat((a * c + (-b) * s, b * c + a * s), -1)
            return baseline.fwht_quantize_triton(
                torch.cat((x[..., :64], rot.bfloat16()), -1).reshape(-1, 128)
            )

        for n in (2, 6, 12):
            coords = torch.randint(-1, 328000, (3, n + 2))[:, :n]
            p = coords[0] if n == 2 else coords
            cs = op.trig(p, inv)
            x = torch.randn(n, 16, 128, dtype=torch.bfloat16)
            y, sc = op.query(x, cs)
            refy, refsc = ref(x, p)
            self.assertTrue(torch.equal(y.view(torch.uint8), refy.view(torch.uint8)))
            self.assertTrue(torch.equal(sc, refsc))
            x = torch.randn(n, 128, dtype=torch.bfloat16)
            raw = torch.randint(0, 256, (5, 16384), dtype=torch.uint8)
            expected = raw.clone()
            cache = raw[:, 512 : 512 + 8448].view(5, 64, 132)
            table = torch.arange(5, dtype=torch.int32)[None].repeat(2, 1)
            owner = torch.arange(n, dtype=torch.int32) % 2
            group = torch.arange(n, dtype=torch.int64) * 17
            live = group % 3 != 1
            op.keys(x, cs, cache, table, owner, group, live)
            refy, refsc = ref(x, p)
            for i in range(n):
                if live[i]:
                    a, b = divmod(int(group[i]), 64)
                    expected[a, 512 + 128 * b : 640 + 128 * b] = refy[i].view(
                        torch.uint8
                    )
                    expected[a, 512 + 8192 + 4 * b : 512 + 8196 + 4 * b] = refsc[
                        i : i + 1
                    ].view(torch.uint8)
            self.assertTrue(torch.equal(raw, expected))
