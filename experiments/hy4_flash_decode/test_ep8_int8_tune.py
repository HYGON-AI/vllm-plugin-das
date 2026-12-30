# SPDX-License-Identifier: Apache-2.0
import unittest

import ep8_int8_tune as lt


class LtTests(unittest.TestCase):
    shape = (16384, 12, 3072)

    def test_default_and_all(self):
        header = f"hipBLASLt git version: {lt.VERSION}\n{lt.ARCH}\n"
        sample = (
            "  "
            + lt.spec(*self.shape)
            + ",32,30.55\n--Solution index: 78\n--kernel name: Cijk_I8BS_0\n"
        )
        text = (
            header
            + sample
            + sample.replace("30.55", "21.4")
            .replace("78\n", "97\n")
            .replace("BS_0", "BS_1")
        )
        out = lt.parse(text + sample, self.shape)
        self.assertEqual([e["id"] for e in out], [97, 78])
        for invalid in (
            text.replace("30.55", "nan"),
            text.replace("i32_r,bf16_r", "bf16_r,bf16_r"),
            text.replace(lt.ARCH, "gfx936"),
            text.replace("78\n", "97\n"),
            text.replace("--kernel name:", "wrong"),
            header,
        ):
            with self.assertRaises(ValueError):
                lt.parse(invalid, self.shape)

    def test_pt_layout(self):
        args = lt.benchargs("lt", self.shape, "all")
        for arg, val in (
            ("-m", 16384),
            ("-n", 12),
            ("-k", 3072),
            ("--stride_b", 12 * 3072),
            ("--scaleA", 2),
            ("--scaleB", 2),
        ):
            self.assertEqual(args[args.index(arg) + 1], str(val))
        row = {"shape": self.shape, "candidate": {"id": 112}}
        lines = lt.table([row]).splitlines()
        data = dict(zip(lines[1].split(","), lines[2].split(","), strict=True))
        self.assertEqual(data["solution_index"], "112")
        self.assertEqual(data["n"], "12")
        self.assertEqual(data["k"], "3072")
        self.assertEqual(data["CUs"], "64")
        for bad in ([], [row, row], [dict(row, shape=[3072, 32, 3072])]):
            with self.assertRaises(ValueError):
                lt.table(bad)

    def test_names(self):
        types = ["deepseek_sparse_attention"] * 12 + ["sliding_attention"] * 30
        sites = [{"n": m, "k": k, "calls": c} for (m, k), (_, c) in lt.WEIGHTS.items()]
        graph = {"ranks": 8, "int8_sites": 207, "sites": sites}
        self.assertEqual(len(lt.jobs(graph, [6, 12, 24, 48])), 40)
        names = [
            pair for s in lt.jobs(graph, [12]) for pair in lt.projection_names(s, types)
        ]
        self.assertEqual(len(names), 207)
        self.assertEqual(sum(map(len, names)), 249)
        self.assertIn(
            [
                "model.layers.1.mlp.shared_experts.gate_proj",
                "model.layers.1.mlp.shared_experts.up_proj",
            ],
            names,
        )
        with self.assertRaises(ValueError):
            lt.jobs(graph, [12, 12])
        with self.assertRaises(ValueError):
            lt.jobs(dict(graph, ranks=7), [12])
        with self.assertRaises(ValueError):
            lt.projection_names(self.shape, types[1:])

    def test_abba(self):
        a = {"us": 20, "digest": "same", "kernel": "orig"}
        b = {"us": 18, "digest": "same", "kernel": "tune"}
        row = {"shape": self.shape, "native": a, "candidate": b}
        got = lt.rank_candidate(row, [a, b, b, a])
        self.assertTrue(got["eligible"])
        self.assertEqual(got["saved_us"], 60)
        for failed in (dict(b, kernel="orig"), dict(b, digest="bad"), dict(b, us=20)):
            self.assertFalse(lt.rank_candidate(row, [a, b, failed, a])["eligible"])
        with self.assertRaises(ValueError):
            lt.rank_candidate(row, [a, b, b])
