# SPDX-License-Identifier: Apache-2.0
import unittest

from stage_d8_tuned import select
from stage_tp_gemm import install


class StageGemmTest(unittest.TestCase):
    def setUp(self):
        self.item = {
            "op": "router",
            "m": 96,
            "n": 512,
            "k": 3072,
            "exact": True,
            "checks": 164,
            "layers": 41,
            "layout": "NN",
            "solution": 100,
            "new": 12,
            "old": 15,
        }

    def test_no_wide_default(self):
        self.assertEqual(select([self.item]), {})
        self.assertEqual(
            select([self.item], allowed={96}), {("router", 96): (512, 3072, "NN", 100)}
        )

    def test_validate(self):
        for bad in [
            {"m": 192},
            {"m": 0},
            {"checks": 163},
            {"n": 480},
            {"k": 512},
            {"exact": False},
            {"solution": 0},
            {"solution": True},
            {"new": 14.8},
            {"new": 0},
            {"layout": "NT"},
            {"op": "qkv"},
            {"layers": 40},
        ]:
            with self.subTest(bad=bad):
                self.assertFalse(select([self.item | bad], allowed={96, 192, 0}))

    def test_qualified(self):
        items = [
            self.item,
            self.item | {"new": 11, "solution": 101},
            self.item | {"new": 2, "solution": 102, "exact": False},
        ]
        self.assertEqual(select(items, allowed={96})["router", 96][-1], 101)

    def test_anchor(self):
        code = (
            "class Model:\n    def verify_loaded_parts(self) -> None:\n        pass\n"
        )
        result = install(code)
        compile(result, "test", "exec")
        self.assertEqual(result.count("bind(self.layers)"), 1)
        for invalid in ["class Model: pass", code * 2]:
            with self.assertRaises(ValueError):
                install(invalid)
