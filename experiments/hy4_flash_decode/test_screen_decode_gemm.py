# SPDX-License-Identifier: Apache-2.0
import unittest

from screen_decode_gemm import eligible, int8_args, parse


class TestDecodeScreen(unittest.TestCase):
    def test_role(self):
        r = {
            "label": "SWA_out",
            "kind": "int8",
            "m": 32,
            "n": 3072,
            "k": 4096,
            "kernels": ["unknown"],
        }
        self.assertFalse(eligible(r))
        r["kernels"] = [
            "Cijk_Alik_Bljk_I8BS_MT64x32x128_TT4_2_WG16_16_1_MFWGS256_WGM1_bias_channelwise"
        ]
        self.assertTrue(eligible(r))
        r["k"] = 3072
        with self.assertRaises(ValueError):
            eligible(r)

    def test_transpose(self):
        args = int8_args(32, 4096, 3072)
        self.assertEqual(
            [args[args.index(k) + 1] for k in ("-m", "-n", "-k")],
            ["4096", "32", "3072"],
        )

    def test_solutions(self):
        self.assertEqual(
            parse(
                "T,N,0,1,32.0\n--Solution index: 8\nT, N,1,17.5\n--Solution index: 5\n"
            ),
            [(17.5, 5), (32.0, 8)],
        )
