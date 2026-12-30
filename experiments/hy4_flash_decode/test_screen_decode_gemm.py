# SPDX-License-Identifier: Apache-2.0
import unittest

from probe_decode_gemm import validate_trace
from screen_decode_gemm import eligible, int8_args, native_types, parse


class TestDecodeScreen(unittest.TestCase):
    def test_missing_replay(self):
        events = []
        for i in range(16):
            events.append(
                {"name": "hipGraphLaunch", "ph": "X", "args": {"correlation": i}}
            )
            events.append({"cat": "kernel", "name": "gemm", "args": {"correlation": i}})
        self.assertEqual(validate_trace(events), ["gemm"])
        with self.assertRaises(ValueError):
            validate_trace(events[:-1])
        with self.assertRaises(ValueError):
            validate_trace(events[:-2])

    def test_lm_head(self):
        rec = {
            "label": "lm_head",
            "m": 8,
            "n": 30208,
            "k": 3072,
            "kind": "bf16_f32",
            "kernels": ["Cijk_Alik_Bljk_BSS_BH_MT256x128x16_SE_AMAS3"],
        }
        for m in (8, 32):
            rec["m"] = m
            self.assertTrue(eligible(rec))
        self.assertEqual(native_types(rec["kind"]), ("bf16_r", "f32_r"))
        self.assertEqual(native_types("bf16"), ("bf16_r", "bf16_r"))
        rec["kind"] = "bf16"
        with self.assertRaises(ValueError):
            eligible(rec)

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

    def test_router(self):
        r = {
            "label": "router_fp32",
            "m": 32,
            "n": 512,
            "k": 3072,
            "kind": "fp32",
            "kernels": ["Cijk_Alik_Bljk_SB_MT32x16x16_SE_AMAS3_BW", "Cijk_S_PostGSU"],
        }
        self.assertTrue(eligible(r))
        r["kernels"] = ["Cijk_Alik_Bljk_SB_MT16x16x32_SE_AMAS3_BW"]
        self.assertFalse(eligible(r))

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
