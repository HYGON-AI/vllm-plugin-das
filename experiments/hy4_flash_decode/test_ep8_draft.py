# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace as N

from ep8_draft_heads import ROWS, accepts
from ep8_proof import check_text, read_flags
from test_ep8_proof import service_log, trial
from verify_ep8_draft import layout


class Arr:
    def __init__(self, shape, dtype="bf", kind=None, offset=0):
        self.device = 0
        self.shape = shape
        self.dtype = dtype
        self.ndim = len(shape)
        self.dense = True
        self.offset = offset
        self.strides = kind or (1,) * len(shape)

    def storage_offset(self):
        return self.offset

    def is_contiguous(self):
        return self.dense

    def stride(self, i):
        return self.strides[i]


def sample(m=12):
    return (
        N(
            _ep8_draft_id=1,
            _hcu_small_head_device=0,
            fp8_decode_padded_heads=64,
            softmax_scale=0.0625,
            sinks=Arr((32,), "f"),
        ),
        Arr((1, m, 32, 576)),
        Arr((256, 64, 656), "u", (41984, 656, 1)),
        Arr((1, m, 2176), "i"),
        N(int32="i", uint8="u", float32="f", bfloat16="bf"),
    )


class Draft32(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(ROWS, tuple(range(6, 49, 6)))
        for m in ROWS:
            self.assertTrue(accepts(*sample(m)))
        for m in (0, 1, 5, 10, 49, 54):
            self.assertFalse(accepts(*sample(m)))
        for i, attr, value in [
            (0, "_ep8_draft_id", 5),
            (0, "sinks", None),
            (0, "softmax_scale", 1.0),
            (0, "_hcu_small_head_device", None),
            (1, "shape", (1, 12, 64, 576)),
            (1, "offset", 2),
            (2, "strides", (41984, 656, 2)),
            (2, "dtype", "bf"),
            (2, "shape", (256, 64, 608)),
            (3, "dense", False),
            (3, "device", 1),
            (3, "shape", (1, 12, 2048)),
            (3, "dtype", "f"),
        ]:
            s = sample()
            setattr(s[i], attr, value)
            self.assertFalse(accepts(*s), (i, attr))

    def test_markers(self):
        t = trial()
        off = read_flags(t, "256k")
        t["env"]["HY4_EP8_DRAFT_HEADS"] = "32"
        on = read_flags(t, "256k")
        records = [service_log()] + [
            f"EP8_DRAFT_HEADS {pid} {layer} {rows} 2176 32 41984"
            for pid in range(8)
            for layer in range(5)
            for rows in ROWS
        ]
        text = "\n".join(records)
        self.assertEqual(check_text(text, on)["moe"], 328)
        for x in (
            "\n".join(records[:-1]),
            text + "\n" + records[-1],
            text.replace("2176 32", "2176 64", 1),
            text.replace(" 2176 ", " 2048 ", 1),
        ):
            with self.assertRaises(ValueError):
                check_text(x, on)
        with self.assertRaises(ValueError):
            check_text(text, off)
        t["env"]["FLASH_MLA_FP8_FIXED_SPLITS"] = "1"
        with self.assertRaises(ValueError):
            read_flags(t, "256k")

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "CPU Torch")
    def test_layout(self):
        import torch

        torch.manual_seed(76)
        for m in ROWS:
            for name in ("full", "short", "holes", "permuted", "padding"):
                idx = layout(torch, m, 256, "cpu", name)
                self.assertEqual(idx.shape, (1, m, 2176))
                self.assertEqual(idx.dtype, torch.int32)
                self.assertTrue((idx >= -1).all() and (idx < 256 * 64).all())
                self.assertTrue((idx[:, :, 2054:] == -1).all())
                self.assertTrue((idx[:, :, :2048] < (256 - 8) * 64).all())
                actual = (idx[0, :, 2048:] != -1).sum(1)
                expected = torch.arange(m) % 6 + 1
                if name == "padding":
                    expected[-1] = 0
                    self.assertTrue((idx[0, -1, :] == -1).all())
                self.assertTrue(torch.equal(expected, actual))
