# SPDX-License-Identifier: Apache-2.0
import unittest

from align_ep import global_gaps, match


class TestWindow(unittest.TestCase):
    def test_shifted(self):
        self.assertEqual(
            match(
                {
                    0: [101, 104, 201, 205, 301, 304],
                    1: [0, 3, 103, 106, 204, 207, 303, 306, 403, 406],
                },
                2,
            ),
            [{0: 0, 1: 1}, {0: 1, 1: 2}, {0: 2, 1: 3}],
        )

    def test_reject(self):
        for seq in (
            [0],
            [300, 304, 400, 404],
            [0, 2, 3, 5, 100, 102],
            [0, 2, 200, 201],
            [0, 2, 100, 99],
        ):
            with self.assertRaises(ValueError):
                match({0: [0, 2, 100, 102, 200, 202], 1: seq}, 2)

    def test_busy_peer(self):
        local = [
            {"cat": "kernel", "ts": 0, "dur": 100},
            {"cat": "kernel", "ts": 8000, "dur": 100},
        ]
        peer = [
            {"cat": "gpu_memcpy", "ts": 100, "dur": 4500},
            {"cat": "user_annotation", "ts": 0, "dur": 9000},
        ]
        self.assertEqual(
            global_gaps({0: local, 1: peer}, 0, 8100)["over_2ms_sum_ms"], 3.4
        )
        self.assertEqual(global_gaps({0: local, 1: peer}, 0, 7900)["over_2ms_count"], 0)
