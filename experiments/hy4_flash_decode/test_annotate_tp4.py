# SPDX-License-Identifier: Apache-2.0
import unittest
from collections import Counter

from annotate_tp4 import check_draft_count, classify, source_sequence


class TestTraceMap(unittest.TestCase):
    def test_draft_visibility(self):
        for count in (5, 20):
            self.assertEqual(check_draft_count(count, None), count)
            self.assertEqual(check_draft_count(count, count), count)
        for count, prev in [(19, None), (20, 5), (5, 20), (0, None)]:
            with self.assertRaises(ValueError):
                check_draft_count(count, prev)

    def test_graph(self):
        names = ["embedding", "rocm_unquantized_gemm", "int8_scaled_mm_func"]
        for layer in range(1, 42):
            if layer % 10 == 1 and layer < 41:
                names += ["linear"] * 5
            names += ["int8_scaled_mm_func", "moe_forward", "int8_scaled_mm_func"]
        graph = "# no op\n" + "\n".join(
            f'x: "bf16[s18, {1536 if op == "moe_forward" else 3072}]" = torch.ops.vllm.all_reduce({op}_{i}, group_name="tp:0")'
            for i, op in enumerate(names)
        )
        signature = source_sequence(graph)
        roles = [classify(i, signature) for i in range(146)]
        self.assertEqual(Counter(roles)["MoE routed"], 41)
        self.assertEqual(Counter(roles)["Engram"], 20)
        self.assertEqual(roles[28], "MoE shared")
        with self.assertRaises(ValueError):
            classify(0, signature[:-1])
        signature[1] = (1536, "moe_forward")
        with self.assertRaises(ValueError):
            classify(0, signature)
