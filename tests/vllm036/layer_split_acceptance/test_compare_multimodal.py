# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the evidence required by the eight-card comparison."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_multimodal as mm


def result():
    rows = {k: dict(prompt_sha256=v, tokens=[1], answer=mm.EXPECTED[k], finish="stop")
            for k, v in mm.PROMPTS.items()}
    rows["tail4"] = dict(prompt_len=32772, image_span=[32497, 32771], image_tokens=274,
                         tokens=[2], prompt_sha256="tail", answer="red", finish="length")
    return dict(rows=rows, steps={"mixed_text": [{"a": 759, "b": 737}],
                                  "tail4": [{"c": 32768}, {"c": 4}, {"c": 1}]})


class ComparisonTest(unittest.TestCase):
    def test_inputs_and_topology(self):
        self.assertEqual(set(mm.messages()), set(mm.PROMPTS))
        self.assertEqual(list(mm.MODES), ["dp8", "replicated", "split_sync", "split_async"])
        for mode, (width, split, async_) in mm.MODES.items():
            options = mm.options(mode)
            self.assertEqual(options["prefill_context_parallel_size"], width)
            self.assertEqual(options["async_scheduling"], async_)
            self.assertEqual("hcu_layer_split" in options["additional_config"], split)
            self.assertFalse(options["enable_prefix_caching"])

    def test_requires_same_step_and_same_request(self):
        run = result()
        self.assertEqual(mm.verify(run), [])
        run["steps"]["mixed_text"] = [{"a": 759}, {"b": 737}]
        run["steps"]["tail4"][1] = {"b": 4}
        self.assertEqual(len(mm.verify(run)), 2)

    def test_rejects_incorrect_span_prompt_and_truncation(self):
        run = result()
        run["rows"]["tail4"]["image_span"] = [32494, 32768]
        run["rows"]["ocr"]["prompt_sha256"] = "changed"
        run["rows"]["mixed_text"]["finish"] = "length"
        self.assertEqual(len(mm.verify(run)), 3)

    def test_shared_ocr_error_is_separate_from_pcp_difference(self):
        baseline = result()
        baseline["rows"]["ocr"].update(answer="5933", tokens=[59, 33])
        runs = {mode: deepcopy(baseline) for mode in mm.MODES}
        runs["split_async"]["rows"]["ocr"].update(answer="5993", tokens=[59, 93])
        runs["split_sync"]["rows"]["mixed_image"]["tokens"] = [7]
        report = mm.compare(runs)
        self.assertEqual(report["replicated"]["wrong_answers"], ["ocr"])
        self.assertEqual(report["replicated"]["differs_from_dp8"], [])
        self.assertEqual(report["split_async"]["wrong_answers"], [])
        self.assertEqual(report["split_async"]["differs_from_dp8"], ["ocr"])
        self.assertEqual(report["split_sync"]["differs_from_dp8"], ["mixed_image"])


if __name__ == "__main__":
    unittest.main()
