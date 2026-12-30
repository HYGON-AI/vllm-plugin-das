# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from ep8_proof import check_text, read_flags


def trial():
    base = {
        "api-server-count": 1,
        "tensor-parallel-size": 1,
        "data-parallel-size": 8,
        "max-num-seqs": 8,
        "max-num-active-seqs": 2,
        "max-num-batched-tokens": 128,
        "max-model-len": 262144,
        "additional-config": "{}",
        "speculative-config": json.dumps(
            {
                "method": "dfly",
                "draft_sample_method": "greedy",
                "num_speculative_tokens": 5,
                "rejection_sample_method": "synthetic",
                "synthetic_acceptance_length": 4.4575,
            }
        ),
        "compilation-config": json.dumps(
            {
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": list(range(6, 49, 6)),
            }
        ),
    }
    args = ["--enable-expert-parallel", "--enable-prefix-caching"]
    for k, v in base.items():
        args.extend(["--" + k, str(v)])
    return {
        "tp": 1,
        "ep": 8,
        "dp": 8,
        "cards": 8,
        "argv": args,
        "env": {
            "HY4_EP8_TARGET": "5",
            "HCU_HY4_FLASH_DP_METADATA_SHM": "1",
            "HY4_EP8_LIVE": "1",
            "DG_HY41_EP8_TAIL": "5",
            "DG_HY41_EP8_COOP_A": "1",
            "DG_HY41_EP8_DIRECT": "1",
            "VLLM_HCU_USE_CUSTOM_OPS": "1",
            "HY41_D8_LOCAL_SUM": "1",
        },
    }


def service_log():
    lines = ["HY4 bounded replay queue 8"]
    for r in range(8):
        for key in [
            "DP8_LOCAL_SUM_READY",
            "HY41_COMPARE",
            "D8_WIRE_EXACT rank",
            "D8_SPLIT64_EXACT rank",
            "EP8_LIVE_BOUND",
            "DP8 dummy capture mask cleared",
            "HY4_H16_FULL",
            "DG80_CAPTURE router 12",
            "D76_HIT capture=True m=2",
        ]:
            lines.append(f"{key} {r}")
        for i in range(1, 42):
            suffix = f"{r} language_model.model.layers.{i}.mlp.experts"
            lines.extend(
                [f"EP8_LIVE_MODE {suffix} keep", f"QUALIFIED_EP8 {suffix} mls"]
            )
    return "\n".join(lines)


class TestProof(unittest.TestCase):
    def test_capture(self):
        info = read_flags(trial(), "256k")
        self.assertEqual(info["max_concurrency"], 16)
        text = service_log()
        self.assertEqual(check_text(text, info)["moe"], 328)
        for old, new in (
            ("DP8_LOCAL_SUM_READY 7", "DP8_LOCAL_SUM_READY 5"),
            ("mls", "deepep"),
            ("keep", "count"),
            ("DG80_CAPTURE", ""),
            ("D76_HIT capture=True", ""),
            ("D8_WIRE_EXACT rank", ""),
        ):
            with self.assertRaises(ValueError):
                check_text(text.replace(old, new, 1), info)

    def test_runtime(self):
        for flag in [
            "HY41_D8_LOCAL_SUM",
            "VLLM_HCU_USE_CUSTOM_OPS",
            "DG_HY41_EP8_TAIL",
        ]:
            config = trial()
            config["env"][flag] = "0"
            with self.assertRaises(ValueError):
                read_flags(config, "256k")
        with self.assertRaises(ValueError):
            read_flags(trial(), "1m")
        current = trial()
        current["argv"].append("--profiler-config")
        with self.assertRaises(ValueError):
            read_flags(current, "256k")
        current["env"]["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
        self.assertTrue(read_flags(current, "256k")["profiled"])
