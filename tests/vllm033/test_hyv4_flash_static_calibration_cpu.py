# SPDX-License-Identifier: Apache-2.0
"""Run directly with Python. No torch, vLLM, model weights or GPUs required."""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "adapter_extension/src"))
from hcu_vllm_das.models.hy_v4_flash import flash_static, flash_static_calibration as cal


class FlashCalibration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "map.json"

    def write_inputs(self, role, ep_size=16):
        for rank in range(ep_size):
            # Include one idle source. Other ranks route only to experts 0..31.
            counts = [[(rank * layer if e < 32 else 0) for e in range(512)]
                      for layer in range(1, 42)]
            doc = dict(role=role, model_type="hy_v4_flash", rank=rank, counts=counts)
            (self.root / f"worker{ep_size-1-rank}.json").write_text(json.dumps(doc))

    def test_p_ep8_calibration_and_scope(self):
        self.write_inputs("p", 8)
        cmd = [sys.executable, "-IB", str(HERE / "calibrate_hyv4_flash_static.py"),
               "--input-dir", str(self.root), "--role", "p", "--ep-size", "8",
               "--output", str(self.output)]
        result = json.loads(subprocess.check_output(cmd, text=True))
        doc = json.loads(self.output.read_text())
        self.assertEqual(result["ep_size"], doc["ep_size"])
        self.assertEqual(doc["ep_size"], 8)
        self.assertEqual(len(doc["physical_to_logical_map"]), 41)
        self.assertTrue(all(sorted(row) == list(range(512))
                            for row in doc["physical_to_logical_map"]))
        self.assertEqual(len(json.loads(Path(result["summary"]).read_text())["sources"]), 8)
        p = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
               prefill_context_parallel_size=8, enable_eplb=False,
               enable_expert_parallel=True, enable_ep_weight_filter=False,
               eplb_config=NS(num_redundant_experts=0), expert_placement_strategy="linear",
               all2all_backend="deepep_high_throughput")
        cfg = NS(additional_config={flash_static.KEY: dict(role="p",
                  expert_map_path=str(self.output), sha256=result["sha256"])},
                  model_config=NS(quantization="compressed-tensors",
                      hf_text_config=NS(model_type="hy_v4_flash", n_routed_experts=512,
                                        num_hidden_layers=42, num_experts_per_tok=16)),
                  parallel_config=p, kv_transfer_config=NS(kv_role="kv_producer"),
                  kernel_config=NS(moe_backend="deep_gemm_mega_moe"))
        self.assertEqual(len(flash_static.placement_for(cfg, 1)), 512)
        with self.assertRaises(ValueError):
            flash_static._read_map(self.output, result["sha256"], "p", 16)
        cfg.additional_config["hy4_flash_supernode16"] = True
        with self.assertRaises(ValueError):
            flash_static.validate_static(cfg)
        cmd[cmd.index("--role") + 1] = "d"
        with self.assertRaises(subprocess.CalledProcessError):
            subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)

    def test_p16_routes_can_produce_ep8_estimated_map(self):
        self.write_inputs("p", 16)
        cmd = [sys.executable, "-IB", str(HERE / "calibrate_hyv4_flash_static.py"),
               "--input-dir", str(self.root), "--role", "p", "--ep-size", "8",
               "--source-ep-size", "16", "--output", str(self.output)]
        result = json.loads(subprocess.check_output(cmd, text=True))
        summary = json.loads(Path(result["summary"]).read_text())
        self.assertEqual((result["source_ep_size"], result["ep_size"]), (16, 8))
        self.assertEqual((summary["source_ep_size"], summary["ep_size"]), (16, 8))
        self.assertTrue(summary["cross_topology_estimate"])
        self.assertEqual(len(summary["sources"]), 16)
        self.assertEqual(json.loads(self.output.read_text())["ep_size"], 8)
        self.assertEqual(len(flash_static._read_map(
            self.output, result["sha256"], "p", 8)), 41)

    def test_cli_each_role_and_replay(self):
        for role in ("p", "d"):
            with self.subTest(role=role):
                self.write_inputs(role)
                cmd = [sys.executable, "-IB", str(HERE / "calibrate_hyv4_flash_static.py"),
                       "--input-dir", str(self.root), "--role", role, "--output", str(self.output)]
                result = json.loads(subprocess.check_output(cmd, text=True))
                raw = self.output.read_bytes()
                doc = json.loads(raw)
                rows = doc.pop("physical_to_logical_map")
                self.assertEqual(doc, dict(format="hy4_flash_static_v1", role=role,
                    model_type="hy_v4_flash", num_logical_experts=512,
                    num_redundant_experts=0, ep_size=16, layer_indices=list(range(1, 42))))
                self.assertEqual(len(rows), 41)
                side = json.loads(Path(result["summary"]).read_text())
                self.assertEqual(side["plan_sha256"], hashlib.sha256(raw).hexdigest())
                inverse = flash_static._read_map(result["output"], result["sha256"], role)
                self.assertFalse(side["proposed_load_is_measured"])
                self.assertEqual(len(side["layers"]), 41)
                self.assertEqual(side["sources"][0]["routes"], 0)
                for layer, (row, stats) in enumerate(zip(rows, side["layers"]), start=1):
                    self.assertEqual(sorted(row), list(range(512)))
                    self.assertEqual([inverse[layer][expert] for expert in row], list(range(512)))
                    self.assertEqual(stats["layer"], layer)
                    self.assertEqual(stats["identity_rank_load"], [120*32*layer] + [0]*15)
                    self.assertEqual(stats["proposed_rank_load_estimate"], [240*layer]*16)
                    for start in range(0, 512, 32):
                        self.assertEqual(sum(e < 32 for e in row[start:start+32]), 2)
                self.assertEqual(result["identity_weighted_max_over_mean"], 16)
                self.assertEqual(result["proposed_weighted_max_over_mean_estimate"], 1)
                cal.calibrate(self.root, role, self.output)
                self.assertEqual(self.output.read_bytes(), raw)

    def test_conservative_permutation_and_zero_cost_identity(self):
        rng = random.Random(123)
        counts = [[0] * 511 + [17], [7] * 512, list(range(32)) * 16]
        counts += [[rng.randrange(10**6) if rng.random() < p else 0
                    for _ in range(512)] for p in (0.03, 0.2, 1) for _ in range(12)]
        counts += [[2**60, 2**60, 1] + [0] * 509, [1]*16 + [0]*496]
        plan, _ = cal._plan(counts, "d")
        rows = plan["physical_to_logical_map"]
        self.assertEqual(rows[:3], [list(range(512))] * 3)
        for hist, row in zip(counts, rows):
            self.assertEqual(sorted(row), list(range(512)))
            def peaks(order):
                ranks = [sum(hist[e] for e in order[start:start+32])
                         for start in range(0, 512, 32)]
                return list(accumulate(sorted(ranks, reverse=True)))
            self.assertTrue(all(a <= b for a, b in zip(peaks(row), peaks(range(512)))))

    def test_invalid_inputs_do_not_publish_or_replace_plan(self):
        self.write_inputs("d")
        path = self.root / "worker15.json"
        original = path.read_text()
        self.output.write_text("previous")

        def reject(pattern):
            with self.assertRaisesRegex(ValueError, pattern):
                cal.calibrate(self.root, "d", self.output)
            self.assertEqual(self.output.read_text(), "previous")
            self.assertFalse(self.output.with_suffix(".summary.json").exists())

        path.unlink()
        reject("exactly 16")
        path.write_text(original)
        extra = self.root / "extra.json"
        extra.write_text(original)
        reject("exactly 16")
        extra.unlink()
        path.write_text("{")
        reject("invalid JSON")
        for changes, error in [
            (dict(rank=1), "duplicate rank"), (dict(rank=16), "rank"),
            (dict(rank=False), "rank"), (dict(role="p"), "role=d"),
            (dict(model_type="hy_v4"), "model_type"), (dict(counts=[]), "layers"),
            (dict(layer_indices=list(range(41))), "layer_indices"),
            (dict(counts=[[0]*511]*41), "512 counts"),
        ]:
            with self.subTest(error=error):
                path.write_text(json.dumps(dict(json.loads(original), **changes)))
                reject(error)
        for value in (-1, 1.0, True, "2"):
            bad = json.loads(original)
            bad["counts"][40][511] = value
            path.write_text(json.dumps(bad))
            reject("layer 41 expert 511")
        path.write_text(original)
        for src in self.root.glob("worker*.json"):
            doc = json.loads(src.read_text())
            doc["counts"][40] = [0] * 512
            src.write_text(json.dumps(doc))
        reject(r"no observed routes for layers \[41\]")


if __name__ == "__main__":
    unittest.main()
