# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from types import SimpleNamespace

import pressure_d5 as stress
import sim_d_sweep as sim
import stage_d8_tuned as tuned
import stage_tp248 as tx


class DenseRows(list):
    @property
    def shape(self):
        return len(self), 3072

    def narrow(self, dim, start, count):
        if dim != 0:
            raise ValueError
        return self[start : start + count]


class TestDecodeSweep(unittest.TestCase):
    def test_shard_and_reconstruct(self):
        def pad(x, padding):
            self.assertEqual(padding, (0, 0, 0, 1))
            return DenseRows([*x, None])

        torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(pad=pad)))
        ns = {"torch": torch}
        exec(tx.ROW_SPLIT, ns)  # noqa: S102 - fixed local template under test
        for n in range(1, 129):
            allrows = DenseRows(range(n))
            a, b = (ns["local_rows"](allrows, r) for r in range(2))
            self.assertEqual(len(a), len(b))
            self.assertEqual((a + b)[:n], allrows)
            self.assertEqual((a + b)[n:], [None] * (n % 2))

    def test_unverified_or_slow_rules(self):
        ok = {
            "op": "router",
            "m": 12,
            "n": 512,
            "k": 3072,
            "solution": 33,
            "exact": True,
            "layout": "NN",
            "layers": 41,
            "checks": 164,
            "old": 30,
            "new": 26,
        }
        variants = [
            {"n": 513},
            {"m": 2},
            {"solution": 0},
            {"exact": False},
            {"layers": 40},
            {"checks": 163},
            {"new": 29},
            {"layout": "NT"},
            {"new": float("nan")},
        ]
        self.assertFalse(tuned.select({**ok, **x} for x in variants))
        best = tuned.select([ok, {**ok, "solution": 35, "new": 25}])
        self.assertEqual(best, {("router", 12): (512, 3072, "NN", 35)})

    def test_bad_geometry(self):
        row = {
            "decode_world_size": 8,
            "decode_effective_ep": 8,
            "decode_latency_ns": 40000000,
            "decode_tps_per_step": 800,
        }
        got = sim.record("256k", (2, 4, True), 32, {}, row)
        self.assertEqual(
            (got["bs_per_eight"], got["non_spec_tpm_per_card"]), (32, 6000)
        )
        with self.assertRaisesRegex(ValueError, "geometry"):
            sim.record("256k", (2, 4, False), 32, {}, row)
        with self.assertRaisesRegex(ValueError, "throughput"):
            sim.record("256k", (2, 4, True), 16, {}, row)
        with self.assertRaisesRegex(ValueError, "integral"):
            sim.params_for({}, "256k", (2, 4, True), 6)

    def test_stress(self):
        spec = {
            "method": "dfly",
            "draft_sample_method": "greedy",
            "num_speculative_tokens": 5,
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_length": 4.4575,
        }
        argv = [
            "--tensor-parallel-size",
            "2",
            "--data-parallel-size",
            "4",
            "--port",
            "33750",
            "--tokenizer",
            "local",
            "--served-model-name",
            "hy4",
            "--enable-prefix-caching",
            "--max-num-seqs",
            "16",
            "--max-num-active-seqs",
            "8",
            "--speculative-config",
            json.dumps(spec),
        ]
        trial = {"argv": argv, "tp": 2, "dp": 4, "cards": 8, "ep": 8}
        self.assertEqual(
            stress.geometry(trial, "256k")[1:], (4, 32, 8, 4.4575, 848, 110000)
        )
        with self.assertRaises(ValueError):
            stress.geometry(trial, "1m")
        with self.assertRaises(ValueError):
            stress.geometry({**trial, "cards": 4}, "256k")
        with self.assertRaises(ValueError):
            stress.geometry({**trial, "argv": [*argv, "--profiler-config"]}, "256k")
        metrics = "\n".join(
            f'vllm:{name}{{engine="{i}"}} 2.0'
            for name in (
                "num_requests_running",
                "num_requests_waiting",
                "kv_cache_usage_perc",
            )
            for i in range(4)
        )
        self.assertEqual(sum(stress.snapshot(metrics, 4)["num_requests_running"]), 8)
        with self.assertRaises(ValueError):
            stress.snapshot(metrics, 8)
