# SPDX-License-Identifier: Apache-2.0
import gzip
import json
import tempfile
from pathlib import Path
from unittest import TestCase

import ep8_projection_audit as a


def layer(n):
    name = f"l_self_modules_layers_modules_{n}_modules_mlp_modules_shared_experts_modules_down_proj_parameters_weight_"
    return (
        f'{name.upper()}: "i8[1536, 3072]"\n'
        f" z = torch.ops.vllm.int8_scaled_mm_func(x, {name}, s, ws, dtype)\n"
    )


def events():
    step = "execute_context_0(0)_generation_2(12)"

    def event(cat, name, start, duration, tid=1, pid=2):
        return {
            "name": name,
            "ts": start,
            "dur": duration,
            "pid": pid,
            "tid": tid,
            "cat": cat,
        }

    return [
        event("user_annotation", step, 0, 5000),
        event("gpu_user_annotation", step, 0, 1000),
        event("gpu_user_annotation", step, 150, 500, 2),
        event("kernel", "a_I8BS_b", -10, 210),
        event("kernel", "scaled_mm_kernel", 100, 300, 2),
        event("gpu_memcpy", "mem", 800, 300),
        event("kernel", "dynamic_scaled_int8_quant_kernel", 850, 100, 2),
        event("kernel", "x", 10, 600, 1, 3),
        event("kernel", "x", 1000, 800),
    ]


class Check(TestCase):
    def test_graph(self):
        self.assertEqual(
            a.projection_sites(layer(1) + layer(2)),
            [{"op": "shared_experts.down_proj", "k": 1536, "n": 3072, "calls": 2}],
        )
        for code in (
            layer(1) * 2,
            layer(1).replace("i8[", "bf16["),
            "",
            layer(1) + layer(1).replace("1536", "3072"),
        ):
            with self.assertRaises(ValueError):
                a.projection_sites(code)

    def test_clip_and_union(self):
        steps = a.windows(events())
        self.assertEqual(len(steps), 1)
        sample = steps[0]
        self.assertEqual(
            sample["counts"],
            {"int8_gemm": 1, "triton_scaled_mm": 1, "copy_fill": 1, "int8_input": 1},
        )
        self.assertAlmostEqual(sample["idle_ms"], 0.4)
        self.assertEqual(sample["gpu_activity_ms"]["int8_gemm"], 0.2)
        self.assertEqual(sample["gpu_activity_ms"]["copy_fill"], 0.2)
        with self.assertRaises(ValueError):
            a.windows(events()[3:])
        with self.assertRaises(ValueError):
            a.windows(events() * 2)

    def test_eight_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for rank in range(8):
                p = d / f"rank_0_{rank}" / "backbone" / "computation_graph.py"
                p.parent.mkdir(parents=True)
                p.write_text(layer(1) + layer(2))
                with gzip.open(
                    d / f"test_dp{rank}_pp0_tp0_dcp0_ep{rank}.pt.trace.json.gz", "wt"
                ) as f:
                    json.dump({"traceEvents": events()}, f)
                if rank == 6:
                    for check in (a.check_graphs, a.read_traces):
                        with self.assertRaises(ValueError):
                            check(d)
            self.assertEqual(a.check_graphs(d)["int8_sites"], 2)
            self.assertEqual(a.read_traces(d)["grouped"][0]["samples"], 8)
            p.write_text(layer(1))
            with self.assertRaises(ValueError):
                a.check_graphs(d)
