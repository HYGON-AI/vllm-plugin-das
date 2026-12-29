# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from audit_cross_ihc import check, check_layers

ENGRAM = [2, 12, 22, 32]


def graph():
    return "\n".join(
        f"x = torch.ops.vllm.hcu_hy4_d_ihc_chain(layers_modules_{i}_modules_hc_{kind}_layer)"
        for i in range(42)
        for kind in ["attn", "mlp"]
        if kind == "mlp" or (i and i + 1 not in ENGRAM)
    )


class TestCrossAudit(unittest.TestCase):
    def test_single_invocation(self):
        code = graph()
        self.assertEqual(check_layers(code, ENGRAM), 79)
        for bad in [
            code.replace("modules_2_modules_hc_attn", "modules_3_modules_hc_attn"),
            code.replace("modules_2_modules_hc_attn", "modules_1_modules_hc_attn"),
            code + "\n" + code.splitlines()[0],
        ]:
            with self.assertRaises(ValueError):
                check_layers(bad, ENGRAM)

    def test_disjoint_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "hf").mkdir()
            (path / "hf/config.json").write_text(
                json.dumps({"text_config": {"engram_layer_ids": ENGRAM}})
            )
            files = {}
            for rank in range(4):
                k = f"cc/graphs/rank_{rank}_0/backbone/computation_graph.py"
                (path / k).parent.mkdir(parents=True)
                (path / k).write_text(graph())
                files[k] = {"devices": [], "calls": 79}
                files[f"cc/inductor_cache/{rank}.py"] = {
                    "devices": [f"cuda:{rank}"],
                    "calls": 7,
                }
            self.assertEqual(len(check(path, files)), 4)
            files.pop("cc/inductor_cache/3.py")
            with self.assertRaises(ValueError):
                check(path, files)
