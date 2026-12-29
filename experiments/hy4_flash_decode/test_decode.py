# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from audit import audit, names
from candidate import make
from local_route import LocalRoute


class Tests(unittest.TestCase):
    def test_layout_and_caches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(
                json.dumps({"text_config": {"model_type": "hy_v4_flash"}})
            )
            a = SimpleNamespace(
                tp=4,
                dp=2,
                seqs=16,
                fraction=0.9,
                devices="0,1,2,3,4,5,6,7",
                port=30977,
                ep=True,
                budget=384,
                run=root / "run",
                src=root,
                model=root,
                tokenizer=root,
                offload=False,
                profile=False,
            )
            cmd, env = make(a)
            self.assertEqual(json.loads((a.run / "trial.json").read_text())["cards"], 8)
            self.assertIn("--enable-expert-parallel", cmd)
            self.assertLess(int(env["VLLM_DEEPEP_BUFFER_SIZE_MB"]) * 2**20, 2**31)
            self.assertEqual(
                json.loads(cmd[cmd.index("--engram-config") + 1]),
                {"cpu_offload": False, "dp_shared_memory": False},
            )
            a.run = root / "offload"
            a.offload = True
            other, _ = make(a)
            self.assertEqual(
                json.loads(other[other.index("--engram-config") + 1]),
                {"cpu_offload": True, "dp_shared_memory": True},
            )
            self.assertIn("--enable-prefix-caching", cmd)
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], a.devices)
            self.assertEqual(
                json.loads(cmd[cmd.index("--speculative-config") + 1])[
                    "rejection_sample_method"
                ],
                "standard",
            )
            with self.assertRaises(FileExistsError):
                make(a)
            a.devices = "0,1,2,3,4,5,6,6"
            with self.assertRaises(ValueError):
                make(a)

    def test_route(self):
        c = SimpleNamespace(
            core_engines=[b"A", b"B"],
            client_count=1,
            lb_engines=[[0, 0, 0.1], [0, 0, 0.2]],
            engine_inflight={b"A": 0, b"B": 0},
            reqs_in_flight={},
            streaming_reqs={},
        )
        native = [0]
        c.get_core_engine_for_request = lambda req: c.core_engines[
            native[0] if req.data_parallel_rank is None else req.data_parallel_rank
        ]
        req = SimpleNamespace(
            resumable=False,
            data_parallel_rank=None,
            mm_features=None,
            prompt_embeds=None,
            lora_request=None,
            pooling_params=None,
            prompt_token_ids=list(range(600)),
            cache_salt=None,
            request_id="id",
        )
        route = LocalRoute(c)
        self.assertEqual(route(req), b"A")
        native[0] = 1
        self.assertEqual(route(req), b"A")
        self.assertIsNone(req.data_parallel_rank)
        req.cache_salt = "different"
        self.assertEqual(route(req), b"B")
        req.cache_salt = None
        c.lb_engines[0][-1] = 0.98
        self.assertEqual(route(req), b"B")
        req.data_parallel_rank = 0
        self.assertEqual(route(req), b"A")

    def test_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)

            def snap(when, x):
                (d / f"c4_r1_{when}.txt").write_text(
                    "".join(
                        f'vllm:{k}{{engine="{e}"}} {v}\n'
                        for e in range(2)
                        for k, v in zip(names, x)
                    )
                )

            snap("before", [0] * 5)
            snap("after", [9999, 10000, 0, 100, 65])
            self.assertTrue(audit(d, 2)["c4_r1"]["clean"])
            self.assertFalse(audit(d, 3)["c4_r1"]["clean"])
            for values in (
                [9000, 10000, 0, 100, 65],
                [9999, 10000, 1, 100, 65],
                [9999, 10000, 0, 0, 0],
            ):
                snap("after", values)
                self.assertFalse(audit(d, 2)["c4_r1"]["clean"])


if __name__ == "__main__":
    unittest.main()
