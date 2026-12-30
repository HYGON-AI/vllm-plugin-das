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
                private_engram=False,
                drafts=5,
                dp8_engram=False,
                stripe_new=False,
                draft_sample="greedy",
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
            self.assertNotIn("HIP_GRAPH_ACCUMULATE_DISPATCH", env)
            a.run = root / "profile"
            a.profile = True
            profile_cmd, profile_env = make(a)
            self.assertIn("--profiler-config", profile_cmd)
            self.assertEqual(profile_env["HIP_GRAPH_ACCUMULATE_DISPATCH"], "0")
            self.assertEqual(
                json.loads((a.run / "trial.json").read_text())["env"][
                    "HIP_GRAPH_ACCUMULATE_DISPATCH"
                ],
                "0",
            )
            a.profile = False
            a.run = root / "offload"
            a.offload = True
            other, _ = make(a)
            self.assertEqual(
                json.loads(other[other.index("--engram-config") + 1]),
                {"cpu_offload": True, "dp_shared_memory": True},
            )
            a.run = root / "private"
            a.private_engram = True
            private, _ = make(a)
            self.assertEqual(
                json.loads(private[private.index("--engram-config") + 1]),
                {"cpu_offload": True, "dp_shared_memory": False},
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
            for k in (2, 3, 5):
                a.draft_sample = "probabilistic"
                a.drafts = k
                a.run = root / str(k)
                new, _ = make(a)
                self.assertEqual(
                    json.loads(new[new.index("--speculative-config") + 1])[
                        "num_speculative_tokens"
                    ],
                    k,
                )
                self.assertEqual(
                    json.loads(new[new.index("--speculative-config") + 1])[
                        "draft_sample_method"
                    ],
                    "probabilistic",
                )
                sizes = json.loads(new[new.index("--compilation-config") + 1])[
                    "cudagraph_capture_sizes"
                ]
                self.assertEqual(max(sizes), a.seqs * (1 + k))
                self.assertTrue(all(i * (1 + k) in sizes for i in range(1, a.seqs + 1)))
            self.assertNotIn("TORCHINDUCTOR_AUTOTUNE_AT_COMPILE_TIME", env)
            a.run = root / "deferred"
            a.defer_autotune = True
            deferred, de = make(a)
            self.assertEqual(de["TORCHINDUCTOR_AUTOTUNE_AT_COMPILE_TIME"], "0")
            for key in (
                "VLLM_USE_STANDALONE_COMPILE",
                "VLLM_USE_AOT_COMPILE",
                "VLLM_USE_MEGA_AOT_ARTIFACT",
            ):
                self.assertNotIn(key, env)
                self.assertEqual(de[key], "0")
            for flag in ("--speculative-config", "--compilation-config"):

                def value(argv, flag=flag):
                    config = json.loads(argv[argv.index(flag) + 1])
                    config.pop("cache_dir", None)
                    return config

                self.assertEqual(value(new), value(deferred))
            self.assertEqual(de["VLLM_DISABLE_COMPILE_CACHE"], "1")
            self.assertNotIn("VLLM_DISABLE_COMPILE_CACHE", env)
            self.assertIn("--enable-prefix-caching", deferred)
            a.defer_autotune = False
            a.run = root / "adaptive"
            a.adaptive = True
            a.ep = False
            a.dp = 1
            a.devices = "0,1,2,3"
            a.offload = a.private_engram = False
            cmd, _ = make(a)
            adaptive = json.loads(cmd[cmd.index("--speculative-config") + 1])
            self.assertEqual(adaptive.pop("enable_adaptive_verification"), True)
            self.assertEqual(
                adaptive, json.loads(new[new.index("--speculative-config") + 1])
            )
            a.adaptive = False
            a.ep = True
            a.devices = "0,1,2,3,4,5,6,7"
            a.dp8_engram = True
            with self.assertRaises(ValueError):
                make(a)
            a.run = root / "dp8"
            a.tp, a.dp, a.budget = 1, 8, 128
            a.offload = a.private_engram = False
            args, env = make(a)
            self.assertNotIn("--engram-config", args)
            self.assertTrue(
                json.loads(args[args.index("--additional-config") + 1])[
                    "hyv4_flash_engram_ep8"
                ]
            )
            self.assertEqual(env["HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY"], "1")
            a.devices = "0,1,2,3,4,5,6,6"
            with self.assertRaises(ValueError):
                make(a)

    def test_latent_controls(self):
        from unittest.mock import patch

        from candidate import late_reduction

        a = SimpleNamespace(tp=4, dp=1, ep=False, offload=False, src=Path("unused"))
        cfg, env = {}, {}
        late_reduction(a, cfg, env)
        self.assertEqual((cfg, env), ({}, {}))
        a.latent = "late"
        with (
            patch.object(Path, "read_bytes", return_value=b"unexpected revision"),
            self.assertRaises(ValueError),
        ):
            late_reduction(a, cfg, env)
        for k, v in [
            ("dp", 2),
            ("ep", True),
            ("tp", 2),
            ("offload", True),
            ("adaptive", True),
        ]:
            with self.assertRaises(ValueError):
                late_reduction(SimpleNamespace(**{**vars(a), k: v}), cfg, env)
        self.assertEqual((cfg, env), ({}, {}))

    def test_ep8_decoder_admission(self):
        import ast

        from stage_dp8 import REL, stage

        src = Path(__file__).resolve().parents[2] / "adapter_extension/src"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "trial"
            stage(src, dest)
            for filename in [REL, REL.with_name("vl_model.py")]:
                tree = ast.parse((dest / filename).read_text())
                self.assertEqual(
                    sum(
                        isinstance(n, ast.Constant)
                        and n.value == "hy4_decode_ep8_trial"
                        for n in ast.walk(tree)
                    ),
                    1,
                )
            with self.assertRaises(ValueError):
                stage(src, dest)
            with self.assertRaises(RuntimeError):
                stage(dest, Path(temp) / "duplicate")

    def test_idle_only(self):
        import idle_guard as guard

        p = SimpleNamespace(
            is_moe_model=False,
            enable_expert_parallel=False,
            pipeline_parallel_size=1,
            tensor_parallel_size=4,
        )
        cfg = SimpleNamespace(parallel_config=p, kv_transfer_config=None)
        owner = SimpleNamespace(
            dp_size=2,
            _flash_pd=False,
            _hy4_pd_role=None,
            _hisparse_config_owner=None,
            _draft_vllm_config=cfg,
            _flash_ep_graph=True,
            _flash_tp_dp_graph=False,
            _flash_ep_target_tp_size=4,
        )
        self.assertTrue(guard.supported(owner, object()))
        self.assertFalse(guard.idle_only(owner, object()))
        self.assertFalse(guard.supported(owner, None))
        p.enable_expert_parallel = True
        self.assertFalse(guard.supported(owner, object()))
        p.enable_expert_parallel = False
        cfg.kv_transfer_config = object()
        self.assertFalse(guard.supported(owner, object()))

    def test_supernode_idle_guard(self):
        import idle_guard as guard
        from stage_idle import BASE, stage

        src = Path(__file__).resolve().parents[2] / "adapter_extension/src"
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "candidate"
            stage(src, dest)
            self.assertIn(
                "idle_only(self, dp_sync_state, supernode=True)",
                (dest / BASE / "dfly_speculator.py").read_text(),
            )
        p = SimpleNamespace(
            is_moe_model=False,
            enable_expert_parallel=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            data_parallel_size=16,
        )
        transfer = SimpleNamespace(
            kv_role="kv_consumer", kv_connector="MooncakeConnector"
        )
        owner = SimpleNamespace(
            dp_size=16,
            _flash_pd=True,
            _flash_ep_graph=True,
            _hy4_pd_role=None,
            _hisparse_config_owner=None,
            vllm_config=SimpleNamespace(kv_transfer_config=transfer),
            _draft_vllm_config=SimpleNamespace(
                kv_transfer_config=None, parallel_config=p
            ),
        )

        def valid():
            return guard.supported(owner, object(), supernode=True)

        self.assertTrue(valid())
        self.assertFalse(guard.idle_only(owner, object(), supernode=True))
        transfer.kv_role = "kv_producer"
        self.assertFalse(valid())
        owner._flash_pd = False
        owner.vllm_config.kv_transfer_config = None
        p.data_parallel_size = owner.dp_size = 8
        self.assertTrue(valid())
        for field in (
            "is_moe_model",
            "enable_expert_parallel",
            "tensor_parallel_size",
            "data_parallel_size",
        ):
            old = getattr(p, field)
            setattr(p, field, 2)
            self.assertFalse(valid())
            setattr(p, field, old)

    def test_trace(self):
        from analyze_d_trace import summarize

        def event(name, ts, dur, category="kernel"):
            return {"ts": ts, "dur": dur, "name": name, "cat": category}

        d = summarize(
            [
                event("a", 0, 1000),
                event("b", 500, 1500),
                event("gloo:recv", 1200, 4000, "cpu_op"),
                event("gloo:recv", 2500, 2200, "cpu_op"),
                event("BSS_BH_MT128x128x32", 5000, 500),
            ]
        )
        self.assertEqual(d["busy_union_ms"], 2.5)
        self.assertEqual(d["gap_gloo_overlap_ms"], 3.0)
        self.assertEqual(d["gaps_over_2ms"], 3.0)
        self.assertEqual(d["calls"]["projection_bss"], 1)

    def test_standard_d16(self):
        import runpy

        from stage_d16 import stage

        with tempfile.TemporaryDirectory() as temp:
            for prob in (False, True):
                d = Path(temp) / str(prob)
                stage(d, prob)
                policy = runpy.run_path(str(d / "graph_policy.py"))
                spec = {
                    "method": "dfly",
                    "num_speculative_tokens": 5,
                    "enforce_eager": True,
                    "synthetic_acceptance_length": 4.5,
                    "rejection_sample_method": "synthetic",
                }
                cmd = policy["graph_argv"](
                    [
                        "--additional-config",
                        json.dumps(
                            {
                                "hy4_flash_supernode16": True,
                                "hy4_flash_eager_dfly_draft": True,
                            }
                        ),
                        "--speculative-config",
                        json.dumps(spec),
                        "--compilation-config",
                        json.dumps(
                            {
                                "cudagraph_mode": "FULL_AND_PIECEWISE",
                                "cache_dir": "/eager_dfly_draft_v1/d16",
                            }
                        ),
                    ]
                )
                verified = json.loads(cmd[3])
                self.assertNotIn("synthetic_acceptance_length", verified)
                self.assertEqual(verified["rejection_sample_method"], "standard")
                self.assertEqual(
                    verified.get("draft_sample_method", "greedy"),
                    "probabilistic" if prob else "greedy",
                )
                self.assertFalse(verified["enforce_eager"])
                self.assertIn("stripe_new=True", (d / "bin/vllm").read_text())

    def test_scores(self):
        from compare_tokens import analyze_scores

        selected = {"token": "token_id:10", "logprob": -1.25}
        alt = {"token": "token_id:13", "logprob": -0.75}
        choice = {
            "logprobs": {"content": [{**selected, "top_logprobs": [selected, alt]}]}
        }
        scores = analyze_scores(choice, [10])
        self.assertEqual(scores[0]["margin"], 0.5)
        self.assertEqual(scores[0]["chosen_gap"], 0.5)
        with self.assertRaises(ValueError):
            analyze_scores(choice, [11])

    def test_parity(self):
        from compare_tokens import compare

        control = {"prompt_tokens": 103680, "prompt_sha256": "aa", "tokens": [1, 2, 3]}
        self.assertEqual(
            compare([control, control, {**control, "tokens": [1, 4, 3]}]),
            [None, None, 1],
        )
        for other in (
            {"prompt_sha256": "bb"},
            {"prompt_tokens": 103681},
            {"tokens": [1, 2]},
        ):
            with self.assertRaises(ValueError):
                compare([control, {**control, **other}])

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

        req.data_parallel_rank = None
        c.lb_engines[0][-1] = 0.1
        striped = LocalRoute(c, stripe_new=True)

        def burst():
            seen = []
            for ix in range(40):
                req.prompt_token_ids[-1] = ix
                seen.append(striped(req))
                self.assertIsNone(req.data_parallel_rank)
            return seen

        self.assertEqual(burst(), [b"A", b"B"] * 20)
        self.assertEqual(burst(), [b"A", b"B"] * 20)
        req.prompt_token_ids[-1] = 0
        c.lb_engines[0][:2] = [1, 1]
        self.assertEqual(striped(req), b"A")
        c.lb_engines[0][:2] = [1, 10]
        self.assertEqual(striped(req), b"B")
        c.lb_engines[0][:2] = [0, 0]
        c.engine_inflight[b"A"] = 11
        req.prompt_token_ids[-1] = 999
        self.assertEqual(striped(req), b"B")
        req.data_parallel_rank = 0
        self.assertEqual(striped(req), b"A")

        with self.assertRaises(ValueError):
            LocalRoute(c, max_active=8, stripe_new=True, warm_queue=9)
        with self.assertRaises(ValueError):
            LocalRoute(c, max_active=8, warm_queue=1)
        c.engine_inflight[b"A"] = 0
        c.lb_engines[0][:] = [0, 0, 0.1]
        req.data_parallel_rank = None
        bounded = LocalRoute(c, max_active=8, stripe_new=True, warm_queue=4)
        self.assertEqual(bounded(req), b"A")
        c.lb_engines[0][:2] = [3, 8]
        self.assertEqual(bounded(req), b"A")
        self.assertEqual(bounded.counters["wait"], 1)
        c.engine_inflight[b"A"] = 12
        self.assertEqual(bounded(req), b"B")
        self.assertEqual(bounded.counters["spill"], 1)
        self.assertIsNone(req.data_parallel_rank)
        self.assertEqual(bounded(req), b"B")
        native[0] = 0
        c.lb_engines[1][-1] = 0.95
        self.assertEqual(bounded(req), b"A")
        self.assertEqual(bounded.counters["pressure"], 1)
        self.assertIsNone(req.data_parallel_rank)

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
