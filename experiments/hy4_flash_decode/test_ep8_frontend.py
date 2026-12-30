# SPDX-License-Identifier: Apache-2.0
import multiprocessing as mp
import unittest
from collections import Counter
from types import SimpleNamespace as Obj

from ep8_frontend import Affinity, RoutingHints
from ep8_proof import check_text, read_flags
from test_ep8_proof import service_log, trial


def exercise(hints, out):
    records = [hints.lookup(s.to_bytes(16, "little")) for s in range(200)]
    out.put(records)


class Frontend(unittest.TestCase):
    def test_concurrent(self):
        ctx = mp.get_context("spawn")
        hints = RoutingHints()
        out = ctx.Queue()
        children = [ctx.Process(target=exercise, args=(hints, out)) for _ in range(8)]
        try:
            for p in children:
                p.start()
            seen = [out.get(timeout=30) for _ in children]
            for p in children:
                p.join(timeout=10)
                self.assertEqual(p.exitcode, 0)
            statuses = Counter(k for seq in seen for _, k in seq)
            self.assertEqual(statuses, Counter(warm=1400, cold=200))
            for seq in seen:
                self.assertEqual([r for r, _ in seq], [i % 8 for i in range(200)])
        finally:
            for p in children:
                if p.is_alive():
                    p.terminate()
                    p.join()
            out.close()

    def test_ring(self):
        hints = RoutingHints(8)
        with self.assertRaises(ValueError):
            RoutingHints(7)
        with self.assertRaises(ValueError):
            hints.lookup(b"-")
        for key in [b"a" * 16, b"b" * 16, b"a" * 8 + b"b" * 8]:
            self.assertEqual(hints.lookup(key)[1], "cold")
        self.assertEqual(hints.lookup(b"a" * 16), (0, "warm"))
        for i in range(6):
            hints.lookup(bytes([i]) * 16)
        self.assertEqual(hints.lookup(b"a" * 16), (1, "cold"))
        with hints.lock:
            self.assertEqual(hints.lookup(b"a" * 16), (None, "unavailable"))

    def test_route(self):
        engines = list(range(300, 308))

        def pick(r):
            if r.request_id == "abort":
                raise RuntimeError("Cancelled")
            return (
                "native"
                if r.data_parallel_rank is None
                else engines[r.data_parallel_rank]
            )

        def client(index):
            return Obj(
                core_engines=engines,
                client_count=8,
                client_index=index,
                lb_engines=[[0, 0, 0.0] for _ in engines],
                engine_inflight=Counter(),
                get_core_engine_for_request=pick,
                reqs_in_flight={},
                streaming_reqs=set(),
            )

        c = client(0)
        hints = RoutingHints()
        one = Affinity(c, hints, 8, 8, 8)
        other = Affinity(client(5), hints, 8, 8, 8)
        req = Obj(
            resumable=False,
            prompt_token_ids=list(range(2048)),
            data_parallel_rank=None,
            mm_features=None,
            prompt_embeds=None,
            lora_request=None,
            pooling_params=None,
            request_id="a",
            cache_salt=None,
        )
        self.assertEqual(one(req), 300)
        self.assertIsNone(req.data_parallel_rank)
        self.assertEqual(other(req), 300)
        req.cache_salt = "other"
        self.assertEqual(other(req), 301)
        req.prompt_token_ids[-1] = 7
        self.assertEqual(other(req), 302)
        c.lb_engines[2] = [0, 0, 0.99]
        self.assertEqual(one(req), "native")
        req.data_parallel_rank = 6
        self.assertEqual(one(req), 306)
        req.data_parallel_rank = None
        req.request_id = "abort"
        with self.assertRaises(RuntimeError):
            other(req)
        self.assertIsNone(req.data_parallel_rank)

    def test_manifest(self):
        for k in (2, 4, 8):
            cfg = trial()
            a = cfg["argv"]
            a[a.index("--api-server-count") + 1] = str(k)
            with self.assertRaises(ValueError):
                read_flags(cfg, "256k")
            cfg["env"].update(
                HY4_EP8_APIS=str(k),
                VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT="120",
                VLLM_HTTP_TIMEOUT_KEEP_ALIVE="120",
            )
            a += ["--renderer-num-workers", "2"]
            meta = read_flags(cfg, "256k")
            text = (
                service_log()
                + f"\nEP8_API_PARENT {k} 50\n"
                + "\n".join(f"EP8_API_ATTACHED {i} {k} {i + 51}" for i in range(k))
            )
            self.assertEqual(check_text(text, meta)["moe"], 328)
            with self.assertRaises(ValueError):
                check_text(text.replace("EP8_API_ATTACHED 1", "no one"), meta)
            with self.assertRaises(ValueError):
                check_text(text, read_flags(trial(), "256k"))
