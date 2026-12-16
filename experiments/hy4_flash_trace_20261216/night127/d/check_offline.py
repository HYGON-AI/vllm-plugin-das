"""Pure CPU, synthetic in-process simulator. No sockets, model imports, or device calls."""
import collections
import hashlib
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import threading
from unittest.mock import patch

import bench
import launch
import role_metrics


def forbidden(*args, **kwargs):
    raise RuntimeError("The offline check cannot open sockets")


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class FakeClient:
    def __init__(self):
        self.counts = collections.Counter()
        self.dist = collections.Counter()
        self.prefixes = set()
        self.cached = set()
        self.guard = threading.Lock()

    def get(self, path):
        if path == "/v1/models":
            return json.dumps(dict(data=[dict(id=bench.MODEL, max_model_len=327680)]))
        require(path == "/metrics", path)
        lines = []
        for label, key in role_metrics._METRICS.items():
            for rank in range(16):
                value = self.dist[rank] if key == "queries" else (self.counts[key] if not rank else 0)
                lines.append(f'{label}{{engine="{rank}"}} {value}')
        return "\n".join(lines)

    def one(self, index, body, size, output):
        rank = index % 16
        require(b"kv_transfer_params" not in body, "External KV not allowed")
        ids = body.split(b'"prompt":[', 1)[1][:-2]
        require(ids.count(b",")+1 == size, "Wrong size")
        key = (rank, hashlib.sha256(ids).hexdigest())
        with self.guard:
            hit = (size-1)//256*256 if key in self.cached else 0
            if not hit and rank in self.prefixes and size == bench.LENGTH:
                hit = bench.PREFIX//256*256
            if size == bench.LENGTH:
                self.prefixes.add(rank)
            self.cached.add(key)
            self.dist[rank] += size
            self.counts.update(dict(requests=1, generated=output, prompt_tokens=size,
                                    computed=size-hit, hits=hit, accepted=7, drafts=10))
        return dict(index=index, rank=rank, output=output, ttft_ms=10., e2e_ms=30.,
                    tpot_ms=20. if output > 1 else None)


def check():
    fake = FakeClient()
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        root = Path(tmp)
        args = launch.load_baseline().expected("d", root/"local_d")
        plan = dict(version="opt03tail", argv=args, wrapper_pid=22)
        bench.save(root/"local_d_plan.json", plan)
        bench.save(root/"state.json", dict(plan, role="d", verification="synthetic",
                                      service_pid=33, http_port=29430, phase="service_starting"))
        out = root/"bench"
        out.mkdir()
        with patch.object(bench, "get", fake.get), patch.object(bench, "one", fake.one):
            results = bench.run(root, out, 160, 2, False)
        for summary in results:
            require(summary["valid_internal_measurement"], "Expected valid internal result")
            require(summary["meets_kit_hit_only"] == (bench.BUCKET == "1m"), "one block check")
            require(summary["bucket"] == bench.BUCKET and summary["output"] == bench.OUTPUT, "wrong bucket data")
            require(summary["customer_submission"] is False, "Not a customer result")
        diff = results[0]["metrics"].copy()
        diff.update(external_hits=1, preemptions=1, by_rank={}, drafts=0)
        broken = bench.summarize("retouch", 160, bench.LENGTH, bench.OUTPUT, 1., [], diff, 0)
        require(len(broken["issues"]) >= 3, "Expected failed validation")
    print("PASS offline mock. No sockets, no device, no benchmark measurement.")


if __name__ == "__main__":
    with patch.object(socket, "socket", forbidden):
        for bucket in ("256k", "1m"):
            bench.select(bucket)
            check()
