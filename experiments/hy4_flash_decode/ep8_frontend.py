# SPDX-License-Identifier: Apache-2.0
"""Single-host API fan-out with shared DP8 cache hints and normal engine accounting."""

import hashlib
import multiprocessing as mp
import os
import struct
import sys
from functools import partial
from pathlib import Path

from local_route import prompt_key

ENGINE_HASH = "a94b13d205356e052d4447a1ba8dccd87f5925da0aad9d288c05ee4145eb418a"
SERVER_HASH = "91fb2e78cbe1973dfbacdf8fd87eaa68ac0019e2c3138f999ba6da3957f1ee96"
UTILS_HASH = "e3f8b742605ce44753e4c938aa9349d0301ae5f15cfd1c8a731946947ce455e9"
ENTRY = 16
HEADER = struct.Struct("<Q")
ENGINES = 8


def verify(module, digest):
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Recheck vLLM multiprocess API hook {module.__name__}")


class RoutingHints:
    """One bounded ring of prompt digests, allocated anew for this server instance."""

    def __init__(self, limit=4096):
        if type(limit) is not int or not (8 <= limit <= 65536) or limit % ENGINES:
            raise ValueError("Use a whole number of DP stripes")
        self.limit = limit
        ctx = mp.get_context("spawn")
        self.shared = ctx.RawArray("B", HEADER.size + limit * ENTRY)
        self.lock = ctx.Lock()

    def lookup(self, key):
        if not isinstance(key, bytes) or len(key) != ENTRY:
            raise ValueError("Expected a full 16-byte prompt signature")
        if not self.lock.acquire(timeout=0.025):
            return None, "unavailable"
        try:
            buf = memoryview(self.shared).cast("B")
            writes = HEADER.unpack_from(buf, 0)[0]
            digests = buf[HEADER.size :]
            # Only complete aligned records can match. Rank follows the insertion
            # ordinal modulo eight, also after the ring wraps.
            data = bytes(digests[: min(self.limit, writes) * ENTRY])
            start = 0
            while True:
                found = data.find(key, start)
                if found < 0:
                    break
                if found % ENTRY == 0:
                    return (found // ENTRY) % ENGINES, "warm"
                start = found + 1
            pos = (writes % self.limit) * ENTRY
            digests[pos : pos + ENTRY] = key
            HEADER.pack_into(buf, 0, writes + 1)
            return writes % ENGINES, "cold"
        finally:
            self.lock.release()


class Affinity:
    def __init__(self, client, hints, count, limit, wait):
        if (
            len(client.core_engines) != ENGINES
            or count not in (2, 4, 8)
            or count != client.client_count
            or (limit, wait) != (8, 8)
        ):
            raise ValueError("Expected one DP8 trial with the declared slot budget")
        self.client = client
        self.hints = hints
        self.native = client.get_core_engine_for_request
        self.targets = tuple(client.core_engines)
        self.count = count
        self.limit = limit
        self.wait = wait
        self.stats = {
            "cold": 0,
            "warm": 0,
            "unavailable": 0,
            "pressure": 0,
            "bypass": 0,
        }
        self.calls = 0

    def __call__(self, req):
        c = self.client
        if (
            self.targets != tuple(c.core_engines)
            or len(c.lb_engines) != ENGINES
            or self.count != c.client_count
            or req.request_id in c.reqs_in_flight
            or req.request_id in c.streaming_reqs
        ):
            return self.native(req)
        key = prompt_key(req)
        if key is None:
            self.stats["bypass"] += 1
            return self.native(req)
        owner, status = self.hints.lookup(key)
        self.stats[status] += 1
        self.calls += 1
        if self.calls % 32 == 0:
            print("EP8_API_HINTS", c.client_index, self.calls, self.stats, flush=True)
        if owner is None:
            return self.native(req)
        waiting, running, pressure = c.lb_engines[owner]
        inflight = c.engine_inflight[self.targets[owner]]
        if (
            pressure >= 0.95
            or max(waiting + running, inflight) >= self.limit + self.wait
        ):
            self.stats["pressure"] += 1
            return self.native(req)
        # Delegate *all* live request bookkeeping and abort tracking to Core.
        try:
            req.data_parallel_rank = owner
            return self.native(req)
        finally:
            req.data_parallel_rank = None


def worker(hints, count, listen, sock, args, client_config):
    from vllm.v1 import utils
    from vllm.v1.engine import core_client

    verify(utils, UTILS_HASH)
    verify(core_client, ENGINE_HASH)
    idx = client_config["client_index"]
    if not 0 <= idx < count or client_config["client_count"] != count:
        raise ValueError("Invalid API client topology")
    factory = core_client.DPLBAsyncMPClient
    original = factory.__init__

    def init(c, *a, **kw):
        original(c, *a, **kw)
        if c.client_index != idx:
            raise RuntimeError("Unexpected API client index")
        extra = int(os.environ["HY4_REPLAY_AFFINITY_WAIT_SLOTS"])
        c.get_core_engine_for_request = Affinity(
            c, hints, count, args.max_num_seqs, extra
        )
        print(f"EP8_API_ATTACHED {idx} {count} {os.getpid()}", flush=True)
        print(f"HY4 bounded replay queue {extra}", flush=True)
        print(
            f"HY4 local full-prompt affinity enabled DP{len(c.core_engines)} API {idx}",
            flush=True,
        )

    factory.__init__ = init
    return utils.run_api_server_worker_proc(listen, sock, args, client_config)


def run():
    from vllm.entrypoints.cli import serve
    from vllm.entrypoints.cli.main import main
    from vllm.v1 import utils

    # isort: split
    # Initialize CLI registration before the adapter, as in the single process CLI.
    from hcu_vllm_das.models.hy_v4_flash import model

    verify(serve, SERVER_HASH)
    verify(utils, UTILS_HASH)
    source = Path(model.__file__).resolve()
    if source.parent != Path(__file__).resolve().parent or not source.is_relative_to(
        Path(os.environ["PYTHONPATH"]).resolve()
    ):
        raise RuntimeError("Wrong trial plugin")
    print("HY4 source", source, "PID", os.getpid(), flush=True)
    count = int(os.environ["HY4_EP8_APIS"])
    manager = serve.APIServerProcessManager
    if manager is not utils.APIServerProcessManager or count not in (2, 4, 8):
        raise RuntimeError("Unknown multi-API entry point")
    if (
        os.environ["HY4_REPLAY_STRIPE_NEW"] != "1"
        or os.environ["HY4_REPLAY_AFFINITY_WAIT_SLOTS"] != "8"
    ):
        raise RuntimeError("Match the replay affinity policy")

    class LocalAPI(manager):
        def __init__(self, **kwargs):
            if "target_server_fn" in kwargs or kwargs["num_servers"] != count:
                raise RuntimeError("Unexpected process target")
            # Retain the lock and raw storage until all children have exited.
            self.hints = RoutingHints()
            super().__init__(
                **kwargs, target_server_fn=partial(worker, self.hints, count)
            )

    serve.APIServerProcessManager = LocalAPI
    print(f"EP8_API_PARENT {count} {os.getpid()}", flush=True)
    return main()


if __name__ == "__main__":
    sys.exit(run())
