# SPDX-License-Identifier: Apache-2.0
"""Offline candidate for a single local API process. No hooks installed on import."""

from array import array
from collections import OrderedDict
from hashlib import blake2b


def prompt_key(req):
    """Hash all text tokens and salt. Never hold prompt text or KV pages."""
    ids = req.prompt_token_ids
    if (
        req.resumable
        or req.data_parallel_rank is not None
        or req.mm_features
        or req.prompt_embeds is not None
        or req.lora_request is not None
        or req.pooling_params is not None
        or not ids
        or len(ids) < 512
    ):
        return None
    digest = blake2b(digest_size=16)
    salt = b"0" if req.cache_salt is None else b"1" + req.cache_salt.encode()
    digest.update(len(salt).to_bytes(8, "little"))
    digest.update(salt)
    digest.update(array("I", ids))
    return digest.digest()


class LocalRoute:
    """Per-client routing hint. vLLM still owns queueing, KV checks and cancellation."""

    def __init__(
        self, client, limit=4096, max_active=11, stripe_new=False, warm_queue=0
    ):
        if len(client.core_engines) < 2 or client.client_count != 1:
            raise ValueError("Expected one API client with multiple local engines")
        if limit < 1 or max_active < 1:
            raise ValueError("Invalid route limits")
        if type(warm_queue) is not int or not 0 <= warm_queue <= max_active:
            raise ValueError("Warm queue must fit within one batch")
        if warm_queue and not stripe_new:
            raise ValueError("Bounded waiting requires the striped replay policy")
        self.warm_queue = warm_queue
        self.counters = {"warm": 0, "wait": 0, "spill": 0, "pressure": 0, "cold": 0}
        self.client = client
        self.engines = tuple(client.core_engines)
        self.pick = client.get_core_engine_for_request
        self.routes = OrderedDict()
        self.limit = limit
        self.max_active = max_active
        self.stripe_new = stripe_new
        self.cursor = 0

    def _explicit(self, req, rank):
        # Use Core's existing accounting. Never forward a modified request.
        req.data_parallel_rank = rank
        try:
            return self.pick(req)
        finally:
            req.data_parallel_rank = None

    def _next_cold_rank(self):
        # Only for equal-length replay. Avoid permanently skewing ownership
        # when one engine spends longer compiling its first prefill.
        c = self.client
        for i in range(len(self.engines)):
            rank = (self.cursor + i) % len(self.engines)
            waiting, running, pressure = c.lb_engines[rank]
            busy = max(waiting + running, c.engine_inflight[self.engines[rank]])
            if busy < self.max_active and pressure < 0.95:
                self.cursor = (rank + 1) % len(self.engines)
                return rank
        return None

    def __call__(self, req):
        c = self.client
        if (
            tuple(c.core_engines) != self.engines
            or c.client_count != 1
            or len(c.lb_engines) != len(self.engines)
        ):
            self.routes.clear()
            return self.pick(req)
        if req.request_id in c.reqs_in_flight or req.request_id in c.streaming_reqs:
            return self.pick(req)
        key = prompt_key(req)
        if key is None:
            return self.pick(req)
        rank = self.routes.get(key)
        if rank is not None:
            waiting, running, pressure = c.lb_engines[rank]
            load = max(waiting + running, c.engine_inflight[self.engines[rank]])
            if (
                (not waiting or self.stripe_new)
                and pressure < 0.95
                and load < self.max_active + self.warm_queue
            ):
                self.counters["wait" if load >= self.max_active else "warm"] += 1
                self.routes.move_to_end(key)
                return self._explicit(req, rank)
            self.counters["pressure" if pressure >= 0.95 else "spill"] += 1
        else:
            self.counters["cold"] += 1
        cold = self._next_cold_rank() if rank is None and self.stripe_new else None
        chosen = self.pick(req) if cold is None else self._explicit(req, cold)
        self.routes[key] = self.engines.index(chosen)
        self.routes.move_to_end(key)
        if len(self.routes) > self.limit:
            self.routes.popitem(last=False)
        return chosen
