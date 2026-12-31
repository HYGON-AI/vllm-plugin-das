# SPDX-License-Identifier: Apache-2.0
"""Optional prompt affinity for single-client DP8 prefix-cache replay."""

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

    def __init__(self, client, limit=4096, max_active=16):
        if len(client.core_engines) != 8 or client.client_count != 1:
            raise ValueError("Expected one API client with 8 local engines")
        if limit < 1 or max_active < 1:
            raise ValueError("Invalid route limits")
        self.client = client
        self.engines = tuple(client.core_engines)
        self.pick = client.get_core_engine_for_request
        self.routes = OrderedDict()
        self.limit = limit
        self.max_active = max_active
        self.cursor = 0

    def __call__(self, req):
        c = self.client
        if tuple(c.core_engines) != self.engines or c.client_count != 1 or len(c.lb_engines) != 8:
            self.routes.clear()
            return self.pick(req)
        if req.request_id in c.reqs_in_flight or req.request_id in c.streaming_reqs:
            return self.pick(req)
        key = prompt_key(req)
        if key is None:
            return self.pick(req)

        rank = self.routes.get(key)
        if rank is None:
            # Balance new sequences over eight local ranks. Avoid permanently
            # skewing an affinity table due to transient pipeline stalls.
            rank = self.cursor
            self.cursor = (self.cursor + 1) % len(self.engines)
            limit = self.max_active
        else:
            limit = self.max_active + 2
        waiting, running, pressure = c.lb_engines[rank]
        depth = max(waiting + running, c.engine_inflight[self.engines[rank]])
        if pressure >= 0.90 or depth >= limit or waiting > 2:
            chosen = self.pick(req)
            # Never overwrite a valid cached owner on one temporary spill.
            if key in self.routes:
                return chosen
            rank = self.engines.index(chosen)
        else:
            req.data_parallel_rank = rank
            try:
                chosen = self.pick(req)
            finally:
                req.data_parallel_rank = None
        self.routes[key] = rank
        self.routes.move_to_end(key)
        if len(self.routes) > self.limit:
            self.routes.popitem(last=False)
        return chosen
