# SPDX-License-Identifier: Apache-2.0
"""Reuse native vLLM block IDs between overlapping, explicitly salted prompts."""
from copy import copy
from functools import wraps
from threading import Lock
from weakref import WeakKeyDictionary

from msgspec.msgpack import encode

from vllm.v1.core import kv_cache_utils

_MIN_TOKENS = 8192
_MAX_TOKENS = 65536


class LivePrefix:
    """One entry owned by a live Request. Only the input thread populates it."""

    def __init__(self, block_size):
        self.block_size = block_size
        self.stride = 16 * block_size
        self._lock = Lock()
        self.clear()

    def clear(self):
        # Swap the table. An in-flight input thread cannot republish old data
        # into the new generation, even if reset occurs during native hashing.
        with self._lock:
            self._live = WeakKeyDictionary()

    def discard(self, req):
        # EngineCore can retain the last input even after scheduler retirement.
        with self._lock:
            self._live.pop(req, None)

    def wrap(self, native):
        @wraps(native)
        def block_hasher(req):
            # Called during Request construction, before resumable and
            # skip_reading_prefix_cache are assigned. All updates stay native.
            if (req.block_hashes or req.num_output_tokens or not req.cache_salt
                    or req.sampling_params is None
                    or req.num_tokens < _MIN_TOKENS or req.max_tokens != 1
                    or req.lora_request is not None or req.mm_features
                    or req.prompt_embeds is not None or req.prompt_is_token_ids is not None
                    or req.prompt_token_ids is None or req.get_skip_reading_prefix_cache()):
                return native(req)
            return self._compute(req, native)

        return block_hasher

    def _compute(self, req, native):
        with self._lock:
            live = self._live
            prev = next(iter(live.values()), None)
        key = (req.client_index, req.cache_salt, kv_cache_utils.NONE_HASH)
        ids = req.prompt_token_ids
        stride = self.stride
        stop = min(len(ids), _MAX_TOKENS) // stride * stride
        count = stop // self.block_size
        head = encode(ids[:stride])

        # Keep a bounded snapshot on a cold miss. Defer encoding the rest
        # until the next request confirms locality, so even request #2 can
        # reuse the prefix without charging every cold prompt for encoding.
        if prev is None or key != prev[0] or head != prev[1][0]:
            hashes = native(req)
            chunks = [head]
            if prev is None:
                pending = tuple(ids) if stop == len(ids) else tuple(ids[:stop])
            else:
                # On a change of scope or prefix, retain just the first
                # group until a second prompt confirms the new locality.
                count = stride // self.block_size
                pending = ()
        else:
            # Compare exact serialized integer sequences. Never skip over a
            # mismatch or infer a KV hit: the scheduler still checks residency.
            _, previous, prior_hashes, pending = prev
            if pending:
                previous = previous + [encode(pending[i:i + stride])
                                       for i in range(stride, len(pending), stride)]
            pending = ()
            chunks = [head]
            chunks.extend(encode(ids[i:i + stride]) for i in range(stride, stop, stride))
            matched = 0
            for old, new in zip(previous, chunks):
                if old != new:
                    break
                matched += stride // self.block_size

            # Give the native continuation path a private list. The caller
            # appends the returned hashes to the real Request exactly once.
            view = copy(req)
            view.block_hashes = list(prior_hashes[:matched])
            hashes = view.block_hashes + native(view)
        with self._lock:
            live.clear()
            if len(hashes) >= count:
                live[req] = (key, chunks, tuple(hashes[:count]), pending)
        return hashes


def install_input_reuse():
    """The engine constructs its native hasher *after* scheduler init."""
    from vllm.v1.engine.core import EngineCore

    original = EngineCore.preprocess_add_request
    if getattr(original, "_hcu_live_prefix", False) is True:
        return

    @wraps(original)
    def preprocess(engine, request):
        reuse = getattr(getattr(engine, "scheduler", None), "_hcu_input_prefix", None)
        if isinstance(reuse, LivePrefix) and engine.request_block_hasher is not None:
            if getattr(engine, "_hcu_prefix_wrapper", None) is not engine.request_block_hasher:
                reuse.clear()
                engine._hcu_prefix_wrapper = reuse.wrap(engine.request_block_hasher)
                engine.request_block_hasher = engine._hcu_prefix_wrapper
        return original(engine, request)

    preprocess._hcu_live_prefix = True
    EngineCore.preprocess_add_request = preprocess
