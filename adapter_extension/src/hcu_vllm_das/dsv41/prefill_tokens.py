# SPDX-License-Identifier: Apache-2.0
"""Compact long, identical V2 prompt histories for local PCP worker RPC."""
from array import array
import struct

from vllm.v1.core.sched.output import NewRequestData

_MIN_PACKED_TOKENS = 4096


def _restore_request(state):
    request = NewRequestData.__new__(NewRequestData)
    vars(request).update(state)
    return request


def _unpack_ids(payload):
    ids = array("i")
    ids.frombytes(payload)
    return ids.tolist()


class _WirePrefix:
    """Pickle memoizes one decoded prefix within this scheduler message."""

    def __init__(self, data):
        self.data = data

    def __reduce__(self):
        return _unpack_ids, (self.data,)


def _restore_tokens(state, payload, aliased, prefix=None):
    if prefix is None:
        prompt = _unpack_ids(payload)
    else:
        prompt = prefix.copy()
        prompt.extend(_unpack_ids(payload))
    request = _restore_request(state)
    request.prompt_token_ids = prompt
    request.prefill_token_ids = prompt if aliased else prompt.copy()
    return request


class _CompactPrompt(NewRequestData):
    __slots__ = ("_wire_prefix",)

    def __reduce_ex__(self, protocol):
        prompt = self.prompt_token_ids
        if prompt != self.prefill_token_ids:
            return _restore_request, (vars(self),)
        try:
            payload = struct.pack(f"={len(prompt)}i", *prompt)
        except (struct.error, OverflowError):
            return _restore_request, (vars(self),)
        state = vars(self).copy()
        del state["prompt_token_ids"], state["prefill_token_ids"]
        aliased = self.prefill_token_ids is prompt
        prefix = getattr(self, "_wire_prefix", None)
        if prefix is not None and payload.startswith(prefix.data):
            return _restore_tokens, (state, payload[len(prefix.data):], aliased, prefix)
        return _restore_tokens, (state, payload, aliased)


def compact_prefill_tokens(requests):
    if array("i").itemsize != 4:
        return
    seen = {}
    for i, req in enumerate(requests):
        if type(req) is not NewRequestData:
            continue
        prompt, history = req.prompt_token_ids, req.prefill_token_ids
        if (type(prompt) is not list or type(history) is not list
                or len(prompt) < _MIN_PACKED_TOKENS or req.mm_features
                or req.prompt_embeds is not None or req.prompt_is_token_ids is not None
                or len(prompt) != len(history)):
            continue
        wire_request = _CompactPrompt.__new__(_CompactPrompt)
        vars(wire_request).update(vars(req))
        requests[i] = wire_request
        count = req.num_computed_tokens
        if (len(requests) > 1 and type(count) is int
                and _MIN_PACKED_TOKENS <= count <= len(prompt)
                and type(prompt[0]) is int and type(prompt[count - 1]) is int):
            # Endpoints select a candidate cheaply. Serialization checks every byte.
            key = (count, prompt[0], prompt[count - 1])
            first = seen.setdefault(key, wire_request)
            if first is not wire_request:
                prefix = getattr(first, "_wire_prefix", None)
                if prefix is None:
                    try:
                        packed = struct.pack(f"={count}i", *first.prompt_token_ids[:count])
                    except (struct.error, OverflowError):
                        continue
                    prefix = first._wire_prefix = _WirePrefix(packed)
                wire_request._wire_prefix = prefix


class _TokenWriteBuffer(array):
    def clear(self):
        del self[:]

    def extend(self, values):
        if type(values) is list and len(values) >= _MIN_PACKED_TOKENS:
            self.frombytes(struct.pack(f"={len(values)}i", *values))
        else:
            super().extend(values)


def configure_prompt_staging(runner):
    # Core owns the UVA slots, stream ordering, device copies and write kernel.
    # Only all_token_ids is an int32 token stream with this packing contract.
    states = getattr(runner, "req_states", None)
    tokens = getattr(states, "all_token_ids", None)
    if (tokens is not None and tokens.write_contents is not None
            and type(tokens._staged_write_contents) is list
            and not tokens._staged_write_contents and array("i").itemsize == 4):
        tokens._staged_write_contents = _TokenWriteBuffer("i")
