# SPDX-License-Identifier: Apache-2.0
"""Share verified prefix bytes only within one PCP scheduler message."""
from array import array
import struct

from vllm.v1.core.sched.output import NewRequestData


def _restore(state, prefix, suffix, shared):
    ids = array('i')
    ids.frombytes(prefix)
    ids.frombytes(suffix)
    req = NewRequestData.__new__(NewRequestData)
    vars(req).update(state)
    req.prompt_token_ids = ids
    req.prefill_token_ids = ids if shared else ids[:]
    return req


class _TypedPrompt(NewRequestData):
    __slots__ = ('prefix',)

    def __reduce_ex__(self, protocol):
        ids = self.prompt_token_ids
        state = vars(self).copy()
        del state['prompt_token_ids'], state['prefill_token_ids']
        payload = ids.tobytes()
        prefix = self.prefix if payload.startswith(self.prefix) else b''
        return _restore, (state, prefix, payload[len(prefix):], self.prefill_token_ids is ids)


def compact_prefill_tokens(requests):
    if array('i').itemsize != 4:
        return
    prefixes = {}
    for i, req in enumerate(requests):
        if type(req) is not NewRequestData:
            continue
        prompt = req.prompt_token_ids
        if (type(prompt) is not list or len(prompt) < 4096 or req.mm_features
                or req.prompt_embeds is not None or req.prompt_is_token_ids is not None
                or type(req.prefill_token_ids) is not list or req.prefill_token_ids != prompt):
            continue
        try:
            ids = array('i')
            ids.frombytes(struct.pack(f'={len(prompt)}i', *prompt))
        except (struct.error, OverflowError):
            continue
        packed = _TypedPrompt.__new__(_TypedPrompt)
        vars(packed).update(vars(req))
        packed.prompt_token_ids = ids
        packed.prefill_token_ids = ids if req.prefill_token_ids is prompt else ids[:]
        count = req.num_computed_tokens
        packed.prefix = b''
        if len(requests) > 1 and type(count) is int and 4096 <= count <= len(ids):
            if count not in prefixes:
                prefixes[count] = ids[:count].tobytes()
            packed.prefix = prefixes[count]
        requests[i] = packed
