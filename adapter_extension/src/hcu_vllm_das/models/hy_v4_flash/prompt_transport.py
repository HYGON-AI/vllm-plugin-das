# SPDX-License-Identifier: Apache-2.0
"""Avoid unpickling the same long prompt into two sets of Python integers.

The V2 scheduler sends prompt_token_ids and prefill_token_ids to every MP
worker. A fresh text request carries the same tokens in both. Encode them
once for transport only. Rebuild plain, independently mutable lists on the
reader before the shared-memory buffer is released.
"""

from array import array
from functools import cache
import pickle

import numpy as np
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.scheduler import Scheduler


@cache
def _token_table():
    # One immutable, bounded table of integers per worker. Never cache prompts
    # or index it with a negative token ID.
    table = np.arange(1 << 17, dtype=object)
    table.flags.writeable = False
    return table


def _plain_request(fields):
    return NewRequestData(**fields)


def _restore(fields, payload):
    ids = np.frombuffer(payload, dtype=np.int32)
    table = _token_table()
    if ids.min() >= 0 and ids.max() < len(table):
        tokens = table[ids].tolist()
    else:
        tokens = ids.tolist()
    return NewRequestData(**fields, prompt_token_ids=tokens, prefill_token_ids=tokens.copy())


class _PromptRequest(NewRequestData):
    def __reduce_ex__(self, protocol):
        fields = vars(self).copy()
        prompt = fields.pop("prompt_token_ids")
        prefill = fields.pop("prefill_token_ids")
        if prompt and prompt == prefill and prompt is not prefill:
            try:
                ids = array("i", prompt)
            except (OverflowError, TypeError):
                pass
            else:
                if ids.itemsize == 4:
                    payload = pickle.PickleBuffer(ids) if protocol >= 5 else ids.tobytes()
                    return _restore, (fields, payload)
        # A resumed or mixed request may carry a different prefill sequence.
        return _plain_request, (vars(self),)


class _CompactPrompts:
    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        if request.kv_transfer_params and request.kv_transfer_params.get("do_remote_prefill"):
            from .mooncake_prefix import remote_prefix_hit

            hit = remote_prefix_hit(self, request, max_cache_hit_length)
            if hit is not None:
                return hit
        return super()._get_local_prefix_cache_hit(request, max_cache_hit_length)

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        for i, request in enumerate(output.scheduled_new_reqs):
            if (type(request) is NewRequestData
                    and type(request.prompt_token_ids) is list
                    and type(request.prefill_token_ids) is list
                    and request.prompt_embeds is None
                    and request.prompt_is_token_ids is None
                    and not request.mm_features):
                output.scheduled_new_reqs[i] = _PromptRequest(**vars(request))
        return output


class FlashScheduler(_CompactPrompts, Scheduler):
    pass


class FlashAsyncScheduler(_CompactPrompts, AsyncScheduler):
    pass
