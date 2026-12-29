# SPDX-License-Identifier: Apache-2.0
"""Exercise the MP wire format and the original scheduler API without a GPU."""

from dataclasses import asdict
import pickle
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.scheduler import Scheduler

from hcu_vllm_das.dsa_cache_layout import _select_flash_scheduler
from hcu_vllm_das.models.hy_v4_flash.prompt_transport import (
    FlashAsyncScheduler,
    FlashScheduler,
)


def _request(prompt, prefill, **kw):
    return NewRequestData(
        req_id="a", prompt_token_ids=prompt, prefill_token_ids=prefill,
        mm_features=[], block_ids=([42, 7], [13]), num_computed_tokens=7,
        sampling_params=None, pooling_params=None, lora_request=None, **kw,
    )


def _schedule(monkeypatch, original, async_mode=False):
    parent, child = ((AsyncScheduler, FlashAsyncScheduler) if async_mode
                     else (Scheduler, FlashScheduler))
    other = object()

    def schedule(self, throttle_prefills=False):
        assert throttle_prefills
        return SimpleNamespace(scheduled_new_reqs=[original], other=other)

    monkeypatch.setattr(parent, "schedule", schedule)
    output = child.__new__(child).schedule(throttle_prefills=True)
    assert output.other is other
    return output.scheduled_new_reqs[0]


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("protocol", [4, 5])
def test_wire_shape(monkeypatch, async_mode, protocol):
    tokens = list(range(90000)) * 3
    original = _request(tokens, tokens.copy())
    wire = _schedule(monkeypatch, original, async_mode)
    assert type(original) is NewRequestData
    assert wire.prompt_token_ids is original.prompt_token_ids
    buffers = []
    options = dict(buffer_callback=buffers.append) if protocol == 5 else {}
    blob = pickle.dumps(wire, protocol=protocol, **options)
    before = pickle.dumps(original, protocol=protocol)
    assert len(blob) + sum(b.raw().nbytes for b in buffers) < len(before)
    assert bool(buffers) == (protocol == 5)
    restored = pickle.loads(blob, buffers=buffers)
    for buf in buffers:
        buf.raw()[:4] = b"\x00\x01\x00\x00"
        buf.release()
    assert type(restored) is NewRequestData
    assert type(restored.prompt_token_ids) is type(restored.prefill_token_ids) is list
    assert asdict(original) == asdict(restored)
    assert type(restored.prompt_token_ids[60000]) is int
    assert restored.prompt_token_ids[60000] is restored.prefill_token_ids[60000]
    restored.prefill_token_ids[0] = 41
    assert restored.prompt_token_ids[0] == 0


@pytest.mark.parametrize(("prompt", "prefill"), [
    (None, None), ([], []), ([42], [42, 7]), ([13, 9], [13, 8]),
    ([-1, 2**18], [-1, 2**18]), ([2**32], [2**32]),
])
def test_preserve_noncanonical_requests(monkeypatch, prompt, prefill):
    original = _request(prompt, prefill)
    restored = pickle.loads(pickle.dumps(_schedule(monkeypatch, original)))
    assert type(restored) is NewRequestData
    assert original == restored


def test_do_not_mutate_shared_or_mixed_inputs(monkeypatch):
    ids = [10, 15]
    original = _request(ids, ids)
    restored = pickle.loads(pickle.dumps(_schedule(monkeypatch, original)))
    assert restored.prompt_token_ids is restored.prefill_token_ids
    mixed = _request(ids, ids.copy(), prompt_is_token_ids=[True, False])
    assert _schedule(monkeypatch, mixed) is mixed


@pytest.mark.parametrize("async_mode", [False, True])
def test_preserve_scheduler_choice(async_mode):
    scheduler = SimpleNamespace(async_scheduling=async_mode, scheduler_cls=None)
    hf = SimpleNamespace(model_type="other")
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=hf),
                             scheduler_config=scheduler, use_v2_model_runner=True)
    _select_flash_scheduler(config)
    assert scheduler.scheduler_cls is None
    hf.model_type = "hy_v4_flash"
    config.use_v2_model_runner = False
    _select_flash_scheduler(config)
    assert scheduler.scheduler_cls is None
    config.use_v2_model_runner = True
    scheduler.scheduler_cls = "custom.Scheduler"
    _select_flash_scheduler(config)
    assert scheduler.scheduler_cls == "custom.Scheduler"
    scheduler.scheduler_cls = None
    _select_flash_scheduler(config)
    _select_flash_scheduler(config)
    expected = FlashAsyncScheduler if async_mode else FlashScheduler
    assert scheduler.scheduler_cls == expected.__module__ + "." + expected.__name__
