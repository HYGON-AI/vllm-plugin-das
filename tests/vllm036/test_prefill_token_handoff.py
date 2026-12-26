import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from hcu_vllm_das.dsv41.prefill_tokens import compact_prefill_tokens, configure_prompt_staging
from vllm.v1.core.sched.output import NewRequestData


def request(prompt, history):
    return NewRequestData("r", prompt, [], None, None, ([0, 7],), 512, None,
                          prefill_token_ids=history)


@pytest.mark.parametrize("alias", [True, False])
def test_long_prompt_round_trip(alias):
    prompt = list(range(51200))
    src = request(prompt, prompt if alias else prompt.copy())
    src.extra = "preserved"
    items = [src]
    compact_prefill_tokens(items)
    payload = pickle.dumps(items, protocol=5)
    restored, = pickle.loads(payload)
    assert type(restored) is NewRequestData
    assert vars(restored) == vars(src)
    assert type(restored.prompt_token_ids) is type(restored.prefill_token_ids) is list
    assert (restored.prefill_token_ids is restored.prompt_token_ids) is alias
    assert items[0] is not src


def test_distinct_resumed_and_short_histories():
    prompt = [1] * 4096
    skipped = [request(prompt, prompt+[5]), request([1], [1]), request(None, prompt)]
    multimodal = request(prompt, prompt)
    multimodal.mm_features = [object()]
    skipped.append(multimodal)
    items = skipped.copy()
    compact_prefill_tokens(items)
    assert all(a is b for a,b in zip(items, skipped))


def test_staged_values_are_contiguous_and_clearable():
    tokens = SimpleNamespace(write_contents=object(), _staged_write_contents=[])
    configure_prompt_staging(SimpleNamespace(req_states=SimpleNamespace(all_token_ids=tokens)))
    buf = tokens._staged_write_contents
    buf.extend(list(range(4096)))
    buf.extend([9, 11])
    buf.append(13)
    target = np.empty(len(buf), dtype=np.int32)
    target[:] = buf
    assert target.tolist() == list(range(4096))+[9, 11, 13]
    buf.clear()
    assert not buf
    buf.extend([5])
    assert list(buf) == [5]


def test_contents_rechecked_when_the_scheduler_output_is_sent():
    prompt = [4] * 4096
    req = request(prompt, prompt.copy())
    items = [req]
    compact_prefill_tokens(items)
    req.prefill_token_ids[-1] = 11
    restored, = pickle.loads(pickle.dumps(items, protocol=5))
    assert type(restored) is NewRequestData
    assert restored.prompt_token_ids[-1] == 4
    assert restored.prefill_token_ids[-1] == 11

def test_batch_shares_only_equal_wire_prefixes():
    prefix = list(range(6000))
    rows = [prefix + [i] for i in range(4)]
    rows[2][100] = -17  # Same length and endpoints, different contents.
    inputs = [request(row, row if i == 0 else row.copy()) for i, row in enumerate(rows)]
    for req in inputs:
        req.num_computed_tokens = len(prefix)
    wires = inputs.copy()
    compact_prefill_tokens(wires)
    inputs[3].prompt_token_ids[8] = inputs[3].prefill_token_ids[8] = -11
    blob = pickle.dumps(wires, protocol=5)
    result = pickle.loads(blob)
    assert len(blob) < 4 * len(prefix) * 4
    for expected, actual in zip(inputs, result, strict=True):
        assert type(actual) is NewRequestData and vars(actual) == vars(expected)
        assert (actual.prompt_token_ids is actual.prefill_token_ids) == (
            expected.prompt_token_ids is expected.prefill_token_ids)
    result[0].prompt_token_ids[0] = -1
    assert result[1].prompt_token_ids[0] == 0
    inputs[0].prompt_token_ids[50] = -9
    again = pickle.loads(pickle.dumps(wires, protocol=5))
    assert again[0].prompt_token_ids == inputs[0].prompt_token_ids
