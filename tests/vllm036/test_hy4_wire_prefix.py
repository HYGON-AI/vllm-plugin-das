import pickle
from vllm.v1.core.sched.output import NewRequestData
from hcu_vllm_das.models.hy4_standard.typed_tokens import compact_prefill_tokens


def test_shared_prompt_wire_preserves_mismatches():
    reqs = []
    expected = []
    for i in range(8):
        ids = list(range(122112))
        ids[-1] = i
        if i == 5:
            ids[100] = 22
        expected.append(ids)
        reqs.append(NewRequestData(
            req_id=str(i), prompt_token_ids=ids, prefill_token_ids=ids.copy(),
            mm_features=[], sampling_params=None, pooling_params=None,
            block_ids=([],), num_computed_tokens=115968, lora_request=None))
    compact_prefill_tokens(reqs)
    data = pickle.dumps(reqs, protocol=5)
    print('message bytes', len(data))
    assert len(data) < 1300000
    restored = pickle.loads(data)
    for r, ids in zip(restored, expected):
        assert type(r) is NewRequestData
        assert list(r.prompt_token_ids) == list(r.prefill_token_ids) == ids
        assert r.prompt_token_ids is not r.prefill_token_ids
    restored[0].prompt_token_ids[0] = 42
    assert restored[1].prompt_token_ids[0] == restored[0].prefill_token_ids[0] == 0
