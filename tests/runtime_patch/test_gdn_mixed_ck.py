# SPDX-License-Identifier: Apache-2.0
"""Portable mixed GDN dispatch, ownership, and sequence boundary checks."""

from types import SimpleNamespace as NS

import pytest
import torch


def _adapter():
    from vllm_hcu.patch.worker.op_opt import _gdn_mixed_ck

    return _gdn_mixed_ck


@pytest.mark.parametrize("cuts,ok", [
    ([0, 8192], True), ([0, 2, 21009], True), ([0, 91, 91, 23000], False),
    ([1, 18661], False), ([0, 100, 90, 16128], False), ([0, 30001], False),
    ([0, 1, 21119], False), ([0, 3, 6, 9, 11, 19555], False),
])
def test_ranges(cuts, ok):
    cpu = torch.tensor(cuts)
    cu = cpu.clone()
    chunks = torch.empty(2)
    mod = _adapter()
    mod.tag(cu, cpu, chunks)
    cpu.fill_(0)
    value = getattr(chunks, mod._PLAN, None)
    assert (value is not None) == ok
    if ok:
        assert value[0] is cu and value[1] == tuple(cuts)
        mod.tag(cu, cpu, chunks)
        assert not hasattr(chunks, mod._PLAN)


def test_distinct_initial_and_final_states():
    mod = _adapter()
    x = torch.arange(1, 11).view(10, 1)
    out = torch.full((14, 1), -1)
    initial = torch.tensor([[34], [91], [61]])

    def ck(q, k, v, g, beta, *, initial_state, **kw):
        assert kw == dict(output_final_state=True, use_exp2=False,
                          transpose_state=True, scale=128**-0.5)
        assert torch.equal(q, k) and torch.equal(k, v)
        assert torch.equal(g, q) and torch.equal(beta, q)
        result = q.cumsum(0) + initial_state
        return result, result[-1:]

    last = mod.write_prefills(ck, [x] * 5, initial, (0, 2, 6, 10), out[3:13])
    assert out.flatten().tolist() == [
        -1, -1, -1, 35, 37, 94, 98, 103, 109, 68, 76, 85, 95, -1,
    ]
    assert last.flatten().tolist() == [37, 109, 95]
    assert initial.flatten().tolist() == [34, 91, 61]


@pytest.mark.parametrize("case", [
    "ok", "wrong_cu", "padded", "capture", "tp", "spec", "zero_decode",
    "slots", "wrong_state", "bad_shape", "grad", "gqa", "length", "long",
])
def test_plan(monkeypatch, case):
    mod = _adapter()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: case == "capture")

    class FakeDevice(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    n = 9194
    loc = empty(3, dtype=torch.int32)
    indices = empty(1, dtype=torch.int32)
    mod.tag(loc, torch.tensor([0, 192, 9192], dtype=torch.int32), indices)
    layer = NS(tp_size=2 if case == "tp" else 1, gqa_interleaved_layout=case == "gqa",
               head_k_dim=128, head_v_dim=128, num_k_heads=16, num_v_heads=32,
               kv_cache=(None, empty(8, 32, 128, 128,
                                      dtype=torch.float32 if case != "wrong_state" else torch.bfloat16)))
    md = NS(spec_sequence_masks=[] if case == "spec" else None, num_spec_decodes=0, num_spec_decode_tokens=0,
            num_decodes=0 if case == "zero_decode" else 2,
            num_prefills=2, num_decode_tokens=2, num_prefill_tokens=n - 2,
            num_actual_tokens=n + int(case == "length"), chunk_indices=indices,
            prefill_query_start_loc=loc.clone() if case == "wrong_cu" else loc,
            prefill_has_initial_state=empty(2, dtype=torch.bool), has_initial_state=empty(4, dtype=torch.bool),
            prefill_state_indices=empty(3 if case == "slots" else 2, dtype=torch.int32),
            non_spec_state_indices_tensor=empty(4, dtype=torch.int32),
            non_spec_query_start_loc=empty(5, dtype=torch.int32))
    x = empty(n + int(case == "padded"), 8192).as_subclass(FakeDevice)
    b = empty(n, 32)
    if case == "long":
        md.num_decode_tokens = 3
    with torch.set_grad_enabled(case == "grad"):
        plan = mod.plan(layer, md, x, b, b, empty(n, 32, 64 if case == "bad_shape" else 128))
    assert plan == ((0, 192, 9192) if case == "ok" else None)
