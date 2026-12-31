# SPDX-License-Identifier: Apache-2.0
"""Numerical gate for a tuned KDA provider, including speculative state writes.

Run only on an idle HCU. This does not install a serving patch.
"""
from __future__ import annotations

import importlib

import pytest
import torch

NATIVE_RECURRENT_MODULE = "vllm.models.kimi_k3.amd.ops.third_party.kda.fused_recurrent"


@pytest.fixture(autouse=True)
def bounded_cpu_oracle_threads():
    # Small per-head recurrences suffer from large OpenMP pools on this host.
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def make_case(lengths, heads=24, *, lower_bound=-5.0, padded=False):
    torch.manual_seed(20261124)
    device = "cuda"
    tokens = sum(lengths)
    dim = 128
    # KDA Q/K/V are separate views of one merged, row-strided projection.
    merged = torch.randn(1, tokens, heads * 3, dim, device=device,
                         dtype=torch.bfloat16) * 0.1
    q, k, v = merged.split(heads, dim=2)
    gate_pack = torch.randn(1, tokens, heads, dim + 1, device=device,
                            dtype=torch.bfloat16) * 0.2
    raw_g = gate_pack[..., :dim]
    # Match the real dense inner dimensions while retaining a row stride.
    raw_g = raw_g.contiguous()
    raw_beta = gate_pack[..., dim].contiguous()
    width = max(max(lengths), 1)
    rows = len(lengths)
    # Reserve an unused column to exercise a nontrivial index row stride.
    indices = torch.arange(1, rows * (width + 1) + 1, device=device,
                           dtype=torch.int32).reshape(rows, width + 1)[:, :width]
    accepted = (torch.arange(rows, device=device, dtype=torch.int32) % width) + 1
    state = torch.randn(rows * (width + 1) + 1, heads, dim, dim,
                        device=device, dtype=torch.float32) * 0.02
    if padded:
        indices[-1].zero_()
        accepted[-1] = 1
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    kwargs = dict(q=q, k=k, v=v, raw_g=raw_g, raw_beta=raw_beta,
                  A_log=torch.randn(heads, device=device) * 0.1,
                  dt_bias=torch.randn(heads * dim, device=device) * 0.1,
                  lower_bound=lower_bound,
                  cu_seqlens=torch.tensor(offsets, device=device, dtype=torch.int32),
                  ssm_state_indices=indices, num_accepted_tokens=accepted)
    return kwargs, state


def cpu_oracle(kwargs, initial_state):
    """Independent float64 recurrence; preserve every untouched pool slot."""
    kw = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
          for k, v in kwargs.items()}
    state = initial_state.detach().cpu().double().clone()
    q, k, v = (kw[n].double() for n in ("q", "k", "v"))
    output = torch.full_like(v, 73.0)
    indices, accepted, offsets = (kw[n] for n in (
        "ssm_state_indices", "num_accepted_tokens", "cu_seqlens"))
    heads, dim = q.shape[-2:]
    for row in range(len(offsets) - 1):
        begin, end = int(offsets[row]), int(offsets[row + 1])
        if begin == end:
            continue
        source = int(indices[row, int(accepted[row]) - 1])
        if source <= 0:
            output[0, begin] = 0
            continue
        h = state[source].clone()
        for step, token in enumerate(range(begin, end)):
            qt, kt = q[0, token], k[0, token]
            qt = qt / (qt.square().sum(-1, keepdim=True) + 1e-6).sqrt() / dim**0.5
            kt = kt / (kt.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            raw = kw["raw_g"][0, token].double() + kw["dt_bias"].double().view(heads, dim)
            a = kw["A_log"].double().exp()[:, None]
            if kw["lower_bound"] is None:
                gate = -a * torch.nn.functional.softplus(raw)
            else:
                gate = kw["lower_bound"] * torch.sigmoid(a * raw)
            h = h * gate.exp()[:, None, :]
            residual = v[0, token] - (h * kt[:, None, :]).sum(-1)
            beta = kw["raw_beta"][0, token].double().sigmoid()
            h = h + (residual * beta[:, None])[:, :, None] * kt[:, None, :]
            output[0, token] = (h * qt[:, None, :]).sum(-1)
            destination = int(indices[row, step])
            if destination > 0:
                state[destination] = h
    return output.to(torch.bfloat16), state.float()


@pytest.mark.parametrize("lengths,padded,lower_bound", [
    ((8,) * 16, False, -5.0),  # actual DP-local verify shape: 16 x 8
    ((5,) * 16, False, -5.0),  # explicit draft-budget tuning experiment
    ((6,) * 16, False, -5.0),
    ((8, 3, 1, 0), False, -5.0),  # ragged and zero-length graph padding
    ((8, 8, 1), True, -5.0),  # NULL_BLOCK_ID=0 must remain untouched
    ((1,) * 16, False, -5.0),
    ((8, 3), False, None),
])
@pytest.mark.hcu
def test_tuned_kda_matches_native_and_oracle(lengths, padded, lower_bound):
    if not torch.cuda.is_available():
        pytest.skip("HCU is required")
    native = importlib.import_module(NATIVE_RECURRENT_MODULE).fused_recurrent_kda
    candidate = pytest.importorskip("boltops.fla.kda").fused_recurrent_kda
    kw, initial = make_case(lengths, padded=padded, lower_bound=lower_bound)
    expected_out, expected_state = cpu_oracle(kw, initial)
    results = []
    for fn in (native, candidate):
        state = initial.clone()
        output = torch.full_like(kw["v"], 73.0)
        actual, final = fn(**kw, initial_state=state, out=output)
        torch.cuda.synchronize()
        assert actual.data_ptr() == output.data_ptr()
        assert final.data_ptr() == state.data_ptr()
        torch.testing.assert_close(actual.cpu(), expected_out, rtol=1e-2, atol=2e-4)
        torch.testing.assert_close(final.cpu(), expected_state, rtol=2e-4, atol=2e-6)
        # A second invocation consumes state written by the first invocation.
        second_expected, second_state = cpu_oracle(kw, state)
        again, final = fn(**kw, initial_state=state, out=output)
        torch.cuda.synchronize()
        torch.testing.assert_close(again.cpu(), second_expected, rtol=1e-2, atol=2e-4)
        torch.testing.assert_close(final.cpu(), second_state, rtol=2e-4, atol=2e-6)
        results.append((actual.clone(), final.clone()))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-2, atol=2e-4)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=2e-4, atol=2e-6)
