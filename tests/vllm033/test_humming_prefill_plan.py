# SPDX-License-Identifier: Apache-2.0
"""Opt-in CPU checks for the installed Humming HIP PrefillPlan."""
import os
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

# Direct pytest discovery bypasses the portable runner. Collect no cases
# unless explicitly enabled, including when invoked with --noconftest.
__test__ = os.getenv("RUN_HUMMING_PREFILL_PLAN") == "1"


@pytest.mark.parametrize("descriptor,rows,live", [
    (True, 4098, 4098), (True, 4082, 4082), (True, 4098, 0),
    (False, 4098, 4098), (False, 4082, 4082), (False, 0, 0),
])
def test_humming_plan_splits_uneven_pcp8(monkeypatch, descriptor, rows, live):
    import torch
    import humming.ops.hip_megamoe as hip
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4

    # Exercise the provider's real Python forward, replacing only IPC and
    # device launches. Two complete requests of 16383 and 16385 give
    # [4082, 4098, ...] with the same two launches on all PCP8 ranks.
    spec = hip.MoESpec(8, 448, 6, 5120, 2304, 4096)
    plan = object.__new__(hip.HummingMegaMoEPrefillPlan)
    plan.spec, plan.device = spec, torch.device("meta")
    maximum = Mock(return_value=4098)
    plan.arena = NS(_closed=False, _retired=False, _prefill_graph_captured=False, cu_count=64,
                    all_reduce_int64=maximum)
    calls = []

    def launch(q, scale, ids, weights, w13, w2, *, x_bf16, out, launch_cap, **kwargs):
        n = x_bf16.shape[0]
        assert x_bf16.shape == out.shape == (n, 5120)
        assert ids.shape == weights.shape == (n, 6)
        start = min(len(calls) * 4096, live)
        assert x_bf16.storage_offset() == out.storage_offset() == start * 5120
        assert ids.storage_offset() == weights.storage_offset() == start * 6
        calls.append((launch_cap, n))

    plan._run_single_chunk = launch
    ctx = NS(batch_descriptor=NS(num_tokens=4098) if descriptor else None,
             additional_kwargs={"hcu_dsv41_pcp_replay_live_rows": live})
    monkeypatch.setattr(w4, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(w4, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ex = object.__new__(w4._HummingExperts)
    ex.buffer = plan
    with torch.device("meta"):
        ex.l1 = torch.empty(spec.w13_n32_shape, dtype=torch.int32), torch.empty(56, 4608)
        ex.l2 = torch.empty(spec.w2_n32_shape, dtype=torch.int32), torch.empty(56, 5120)
        x = torch.empty(rows, 5120, dtype=torch.bfloat16)
        ex.run(torch.empty_like(x), x, torch.empty(rows, 6, dtype=torch.long), torch.empty(rows, 6))
    assert calls == [(4096, min(live, 4096)), (2, max(0, live - 4096))]
    if descriptor:
        maximum.assert_not_called()
    else:
        maximum.assert_called_once_with(rows, op_is_max=True)
