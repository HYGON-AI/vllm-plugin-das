# SPDX-License-Identifier: Apache-2.0
"""Preserve causal GLM recurrent state and sparse top-k rows under PCP."""

from types import SimpleNamespace

import torch

from hcu_vllm_das.glm53_pcp import (
    MambaHybridModelState,
    _active_batch,
    _gather_indexer,
    _gather_kda,
    _install_state,
)


def _group(name):
    return SimpleNamespace(
        backend=SimpleNamespace(get_name=lambda: name),
        kv_cache_spec=None,
    )


def test_state_receives_global_kpool_rows_and_local_mla_rows():
    state = object.__new__(MambaHybridModelState)
    calls = []
    state.prepare_attn = lambda batch, mode, tables, slots, groups, cfg: {
        group.backend.get_name(): (batch, tables, slots)
        for row in groups for group in row
    }
    state.preprocess_state = lambda *args: calls.append(args)
    local = object()
    full = SimpleNamespace(idx_mapping=object(), num_reqs_after_padding=1, num_tokens=4)
    slots = torch.arange(8).view(1, 8)
    manager = SimpleNamespace(
        global_batch=full, _local_batch=local, _global_batch_slot_mappings=slots,
        _block_tables=SimpleNamespace(gather_block_tables=lambda *_: "full"),
    )
    _install_state(state, manager)
    token = _active_batch.set(manager)
    try:
        state.preprocess_state(local, "local", None, None)
        result = state.prepare_attn(
            local, None, "local", "local", [[_group("MLA"), _group("KPOOL_TAIL")]], None,
        )
    finally:
        _active_batch.reset(token)
    assert calls == [(full, "full", None, None)]
    assert result["MLA"] == (local, "local", "local")
    assert result["KPOOL_TAIL"][:2] == (full, "full")
    assert torch.equal(result["KPOOL_TAIL"][2], slots[:, :4])


def test_kda_and_indexer_restore_order_before_returning_local_rows():
    full = torch.tensor([[1], [2], [3], [4]])
    positions = torch.arange(4)
    owned = torch.tensor([0, 3])
    local = full[owned]
    calls = []

    def indexer(hidden, query, pos, rotary):
        calls.append((hidden, query, pos, rotary))
        return hidden.cumsum(0)

    kda = SimpleNamespace(_glm53_pcp_local_projection=False,
                          _glm53_pcp_forward=lambda hidden, pos: hidden.cumsum(0))
    index = SimpleNamespace(_glm53_pcp_local_queries=False, _glm53_pcp_forward=indexer, topk_indices_buffer=torch.zeros_like(full))
    manager = SimpleNamespace(
        global_batch=SimpleNamespace(positions=positions),
        restore_hidden_states=lambda value: full if value is local else full + 10,
        _local_gather_idx=owned,
    )
    token = _active_batch.set(manager)
    try:
        assert torch.equal(_gather_kda(kda, hidden_states=local, positions=positions[owned]), torch.tensor([[1], [10]]))
        result = _gather_indexer(index, hidden_states=local, qr=local + 10,
                                 positions=positions[owned], rotary_emb=None)
    finally:
        _active_batch.reset(token)
    assert torch.equal(result[:2], torch.tensor([[1], [10]]))
    assert torch.equal(calls[0][0], full)
    assert torch.equal(calls[0][1], full + 10)
    assert torch.equal(calls[0][2], positions)


def test_rope_free_cache_gather_never_sends_an_empty_tensor(monkeypatch):
    from hcu_vllm_das import glm53_pcp

    def gather(kv, slots, num_decode_tokens, enabled, shard_decode):
        assert (num_decode_tokens, enabled, shard_decode) == (0, True, True)
        return kv.repeat(8, 1), slots

    monkeypatch.setattr(glm53_pcp, "maybe_gather_indexer_k", gather)
    latent = torch.empty(2, 512)
    rope = torch.empty(2, 1, 0)
    slots = torch.arange(16)
    keys, positions, selected_slots = glm53_pcp._gather_rope_free(
        latent, rope, slots, 0, True, pcp_shard_decode_requests=True,
    )
    assert keys.shape == (16, 512)
    assert positions.shape == (16, 1, 0)
    assert selected_slots is slots


def test_local_kda_projections_match_global_reference_rows():
    from hcu_vllm_das.glm53_pcp import _project_local_kda

    full = torch.arange(1.0, 5.0).view(-1, 1)
    indices = torch.tensor([1, 3])
    projected = torch.cat([full * factor for factor in range(1, 7)], dim=1)
    local = full[indices]

    def project(x):
        assert torch.equal(x, local)
        return projected[indices], None

    def gather(x):
        assert torch.equal(x, projected[indices, :-1])
        return projected[:, :-1]

    def recurrent(qkv_proj_states, g1, beta, core_attn_out):
        outputs = qkv_proj_states[:, 0].cumsum(0) + g1.reshape(-1) + beta.reshape(-1)
        core_attn_out.copy_(outputs.view(1, -1, 1, 1))

    layer = SimpleNamespace(
        head_dim=1, local_num_heads=1, local_projection_size=1,
        in_proj_qkvbfg_a=project, f_b_proj=lambda x: (x, None),
        g_b_proj=lambda x: (x, None), _forward=recurrent,
        o_norm=lambda core, gate: core + gate,
        o_proj=lambda x: (x * 2, None),
    )
    manager = SimpleNamespace(restore_hidden_states=gather, _local_gather_idx=indices)
    expected = (full.cumsum(0) + full * (5 + 4 + 6))[indices] * 2
    torch.testing.assert_close(_project_local_kda(layer, local, manager), expected)


def test_kda_head_sharding_restores_tokens_and_concatenates_head_rows(monkeypatch):
    from hcu_vllm_das import glm53_pcp_kda_heads as heads

    def project(x):
        return torch.cat((x, x * 10, x * 2, x * 20, x * 3, x * 30,
                          x * 4, x * 40, x * 0, x * 0), dim=-1), None

    def recurrent(_, qkv_proj_states, g1, beta, core_attn_out):
        torch.testing.assert_close(qkv_proj_states[:, 0], torch.tensor([1.0, 2.0]))
        core_attn_out.copy_(qkv_proj_states[:, 0].cumsum(0).view(1, 2, 1, 1))

    monkeypatch.setattr(heads.Glm5NextLinearAttention, "_forward", recurrent)
    kda = heads.KdaHeadState.__new__(heads.KdaHeadState)
    kda.layer = SimpleNamespace(
        num_heads=2, in_proj_qkvbfg_a=project, prefix="unit",
        f_b_proj=SimpleNamespace(weight=torch.zeros(2, 1)),
        g_b_proj=lambda gate: (torch.zeros(1, 2), None),
        o_norm=lambda core, _gate: core, o_proj=lambda output: (output, None),
    )
    kda.tp_size = 2
    kda.head_dim = 1
    kda.local_num_heads = 1
    kda.local_projection_size = 1
    kda.channels = slice(0, 1)
    manager = SimpleNamespace(
        _hidden_restore_idx=torch.tensor([1, 0]),
        _padded_gather_idx=torch.tensor([1, 0]),
    )
    exchanges = []

    def exchange(send):
        exchanges.append(send.detach().clone())
        if len(exchanges) == 1:
            torch.testing.assert_close(send[0, 0], torch.tensor([2., 4., 6., 8., 0.]))
            torch.testing.assert_close(send[1, 0], torch.tensor([20., 40., 60., 80., 0.]))
            return torch.stack((send[0], torch.tensor([[1., 2., 3., 4., 0.]])))
        torch.testing.assert_close(send.flatten(), torch.tensor([3.0, 1.0]))
        return torch.tensor([[[3.]], [[30.]]])

    monkeypatch.setattr(kda, "_exchange", exchange)
    torch.testing.assert_close(kda.forward(torch.tensor([[2.0]]), manager), torch.tensor([[3., 30.]]))


def test_kpool_owned_chunks_preserve_the_first_gather_and_global_bounds():
    from dataclasses import dataclass

    from hcu_vllm_das.glm53_pcp import _owned_query_runs, _slice_kpool_prefill

    @dataclass
    class Chunk:
        token_start: int
        token_end: int
        cu_seqlen_ks: torch.Tensor
        cu_seqlen_ke: torch.Tensor
        skip_kv_gather: bool

    @dataclass
    class Prefill:
        chunks: list

    def chunk(start, end, reuse):
        bounds = torch.arange(start, end)
        return Chunk(start, end, bounds, bounds + 10, reuse)

    manager = SimpleNamespace(
        _local_batch=SimpleNamespace(is_padding=torch.tensor([False, True, False, False, False])),
        _local_gather_idx=torch.tensor([8, 0, 5, 6, 11]), _glm53_kpool_query_runs=None,
    )
    runs = _owned_query_runs(manager)
    assert runs == [(5, 7), (8, 9), (11, 12)]
    original = Prefill([chunk(0, 4, False), chunk(4, 8, True), chunk(8, 10, True),
                        chunk(10, 13, False)])
    chosen = _slice_kpool_prefill(original, runs).chunks
    assert [(c.token_start, c.token_end, c.skip_kv_gather) for c in chosen] == [
        (5, 7, False), (8, 9, True), (11, 12, False),
    ]
    assert [c.cu_seqlen_ks.tolist() for c in chosen] == [[5, 6], [8], [11]]
    assert [c.cu_seqlen_ke.tolist() for c in chosen] == [[15, 16], [18], [21]]
    assert len(original.chunks) == 4
    assert not _slice_kpool_prefill(original, []).chunks


def test_idle_prefill_burst_has_a_deadline_and_resets(monkeypatch):
    from types import SimpleNamespace

    from hcu_vllm_das import glm53_prefill_burst as burst

    class Queue(list):
        def peek_request(self):
            return self[0]

    scheduler = object.__new__(burst.Glm53PrefillBurstScheduler)
    scheduler.running = []
    scheduler.kv_holding_waiting = []
    scheduler.finished_req_ids = set()
    scheduler.connector = None
    scheduler.max_num_running_reqs = 6
    scheduler.max_num_scheduled_tokens = 16384
    scheduler.waiting = Queue([SimpleNamespace(
        status=burst.RequestStatus.WAITING, num_prompt_tokens=65536,
    )])
    scheduler._prefill_burst_deadline = None
    clocks = iter((0.0, 0.01, 0.026, 0.1))
    monkeypatch.setattr(burst, "monotonic", lambda: next(clocks))
    monkeypatch.setattr(burst.AsyncScheduler, "schedule", lambda _, throttle: throttle)

    assert scheduler.schedule().total_num_scheduled_tokens == 0
    assert scheduler.schedule().total_num_scheduled_tokens == 0
    assert scheduler.schedule(throttle_prefills=True) is True
    assert scheduler._prefill_burst_deadline is None

    assert scheduler.schedule().total_num_scheduled_tokens == 0
    scheduler.running.append(object())
    assert scheduler.schedule() is False
    assert scheduler._prefill_burst_deadline is None
