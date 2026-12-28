# SPDX-License-Identifier: Apache-2.0
"""Portable CPU unit tests for DSV4.1 PCP8 compact sample restore and RPC packing."""
from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import logging
import pickle
import sys
import textwrap
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.dsv41 import prefill_sample_rpc


@pytest.fixture(autouse=True)
def _reset_sample_rpc_env(monkeypatch):
    monkeypatch.delenv(prefill_sample_rpc.RANK_LOCAL_PROJ_ENV, raising=False)
    monkeypatch.delenv(prefill_sample_rpc.UVA_BATCH_WRITE_ENV, raising=False)
    monkeypatch.setattr(
        prefill_sample_rpc, "_installed", dict(prefill_sample_rpc._installed)
    )
    yield


def _make_rpc_cfg(
    *,
    use_v2=True,
    async_sched=False,
    kv_xfer=None,
    ec_xfer=None,
    eager=True,
    quant="hcu_dsv41_ct_w4a8",
    spec_method="dspark",
    pcp=8,
    dp=1,
    pp=1,
    tp=1,
    dcp=1,
):
    return NS(
        use_v2_model_runner=use_v2,
        scheduler_config=NS(async_scheduling=async_sched),
        kv_transfer_config=kv_xfer,
        ec_transfer_config=ec_xfer,
        model_config=NS(enforce_eager=eager, quantization=quant),
        speculative_config=None if spec_method is None else NS(method=spec_method),
        parallel_config=NS(
            prefill_context_parallel_size=pcp,
            data_parallel_size=dp,
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
        ),
    )


def _make_req(prompt, prefill=None, *, embeds=None, is_tids=None, mm=(), pool=None):
    return NS(
        prompt_token_ids=prompt,
        prefill_token_ids=list(prompt) if prefill is None else prefill,
        prompt_embeds=embeds,
        prompt_is_token_ids=is_tids,
        mm_features=mm,
        pooling_params=pool,
    )


def test_pack_long_prompt_for_rpc_packs_and_roundtrips_distinct_lists():
    cfg = _make_rpc_cfg()
    long_ids = list(range(8192))
    req_pack = _make_req(list(long_ids))
    req_short = _make_req(list(range(8191)))
    req_shared = _make_req(long_ids, prefill=long_ids)
    req_diff = _make_req(list(long_ids), prefill=list(reversed(long_ids)))
    req_mm = _make_req(list(long_ids), mm=[object()])
    req_overflow = _make_req([1 << 40] * 8192)

    orig_reqs = [req_pack, req_short, req_shared, req_diff, req_mm, req_overflow]
    sched_out = NS(scheduled_new_reqs=orig_reqs)
    packed = prefill_sample_rpc._pack_long_prompt_for_rpc(cfg, sched_out)

    assert packed is not sched_out
    assert packed.scheduled_new_reqs is not orig_reqs
    # Caller objects remain untouched.
    assert isinstance(req_pack.prompt_token_ids, list)
    assert isinstance(req_pack.prefill_token_ids, list)

    p0 = packed.scheduled_new_reqs[0]
    assert isinstance(p0.prompt_token_ids, prefill_sample_rpc._Int32PromptList)
    assert isinstance(p0.prefill_token_ids, prefill_sample_rpc._Int32PromptList)
    assert p0.prompt_token_ids.ids is p0.prefill_token_ids.ids

    raw_bytes = pickle.dumps(req_pack, protocol=pickle.HIGHEST_PROTOCOL)
    packed_bytes = pickle.dumps(p0, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(packed_bytes) < len(raw_bytes)

    restored = pickle.loads(packed_bytes)
    assert type(restored.prompt_token_ids) is list
    assert type(restored.prefill_token_ids) is list
    assert restored.prompt_token_ids is not restored.prefill_token_ids
    assert restored.prompt_token_ids == long_ids
    assert restored.prefill_token_ids == long_ids

    assert packed.scheduled_new_reqs[1] is req_short
    assert packed.scheduled_new_reqs[2] is req_shared
    assert packed.scheduled_new_reqs[3] is req_diff
    assert packed.scheduled_new_reqs[4] is req_mm
    assert packed.scheduled_new_reqs[5] is req_overflow


def test_rpc_packing_keeps_custom_reducer_in_mixed_batch():
    class WireRequest(NS):
        def __reduce_ex__(self, protocol):
            return NS, (), {**vars(self), "restored_by_scheduler": True}

    prompt = list(range(8192))
    wire = WireRequest(**vars(_make_req(prompt)))
    plain = _make_req(prompt)
    out = NS(scheduled_new_reqs=[plain, wire])
    packed = prefill_sample_rpc._pack_long_prompt_for_rpc(_make_rpc_cfg(), out)

    assert packed.scheduled_new_reqs[0] is not plain
    assert packed.scheduled_new_reqs[1] is wire
    restored = pickle.loads(pickle.dumps(packed, protocol=pickle.HIGHEST_PROTOCOL))
    assert restored.scheduled_new_reqs[1].restored_by_scheduler
    assert restored.scheduled_new_reqs[1].prompt_token_ids == prompt


def test_rpc_packing_preserves_scheduler_shared_prefix():
    pytest.importorskip("vllm", reason="requires Core's NewRequestData")
    from hcu_vllm_das.dsv41.prefill_tokens import compact_prefill_tokens
    from vllm.v1.core.sched.output import NewRequestData

    prefix = list(range(8192))
    originals = [
        NewRequestData(str(i), prefix + [i], [], None, None, ([0],), len(prefix),
                       None, prefill_token_ids=prefix + [i])
        for i in range(2)
    ]
    scheduled = originals.copy()
    compact_prefill_tokens(scheduled)
    assert all(wire is not original for wire, original in zip(scheduled, originals))
    assert scheduled[0]._wire_prefix is scheduled[1]._wire_prefix
    assert scheduled[0]._wire_prefix is not None

    out = NS(scheduled_new_reqs=scheduled)
    packed = prefill_sample_rpc._pack_long_prompt_for_rpc(_make_rpc_cfg(), out)

    assert packed is out
    restored = pickle.loads(pickle.dumps(packed, protocol=pickle.HIGHEST_PROTOCOL))
    for actual, expected in zip(restored.scheduled_new_reqs, originals):
        assert type(actual) is NewRequestData
        assert vars(actual) == vars(expected)
        assert actual.prompt_token_ids is not actual.prefill_token_ids


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"async_sched": True},
        {"kv_xfer": object()},
        {"ec_xfer": object()},
        {"eager": False},
        {"use_v2": False},
        {"quant": "other"},
        {"spec_method": None},
        {"spec_method": "mtp"},
        {"pcp": 4},
        {"tp": 2},
    ],
)
def test_pack_long_prompt_for_rpc_bypasses_nonqualified_configs(cfg_kwargs):
    cfg = _make_rpc_cfg(**cfg_kwargs)
    req = _make_req(list(range(8192)))
    out = NS(scheduled_new_reqs=[req])
    result = prefill_sample_rpc._pack_long_prompt_for_rpc(cfg, out)
    assert result is out
    assert isinstance(result.scheduled_new_reqs[0].prompt_token_ids, list)


def test_build_compact_restore_matches_full_gather_across_8_ranks():
    torch.manual_seed(0)
    pcp_world = 8
    rows_per_rank = 6
    perm = torch.randperm(pcp_world * rows_per_rank)
    full_global = torch.randn(pcp_world * rows_per_rank, 16)
    per_rank = [torch.empty(rows_per_rank, 16) for _ in range(pcp_world)]
    for tok in range(pcp_world * rows_per_rank):
        flat = int(perm[tok])
        per_rank[flat // rows_per_rank][flat % rows_per_rank] = full_global[tok]

    logits_indices = torch.tensor([0, 7, 19, 31, 47], dtype=torch.long)
    expected = full_global[logits_indices]
    source = perm[logits_indices]

    for rank in range(pcp_world):
        def make_pcp_mod(r):
            class Group:
                def all_gather(self, local, dim=0):
                    assert dim == 0
                    locals_all = [
                        per_rank[rr].index_select(0, source % rows_per_rank)
                        for rr in range(pcp_world)
                    ]
                    assert torch.equal(local, locals_all[r])
                    return torch.cat(locals_all, dim=0)

            return NS(torch=torch, get_pcp_group=lambda: Group())

        fn = prefill_sample_rpc._build_compact_restore(make_pcp_mod(rank))
        actual = fn(NS(_hidden_restore_idx=perm), per_rank[rank], logits_indices)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "case", ["bounded", "no_pool", "no_store", "disabled", "short", "dtype", "width", "rows"]
)
def test_compact_draft_uses_only_compatible_bounded_workspace(monkeypatch, case):
    from hcu_vllm_das import dspark_graph

    # Padded local rows, non-monotonic global order and spare draft capacity.
    order = torch.tensor([6, 0, 4, 2, 3])
    local = torch.arange(8, dtype=torch.bfloat16).view(2, 4).T
    gathered = torch.cat((local, local + 20))
    expected = gathered[order]
    calls = []

    def restore(projected):
        assert projected.is_contiguous() and torch.equal(projected, local)
        calls.append("full")
        return expected

    def restore_into(projected, indices, output):
        assert indices is order and output.data_ptr() == buffer.data_ptr()
        assert projected.is_contiguous() and torch.equal(projected, local)
        calls.append("reuse")
        torch.index_select(gathered, 0, indices, out=output)

    class Speculator:
        _hcu_context_tile_rows = 0 if case == "disabled" else 2

        def load_draft_model(self, *args):
            pytest.fail("unexpected model load")

        def _store_hidden_states(self, num_tokens, last, aux, num_graph_tokens=0):
            assert aux is None and last is expected
            calls.append("native")

        def propose(self, batch, last, aux):
            self._store_hidden_states(batch.num_tokens, last, aux)

    if case != "no_store":
        dspark_graph._patch_draft_context_workspace(Speculator)
    monkeypatch.setattr(dspark_graph, "_restore_pcp_rows", restore_into)
    spec = Speculator()
    buffer = spec.hidden_states = torch.full(
        (4 if case == "short" else 6, 3 if case == "width" else 2), -1,
        dtype=torch.float32 if case == "dtype" else local.dtype,
    )
    manager = NS(_hidden_restore_idx=order, restore_hidden_states=restore,
                 restore_for_sampling=lambda *args: pytest.fail("full sampling restore"))
    runner = NS(pcp_manager=manager, speculator=spec, _draft_workspace_lane=1)
    if case != "no_pool":
        dspark_graph.project_draft_context_before_pcp_gather(runner)

    # Execute the exact draft handoff inserted into Core's sample_tokens.
    block = prefill_sample_rpc._PROJECTED_DRAFT_WORKSPACE + (
        "                input_batch, spec_hidden_states, aux_hidden_states)\n"
    )
    exec(textwrap.dedent(block), {
        "self": runner, "use_workspace_lane": nullcontext,
        "input_batch": NS(num_tokens=4 if case == "rows" else len(order)),
        "project_pcp_context": lambda aux: aux[0], "aux_hidden_states": [local],
    })
    if case == "bounded":
        assert calls == ["reuse"]
        assert torch.equal(buffer[:len(order)], expected)
        assert torch.all(buffer[len(order):] == -1)
    else:
        assert calls == ["full", "native"]
        assert torch.all(buffer == -1)


def test_audited_source_accepts_match_and_rejects_mismatches():
    def target(self, x: int) -> int:
        return x + 1

    expected_src = textwrap.dedent("".join(inspect.getsourcelines(target)[0]))
    digest = hashlib.sha256(expected_src.encode()).hexdigest()

    src, first_line = prefill_sample_rpc._audited_source(target, "(self, x)", digest)
    assert src == expected_src
    assert first_line > 0

    @functools.wraps(target)
    def wrapped(self, x: int) -> int:
        return target(self, x)

    with pytest.raises(prefill_sample_rpc._IncompatibleCore, match="native Python"):
        prefill_sample_rpc._audited_source(wrapped, "(self, x)", digest)

    with pytest.raises(prefill_sample_rpc._IncompatibleCore, match="signature changed"):
        prefill_sample_rpc._audited_source(target, "(self, y)", digest)

    with pytest.raises(prefill_sample_rpc._IncompatibleCore, match="source changed"):
        prefill_sample_rpc._audited_source(target, "(self, x)", "0" * 64)


def test_install_missing_vllm_logs_warnings_and_skips(monkeypatch):
    for mod in list(sys.modules):
        if mod == "vllm" or mod.startswith("vllm."):
            monkeypatch.setitem(sys.modules, mod, None)
    for mod in (
        "vllm",
        "vllm.v1",
        "vllm.v1.worker",
        "vllm.v1.worker.gpu",
        "vllm.v1.worker.gpu.pcp_manager",
        "vllm.v1.executor",
        "vllm.v1.executor.multiproc_executor",
    ):
        monkeypatch.setitem(sys.modules, mod, None)

    records = []

    class CaptureHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("vllm.hcu_vllm_das.dsv41.prefill_sample_rpc")
    handler = CaptureHandler()
    logger.addHandler(handler)
    try:
        prefill_sample_rpc.install()
    finally:
        logger.removeHandler(handler)

    assert len(records) == 2
    assert all("Skipping" in msg for msg in records)
    assert prefill_sample_rpc.RANK_LOCAL_PROJ_ENV in records[0]
    assert prefill_sample_rpc.UVA_BATCH_WRITE_ENV in records[1]


def test_dsv41_dspark_get_pcp_context_projector_gating(monkeypatch):
    import hcu_vllm_das

    try:
        from vllm.model_executor.layers.linear import (
            ReplicatedLinear,
            UnquantizedLinearMethod,
        )
    except Exception:
        class ReplicatedLinear:
            pass

        class UnquantizedLinearMethod:
            pass

        vllm_pkg = ModuleType("vllm")
        vllm_me = ModuleType("vllm.model_executor")
        vllm_layers = ModuleType("vllm.model_executor.layers")
        vllm_linear = ModuleType("vllm.model_executor.layers.linear")
        vllm_linear.ReplicatedLinear = ReplicatedLinear
        vllm_linear.UnquantizedLinearMethod = UnquantizedLinearMethod

        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
        monkeypatch.setitem(sys.modules, "vllm.model_executor", vllm_me)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers", vllm_layers)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", vllm_linear)

    dspark_agrs_stub = NS(_owned_quant_kind=lambda cfg: cfg._quant_kind)
    layer_split_stub = NS(layer_split_enabled=lambda cfg: cfg._layer_split)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.dspark_agrs", dspark_agrs_stub)
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.layer_split_config", layer_split_stub)
    monkeypatch.setattr(hcu_vllm_das, "dspark_agrs", dspark_agrs_stub, raising=False)
    monkeypatch.setattr(hcu_vllm_das, "layer_split_config", layer_split_stub, raising=False)

    cleanup_dspark_mod = False
    try:
        dsv41_dspark = importlib.import_module("hcu_vllm_das.models.dsv41_dspark")
    except ModuleNotFoundError:
        class DummyBaseModel:
            pass

        alias_mod = ModuleType("hcu_adapter.dsv41_draft_weight_alias")
        alias_mod.HcuDSV41DraftWeightAliasModel = DummyBaseModel
        monkeypatch.setitem(sys.modules, "hcu_adapter", ModuleType("hcu_adapter"))
        monkeypatch.setitem(sys.modules, "hcu_adapter.infra", None)
        monkeypatch.setitem(
            sys.modules, "hcu_adapter.dsv41_draft_weight_alias", alias_mod
        )
        dsv41_dspark = importlib.import_module("hcu_vllm_das.models.dsv41_dspark")
        cleanup_dspark_mod = True

    try:
        cls = dsv41_dspark.HcuDSparkDeepseekV41ForCausalLM

        class Holder(cls):
            def __init__(
                self,
                weight_dtype=torch.bfloat16,
                proj_cls=ReplicatedLinear,
                qm_cls=UnquantizedLinearMethod,
            ):
                if isinstance(self, torch.nn.Module):
                    torch.nn.Module.__init__(self)
                proj = object.__new__(proj_cls)
                if isinstance(proj, torch.nn.Module):
                    torch.nn.Module.__init__(proj)
                object.__setattr__(proj, "quant_method", object.__new__(qm_cls))
                object.__setattr__(proj, "weight", NS(dtype=weight_dtype))
                object.__setattr__(self, "model", NS(main_proj=proj))

            def combine_hidden_states(self, x):
                return x * 2

        def make_cfg(
            *,
            tp=1,
            pp=1,
            dp=1,
            dcp=1,
            pcp=8,
            ep=True,
            backend="deepep_high_throughput",
            eager=True,
            method="dspark",
            draft_eager=True,
            adaptive=False,
            layer_split=True,
            quant="ct_w4a8",
        ):
            return NS(
                _layer_split=layer_split,
                _quant_kind=quant,
                parallel_config=NS(
                    tensor_parallel_size=tp,
                    pipeline_parallel_size=pp,
                    data_parallel_size=dp,
                    decode_context_parallel_size=dcp,
                    prefill_context_parallel_size=pcp,
                    enable_expert_parallel=ep,
                    all2all_backend=backend,
                ),
                model_config=NS(enforce_eager=eager),
                speculative_config=None
                if method is None
                else NS(
                    method=method,
                    draft_model_config=NS(enforce_eager=draft_eager),
                    enable_adaptive_verification=adaptive,
                ),
            )

        holder = Holder()
        projector = holder.get_pcp_context_projector(make_cfg())
        assert callable(projector)
        assert torch.equal(
            projector([torch.ones(2, 3), torch.ones(2, 3)]), torch.full((2, 6), 2.0)
        )

        for bad_cfg in (
            make_cfg(tp=2),
            make_cfg(pcp=4),
            make_cfg(ep=False),
            make_cfg(backend="allgather_rebalance"),
            make_cfg(eager=False),
            make_cfg(method=None),
            make_cfg(method="mtp"),
            make_cfg(draft_eager=False),
            make_cfg(adaptive=True),
            make_cfg(layer_split=False),
            make_cfg(quant="w4a8"),
        ):
            assert holder.get_pcp_context_projector(bad_cfg) is None

        assert (
            Holder(weight_dtype=torch.float16).get_pcp_context_projector(make_cfg())
            is None
        )
        assert (
            Holder(proj_cls=type("OtherLinear", (), {})).get_pcp_context_projector(
                make_cfg()
            )
            is None
        )
        assert (
            Holder(qm_cls=type("OtherQM", (), {})).get_pcp_context_projector(
                make_cfg()
            )
            is None
        )
    finally:
        if cleanup_dspark_mod:
            sys.modules.pop("hcu_vllm_das.models.dsv41_dspark", None)
            models_pkg = sys.modules.get("hcu_vllm_das.models")
            if models_pkg is not None and hasattr(models_pkg, "dsv41_dspark"):
                delattr(models_pkg, "dsv41_dspark")
