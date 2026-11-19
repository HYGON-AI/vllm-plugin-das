# SPDX-License-Identifier: Apache-2.0
"""CPU regressions: 0.28.1 KDA sibling-metadata sharing (btr28).

The patch must actually SKIP the stock builds it claims to replace. These
tests count real ``build`` invocations and pin the exactness conditions:
sharing happens only for sibling builders of one kv-cache group (same
``CommonAttentionMetadata`` object) with matching builder config; every
other state (kill switch / non-decode / capture / single group / config
mismatch / no common metadata) runs the stock builds untouched. The patch
is DEFAULT-ON (team ruling); ``VLLM_HCU_K3_KDA_BLOCK_TABLE_REUSE=0`` is the
kill switch.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_kda_btr as btr


@dataclass
class _FakeMeta:
    """Stand-in for GDNAttentionMetadata (identity is what matters)."""

    num_prefills: int
    num_decodes: int
    num_spec_decodes: int
    block_table_tensor: object
    spec_state_indices_tensor: object = None
    non_spec_state_indices_tensor: object = None
    prefill_state_indices: object = None
    batch_field: str = "shared"


class _FakeBuilder:
    """KDA-class builder; ``build`` records each real invocation."""

    def __init__(
        self,
        calls: list,
        *,
        num_spec: int = 3,
        mode: str = "plain",
        mamba_mode: str = "align",
    ):
        self.calls = calls
        self.num_spec = num_spec
        self.mode = mode
        self.use_spec_decode = True
        self.use_full_cuda_graph = True
        self.decode_cudagraph_max_bs = 64
        self.kv_cache_spec = SimpleNamespace(kind="kda")
        ns = self.num_spec + 1
        mb = self.decode_cudagraph_max_bs
        self.spec_state_indices_tensor = torch.zeros((mb, ns), dtype=torch.int32)
        self.non_spec_state_indices_tensor = torch.zeros((mb,), dtype=torch.int32)
        self.spec_sequence_masks = torch.zeros((mb,), dtype=torch.bool)
        self.spec_token_indx = torch.zeros((mb * ns,), dtype=torch.int32)
        self.non_spec_token_indx = torch.zeros((mb * ns,), dtype=torch.int32)
        self.spec_query_start_loc = torch.zeros((mb + 1,), dtype=torch.int32)
        self.non_spec_query_start_loc = torch.zeros((mb + 1,), dtype=torch.int32)
        self.num_accepted_tokens = torch.zeros((mb,), dtype=torch.int32)
        self.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode=mamba_mode)
        )

    def build(self, common_prefix_len=0, common_attn_metadata=None):
        self.calls.append(common_attn_metadata)
        blocks = getattr(common_attn_metadata, "block_table_tensor", None)
        if self.mode == "narrow" or blocks is None:
            return SimpleNamespace(block_table_tensor=blocks)
        return _FakeMeta(
            num_prefills=0,
            num_decodes=2,
            num_spec_decodes=0,
            block_table_tensor=blocks,
        )


# The wrapper recognizes KDA builders by exact class __name__.
_KDA_BUILDER = type(btr.BUILDER_NAME, (_FakeBuilder,), {})


class _FakeGroup:
    def __init__(self, builder):
        self._builder = builder

    def get_metadata_builder(self, ubatch_idx):
        return self._builder


def _make_utils_module(*, with_common=True, star=False):
    """Fake 0.28.1 loop: one CommonAttentionMetadata per kv-cache group.

    ``block_tables`` (the 9th positional arg) carries one common-metadata
    object per kv group; every sibling attn group in that kv group
    receives the SAME object, exactly like the deployed loop. ``star=False``
    reproduces the deployed base (all 21 parameters POSITIONAL_OR_KEYWORD,
    no ``*`` marker); ``star=True`` reproduces the fork declaration.
    """

    utils = ModuleType(btr.UTILS_MODULE)

    def _loop(attn_groups, block_tables, ubatch_idx):
        result = {}
        for group_idx, group_list in enumerate(attn_groups):
            common = block_tables[group_idx] if with_common else None
            for sibling_idx, attn_group in enumerate(group_list):
                builder = attn_group.get_metadata_builder(ubatch_idx)
                key = f"g{group_idx}.{sibling_idx}"
                if common is None:
                    result[key] = builder.build(common_prefix_len=0)
                else:
                    result[key] = builder.build(
                        common_prefix_len=0, common_attn_metadata=common
                    )
        return result

    if star:

        def build_attn_metadata(
            attn_groups,
            num_reqs,
            num_tokens,
            query_start_loc_gpu,
            query_start_loc_cpu,
            max_query_len,
            seq_lens,
            max_seq_len,
            block_tables,
            slot_mappings,
            kv_cache_config,
            *,
            seq_lens_cpu_upper_bound=None,
            dcp_local_seq_lens=None,
            positions=None,
            is_prefilling=None,
            mm_req_doc_ranges=None,
            model_specific_attn_metadata=None,
            for_cudagraph_capture=False,
            causal=True,
            rswa_prefix_lens=None,
            ubatch_idx=0,
        ):
            return _loop(attn_groups, block_tables, ubatch_idx)

    else:

        def build_attn_metadata(
            attn_groups,
            num_reqs,
            num_tokens,
            query_start_loc_gpu,
            query_start_loc_cpu,
            max_query_len,
            seq_lens,
            max_seq_len,
            block_tables,
            slot_mappings,
            kv_cache_config,
            seq_lens_cpu_upper_bound=None,
            dcp_local_seq_lens=None,
            positions=None,
            is_prefilling=None,
            mm_req_doc_ranges=None,
            model_specific_attn_metadata=None,
            for_cudagraph_capture=False,
            causal=True,
            rswa_prefix_lens=None,
            ubatch_idx=0,
        ):
            return _loop(attn_groups, block_tables, ubatch_idx)

    utils.build_attn_metadata = build_attn_metadata
    return utils


def _commons(*, n=1, rows=8):
    return [
        SimpleNamespace(
            block_table_tensor=torch.arange(rows * 2, dtype=torch.int64)
            .reshape(rows, 2)
            + group * 100,
            query_start_loc=torch.arange(rows + 1, dtype=torch.int32),
        )
        for group in range(n)
    ]


def _kwargs(**extra):
    base = dict(
        is_prefilling=torch.zeros(4, dtype=torch.bool),
        for_cudagraph_capture=False,
        ubatch_idx=0,
    )
    base.update(extra)
    return base


def _run(utils, attn_groups, commons, kwargs):
    btr.apply_to_module(utils)
    return utils.build_attn_metadata(
        attn_groups,
        2,
        2,
        torch.empty(0),
        torch.empty(0),
        1,
        torch.empty(0),
        1,
        commons,
        torch.empty(0),
        object(),
        **kwargs,
    )


def _kv_groups(builders_per_group):
    # Mirror the production capture-time alias pass: with fix1, FULL-graph
    # reuse requires shared scratch storage, so the shim must encounter the
    # builders in the same post-alias state real builders have by decode.
    # Production AttentionGroups hand ONE kv_cache_spec object to all their
    # builders, so share it within each group here too.
    for builders in builders_per_group:
        shared_spec = builders[0].kv_cache_spec
        for builder in builders[1:]:
            # Unify only builders still carrying the group's default spec
            # kind; a deliberately planted deviation (kind changed by the
            # test) must survive, since the production fingerprint relies
            # on distinct spec objects staying distinct.
            if (
                isinstance(builder.kv_cache_spec, SimpleNamespace)
                and isinstance(shared_spec, SimpleNamespace)
                and builder.kv_cache_spec is not shared_spec
                and builder.kv_cache_spec.kind == shared_spec.kind
            ):
                builder.kv_cache_spec = shared_spec
    btr._alias_groups_once([
        (kv_idx, builder)
        for kv_idx, builders in enumerate(builders_per_group)
        for builder in builders
    ])
    return [[_FakeGroup(builder) for builder in builders]
            for builders in builders_per_group]


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setenv(btr._ENV, "1")
    btr.reset_probe_state()
    yield
    btr.reset_probe_state()


def test_kill_switch_runs_every_build(monkeypatch):
    monkeypatch.setenv(btr._ENV, "0")
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    result = _run(_make_utils_module(), _kv_groups([builders]),
                  _commons(), _kwargs())
    assert len(calls) == 2
    assert result["g0.0"] is not result["g0.1"]
    assert btr.btr28_stats() == {}


def test_default_on_shares_siblings(monkeypatch):
    """No env var at all: the team default is armed."""
    monkeypatch.delenv(btr._ENV, raising=False)
    btr.reset_probe_state()
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    result = _run(_make_utils_module(), _kv_groups([builders]),
                  _commons(), _kwargs())
    assert len(calls) == 1
    assert result["g0.0"] is result["g0.1"]
    assert btr.btr28_stats()["reused"] == 1
    btr.reset_probe_state()


def test_armed_siblings_share_one_build(monkeypatch, armed):
    """THE core contract: the sibling build never ran, object is shared."""
    calls: list = []
    first, second = _KDA_BUILDER(calls), _KDA_BUILDER(calls)
    result = _run(_make_utils_module(), _kv_groups([[first, second]]),
                  _commons(), _kwargs())
    assert len(calls) == 1
    assert result["g0.0"] is result["g0.1"]  # bit-exact object reuse
    stats = btr.btr28_stats()
    assert stats["built"] == 1 and stats["reused"] == 1
    assert stats["distinct"] == 0
    assert btr.last_probe() is result["g0.0"]


def test_distinct_kv_groups_keep_their_own_builds(monkeypatch, armed):
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    result = _run(_make_utils_module(), _kv_groups([[builders[0]],
                                                    [builders[1]]]),
                  _commons(n=2), _kwargs())
    assert len(calls) == 2
    assert result["g0.0"] is not result["g1.0"]
    assert set(result) == {"g0.0", "g1.0"}
    assert btr.btr28_stats()["reused"] == 0


def test_sibling_config_mismatch_keeps_stock_build(monkeypatch, armed):
    calls: list = []
    first = _KDA_BUILDER(calls, num_spec=3)
    second = _KDA_BUILDER(calls, num_spec=5)
    result = _run(_make_utils_module(), _kv_groups([[first, second]]),
                  _commons(), _kwargs())
    assert len(calls) == 2
    assert result["g0.0"] is not result["g0.1"]
    assert btr.btr28_stats()["reused"] == 0


def test_sibling_kv_cache_spec_mismatch_keeps_stock_build(monkeypatch, armed):
    calls: list = []
    first = _KDA_BUILDER(calls)
    second = _KDA_BUILDER(calls)
    second.kv_cache_spec = SimpleNamespace(kind="kda-v2")
    _run(_make_utils_module(), _kv_groups([[first, second]]),
         _commons(), _kwargs())
    assert len(calls) == 2


def test_sibling_cudagraph_config_mismatch_keeps_stock_build(
    monkeypatch, armed
):
    """The fingerprint covers every self.* the 0.28.1 build reads."""
    calls: list = []
    first = _KDA_BUILDER(calls)
    second = _KDA_BUILDER(calls)
    second.use_full_cuda_graph = False
    _run(_make_utils_module(), _kv_groups([[first, second]]),
         _commons(), _kwargs())
    assert len(calls) == 2
    calls2: list = []
    third = _KDA_BUILDER(calls2)
    fourth = _KDA_BUILDER(calls2)
    fourth.decode_cudagraph_max_bs = 32
    _run(_make_utils_module(), _kv_groups([[third, fourth]]),
         _commons(), _kwargs())
    assert len(calls2) == 2


def test_capture_call_never_installs_the_shim(monkeypatch, armed):
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    _run(_make_utils_module(), _kv_groups([builders]),
         _commons(), _kwargs(for_cudagraph_capture=True))
    assert len(calls) == 2
    assert btr.btr28_stats() == {}


def test_prefill_step_never_installs_the_shim(monkeypatch, armed):
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    _run(_make_utils_module(), _kv_groups([builders]), _commons(),
         _kwargs(is_prefilling=torch.ones(4, dtype=torch.bool)))
    assert len(calls) == 2
    assert btr.btr28_stats() == {}


def test_single_kda_builder_keeps_stock(monkeypatch, armed):
    calls: list = []
    _run(_make_utils_module(), _kv_groups([[_KDA_BUILDER(calls)]]),
         _commons(), _kwargs())
    assert len(calls) == 1
    assert btr.btr28_stats() == {}


def test_missing_common_metadata_runs_every_build(monkeypatch, armed):
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    _run(_make_utils_module(with_common=False), _kv_groups([builders]),
         _commons(), _kwargs())
    # the shim cannot prove sibling equivalence -> both build honestly
    assert len(calls) == 2
    assert btr.btr28_stats()["unproven"] == 2


def test_signature_drift_refuses_patch():
    """An unsupported declaration must be refused, never patched blind."""

    utils = ModuleType(btr.UTILS_MODULE)

    def build_attn_metadata(attn_groups, *, fast_prefill=None, req_idx=None):
        return {}

    utils.build_attn_metadata = build_attn_metadata
    from vllm_hcu.patch.worker.op_opt._common import PatchCompatibilityError

    with pytest.raises(PatchCompatibilityError):
        btr.apply_to_module(utils)


def test_deployed_flat_signature_is_accepted(monkeypatch, armed):
    """Deployed 0.28.1+das.77acaf6: 21 positional-or-keyword params, no '*'."""

    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    result = _run(_make_utils_module(star=False), _kv_groups([builders]),
                  _commons(), _kwargs())
    assert len(calls) == 1
    assert result["g0.0"] is result["g0.1"]


def test_fork_star_signature_is_accepted(monkeypatch, armed):
    """The fork declaration (star-separated tail) stays installable too."""

    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    result = _run(_make_utils_module(star=True), _kv_groups([builders]),
                  _commons(), _kwargs())
    assert len(calls) == 1
    assert result["g0.0"] is result["g0.1"]


def test_flat_contract_positional_tail_args_still_arm(monkeypatch, armed):
    """Positionally passed tail args must gate exactly like keyword ones."""

    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    utils = _make_utils_module(star=False)
    btr.apply_to_module(utils)
    result = utils.build_attn_metadata(
        _kv_groups([builders]),
        2,
        2,
        torch.empty(0),
        torch.empty(0),
        1,
        torch.empty(0),
        1,
        _commons(),
        torch.empty(0),
        object(),
        None,
        None,
        None,
        torch.zeros(4, dtype=torch.bool),  # is_prefilling, positional
        None,
        None,
        False,
        True,
        None,
        0,  # ubatch_idx, positional
    )
    assert len(calls) == 1
    assert result["g0.0"] is result["g0.1"]


def test_probe_structure_dump(monkeypatch, armed):
    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    _run(_make_utils_module(), _kv_groups([builders]), _commons(), _kwargs())
    info = btr.probe_structure(btr.last_probe())
    assert info["present"] and info["dataclass"] is True
    assert "block_table_tensor" in info["fields"]
    assert info["last_state"]["reused"] == 1
    assert btr.probe_structure(None) == {"present": False}


def test_probe_logs_armed_line(monkeypatch, armed, caplog):
    """Registration must be visible even when no decode call ever engages."""

    import logging

    with caplog.at_level(logging.INFO, logger=btr._logger.name):
        btr.apply_to_module(_make_utils_module())
    assert "HCU KDA btr28 probe: armed on" in caplog.text


def test_probe_reports_few_builders(monkeypatch, armed, caplog):
    """A decode call with no sibling build must say so, not stay silent."""

    import logging

    calls: list = []
    builder = _KDA_BUILDER(calls)
    with caplog.at_level(logging.INFO, logger=btr._logger.name):
        _run(_make_utils_module(), _kv_groups([[builder]]), _commons(),
             _kwargs())
    assert "first decode call saw 1 KDA builder(s)" in caplog.text
    assert btr.btr28_stats() == {}
    assert len(calls) == 1


def test_probe_reports_gated_call(monkeypatch, armed, caplog):
    """The first gated-out call names why it was refused (probe diagnostic)."""

    import logging

    calls: list = []
    builders = [_KDA_BUILDER(calls), _KDA_BUILDER(calls)]
    with caplog.at_level(logging.INFO, logger=btr._logger.name):
        _run(_make_utils_module(), _kv_groups([builders]), _commons(),
             _kwargs(for_cudagraph_capture=True))
    assert "first call gated out (capture=True" in caplog.text
    assert len(calls) == 2


def test_probe_logs_engaged_call_even_without_reuse(monkeypatch, armed,
                                                    caplog):
    """Engaged-with-reused==0 is a no-op result, not silence."""

    import logging

    calls: list = []
    first, second = _KDA_BUILDER(calls), _KDA_BUILDER(calls)
    # Same kv group but different kv_cache_spec -> builds both, reuses none.
    second.kv_cache_spec = object()
    with caplog.at_level(logging.INFO, logger=btr._logger.name):
        _run(_make_utils_module(), _kv_groups([[first, second]]), _commons(),
             _kwargs())
    assert "HCU KDA btr28: builders=2 built=1 reused=0 distinct=1" in caplog.text
    assert btr.btr28_stats()["reused"] == 0
