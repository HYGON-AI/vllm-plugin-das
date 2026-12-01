"""Exercise PCP partitioning through the HY4 MLS metadata contract on CPU."""
from types import SimpleNamespace as NS

import pytest
import torch

from tests.runtime_patch.test_glm52_pcp_manager import (
    _InMemoryPCPGroup, _make_batch, _make_config,
)
from vllm_hcu.models.hy_v4 import hcu_sparse
from vllm_hcu.patch.worker.framework_opt.patch_pcp_model_state import (
    _PCPRequestPhaseMetadata,
)
from vllm_hcu.v1.pcp_manager import HcuPCPManager


@pytest.mark.parametrize("rank", range(16))
@pytest.mark.parametrize("length,prefix", [(6024, 78976), (6048, 78976), (65536, 0)])
def test_real_pcp_layout_reaches_builder_without_treating_padding_as_cold(
    monkeypatch, rank, length, prefix
):
    config = _make_config(16)
    config.scheduler_config.max_num_batched_tokens = 98304
    manager = HcuPCPManager(config, torch.device("cpu"), NS(), [],
                            pcp_group=_InMemoryPCPGroup(rank, 16))
    batch = _make_batch([("request", list(range(length)), prefix + length, True)])
    local = manager.partition_batch(batch)
    actual = local._vllm_hcu_pcp_actual_tokens_np
    assert actual.tolist() == [s.num_actual_tokens for s in manager._local_segments]
    if length == 6024:
        assert actual[-1] == 0
        assert local.num_scheduled_tokens[-1] == (24 if rank == 0 else 0)
    adapter = _PCPRequestPhaseMetadata(
        torch.from_numpy(local.is_prefilling_np),
        num_computed_tokens_cpu=torch.from_numpy(local.num_computed_tokens_np),
        pcp_actual_tokens_cpu=torch.from_numpy(actual),
    )
    common = NS(**adapter.get_extra_common_attn_kwargs(0, local.num_reqs))
    metadata = NS(fp8_extra_metadata=NS(num_decodes=0, num_prefills=local.num_reqs),
                  fp8_use_mixed_batch=False, topk_tokens=2048, num_reqs=local.num_reqs,
                  max_query_len=int(local.num_scheduled_tokens.max()),
                  num_actual_tokens=local.num_tokens)
    builder = object.__new__(hcu_sparse.HYV4FlashMLASparseMetadataBuilder)
    builder.vllm_config = NS(model_config=NS(enforce_eager=True),
                            parallel_config=NS(decode_context_parallel_size=1))
    monkeypatch.setenv("VLLM_HCU_HYV4_D576_MLS", "1")
    monkeypatch.setattr(hcu_sparse.HcuFlashMLASparseMetadataBuilder, "build",
                        lambda *args, **kwargs: metadata)
    built = builder.build(0, common, **adapter.get_extra_attn_kwargs(builder, local.num_reqs))
    assert built.hyv4_long_d576_prefill == (prefix > 0 or rank > 0)
    if length == 6024:
        assert not hcu_sparse._long_context_prefill(metadata, common)
    # Draft prefill reuses this layout and must retain the occupancy marker.
    manager.prepare_draft_prefill(batch, batch.input_ids)
    assert manager.draft_prefill_batch._vllm_hcu_pcp_actual_tokens_np is actual


@pytest.mark.parametrize("actual,expected", [
    (torch.tensor([189, 165, 0]), True),
    (None, False),
    (torch.tensor([189, 165, 1]), False),  # A real cold row must not be ignored.
    (torch.tensor([0, 0, 0]), False),
    (torch.tensor([189, 165, -1]), False),
    (torch.tensor([189, 165]), False),
    (torch.tensor([[189, 165, 0]]), False),
    (torch.tensor([189., 165., 0.]), False),
    (torch.tensor([True, True, False]), False),
    (torch.empty(3, dtype=torch.int32, device="meta"), False),
])
def test_gate_fails_closed_without_authoritative_real_rows(actual, expected):
    metadata = NS(fp8_extra_metadata=NS(num_decodes=0, num_prefills=3),
                  fp8_use_mixed_batch=False, topk_tokens=2048, num_reqs=3)
    common = NS(_num_computed_tokens_cpu=torch.tensor([78976, 84835, 0]))
    assert hcu_sparse._long_context_prefill(metadata, common, actual) == expected
    metadata.fp8_extra_metadata.num_decodes = 1
    assert not hcu_sparse._long_context_prefill(metadata, common, actual)
    metadata.fp8_extra_metadata.num_decodes = 0
    metadata.fp8_use_mixed_batch = True
    assert not hcu_sparse._long_context_prefill(metadata, common, actual)


def test_occupancy_hook_requires_explicit_builder_capability():
    actual = torch.tensor([189, 165, 0, 999], dtype=torch.int32)
    adapter = _PCPRequestPhaseMetadata(torch.ones(4, dtype=torch.bool),
                                      pcp_plan="plan", pcp_actual_tokens_cpu=actual)
    assert adapter.get_extra_attn_kwargs(NS(), 3) == {}
    assert adapter.get_extra_attn_kwargs(NS(supports_pcp_plan=True), 3) == {"pcp_plan": "plan"}
    kwargs = adapter.get_extra_attn_kwargs(
        NS(supports_pcp_plan=True, supports_pcp_actual_tokens=True), 3)
    assert kwargs["pcp_plan"] == "plan"
    assert kwargs["pcp_actual_tokens_cpu"].tolist() == [189, 165, 0]
