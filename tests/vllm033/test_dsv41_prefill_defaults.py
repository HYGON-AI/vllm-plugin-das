# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the PCP8 producer's memory budgets."""
from copy import copy
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from hcu_vllm_das import deepep_ht_sm as ht
from hcu_vllm_das.dsv41.prefill_defaults import (
    indexer_logits_default, prefill_ht_model, use_prefill_kernels,
)


@pytest.fixture
def producer(monkeypatch):
    for name in ("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "VLLM_DEEPEP_BUFFER_SIZE_MB",
                 "VLLM_HCU_DEEPEP_NUM_SMS"):
        monkeypatch.delenv(name, raising=False)
    return NS(
        model_config=NS(quantization="hcu_dsv41_ct_w4a8", hf_config=NS(model_type="deepseek_v41")),
        parallel_config=NS(prefill_context_parallel_size=8, data_parallel_size=1,
                           tensor_parallel_size=1, pipeline_parallel_size=1,
                           decode_context_parallel_size=1, enable_expert_parallel=True,
                           all2all_backend="deepep_high_throughput"),
        kv_transfer_config=NS(kv_role="kv_producer"),
    )


def test_explicit_settings_are_independent(producer, monkeypatch):
    assert indexer_logits_default(producer) == 128 << 20
    assert prefill_ht_model(producer) is producer.model_config
    assert use_prefill_kernels(producer)
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "64")
    assert indexer_logits_default(producer) is None
    assert prefill_ht_model(producer) is producer.model_config
    monkeypatch.setenv("VLLM_DEEPEP_BUFFER_SIZE_MB", "768")
    assert prefill_ht_model(producer) is None
    assert use_prefill_kernels(producer)


@pytest.mark.parametrize("field,value", [
    ("kv_transfer_config", None),
    ("kv_transfer_config.kv_role", "kv_consumer"),
    ("model_config.quantization", "hcu_dsv41_channel_fp8"),
    ("model_config.hf_config", NS(model_type="deepseek_v4")),
    ("parallel_config.prefill_context_parallel_size", 4),
    ("parallel_config.data_parallel_size", 2),
    ("parallel_config.tensor_parallel_size", 2),
    ("parallel_config.pipeline_parallel_size", 2),
    ("parallel_config.decode_context_parallel_size", 2),
])
def test_non_target_keeps_core_budgets(producer, field, value):
    parent, _, name = field.rpartition(".")
    setattr(getattr(producer, parent) if parent else producer, name, value)
    assert indexer_logits_default(producer) is None
    assert prefill_ht_model(producer) is None
    assert not use_prefill_kernels(producer)


@pytest.mark.parametrize("override_mib,rows", [
    (None, 2048), (32, 512), (64, 1024), (128, 2048), (256, 4096),
])
def test_metadata_chunks_use_reader_budget(producer, monkeypatch, override_mib, rows):
    import torch
    from hcu_vllm_das import fp4_indexer

    def initialize(builder, *, block_table_width):
        builder.vllm_config = producer
        builder.device = torch.device("cpu")

    monkeypatch.setattr(fp4_indexer, "_METADATA_INIT", initialize)
    monkeypatch.setattr(fp4_indexer, "uses_bounded_workspace", lambda device: False)
    if override_mib is not None:
        monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", str(override_mib))
        assert indexer_logits_default(producer) is None
    builder = fp4_indexer.Fp4MetadataBuilder(block_table_width=128)
    # Each FP32 row occupies 64 KiB. Core's default 512 MiB would fit all
    # 4096 rows, while the producer default must split them into two chunks.
    chunks = builder._split_indexer_prefill_chunks(
        torch.tensor([16384]), torch.tensor([4096]), 16384,
        (override_mib if override_mib is not None else 512) << 20, request_offset=3)
    assert chunks == [(slice(3, 4), slice(i, i + rows)) for i in range(0, 4096, rows)]


def test_draft_uses_target_ep_only(producer):
    from hcu_vllm_das.pcp_dspark_draft import _KEY

    draft = copy(producer)
    draft.model_config = NS()
    draft.parallel_config = copy(producer.parallel_config)
    draft.parallel_config.prefill_context_parallel_size = 1
    draft.speculative_config = NS(target_model_config=producer.model_config,
                                  target_parallel_config=producer.parallel_config)
    assert prefill_ht_model(draft) is None
    draft.additional_config = {_KEY: {"pcp_size": 8, "target_fixed_ht": True}}
    assert prefill_ht_model(draft) is producer.model_config
    assert not use_prefill_kernels(draft)
    assert indexer_logits_default(draft) is None
    producer.parallel_config.all2all_backend = "deepep_low_latency"
    assert prefill_ht_model(draft) is None
    assert prefill_ht_model(producer) is None


def test_ht_buffer_scope_and_rollback(producer, monkeypatch):
    from vllm.distributed.device_communicators import all2all

    class Manager:
        world_size = 8
        internode = False
        cpu_group = object()
        num_sms = 24
        _make_all2all_kwargs = all2all.DeepEPHTAll2AllManager._make_all2all_kwargs
        set_num_sms = all2all.DeepEPHTAll2AllManager.set_num_sms

    module = ModuleType(ht.TARGET_MODULE)
    producer.model_config.get_hidden_size = lambda: 5120
    hint = NS(get_nvl_buffer_size_hint=lambda hidden, ranks: 384 << 20)
    buffer = NS(num_sms=24, get_dispatch_config=lambda ranks: hint, get_combine_config=lambda ranks: hint)
    monkeypatch.setitem(sys.modules, "deep_ep", NS(Buffer=buffer))
    module.DeepEPHTAll2AllManager = Manager
    monkeypatch.setattr(ht, "import_module", lambda name: module)
    monkeypatch.setattr(all2all.envs, "VLLM_DEEPEP_BUFFER_SIZE_MB", 1024)
    monkeypatch.setattr(all2all.envs, "VLLM_DEEPEP_HIGH_THROUGHPUT_FORCE_INTRA_NODE", False)
    manager = Manager()
    baseline = manager._make_all2all_kwargs()
    with pytest.raises(RuntimeError, match="interrupted"):
        with ht.prefill_ht_buffer(producer):
            assert manager._make_all2all_kwargs() == dict(baseline, num_nvl_bytes=512 << 20)
            with ht.prefill_ht_buffer(None):
                assert manager._make_all2all_kwargs() == baseline
            manager.internode = True
            assert manager._make_all2all_kwargs()["num_rdma_bytes"] == 1024 << 20
            assert manager._make_all2all_kwargs()["num_nvl_bytes"] == 1024 << 20
            manager.internode = False
            raise RuntimeError("interrupted")
    assert manager._make_all2all_kwargs() == baseline
    monkeypatch.setenv("VLLM_DEEPEP_BUFFER_SIZE_MB", "1024")
    with ht.prefill_ht_buffer(producer):
        assert manager._make_all2all_kwargs() == baseline


def test_ht_capacity_check_can_raise_default(producer, monkeypatch):
    from test_deepep_ht_sm import _nvl_only_manager

    manager, _, _ = _nvl_only_manager(
        monkeypatch, 1024, ranks=8, hidden_size=5120, sms=48, hint=768 << 20)
    # The fixture has already installed the wrapper on its private manager.
    monkeypatch.setattr(ht, "apply", lambda: False)
    with ht.prefill_ht_buffer(producer):
        assert manager._make_all2all_kwargs()["num_nvl_bytes"] == 768 << 20
    assert manager._make_all2all_kwargs()["num_nvl_bytes"] == 1024 << 20


@pytest.mark.parametrize("dispatch,combine,expected", [
    (384, 256, 512), (768, 384, 768), (384, 896, 896), (1280, 700, 1280),
    (0, 384, 1024), (384, None, 1024),
])
def test_default_sms_checks_both_hints_without_rebinding(
        producer, monkeypatch, dispatch, combine, expected):
    from test_deepep_ht_sm import _nvl_only_manager

    manager, buffer, baseline = _nvl_only_manager(
        monkeypatch, 1024, ranks=8, hidden_size=8192, sms=24, hint=dispatch << 20)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS")
    monkeypatch.setattr(ht, "apply", lambda: False)
    monkeypatch.setattr(buffer, "set_num_sms", lambda *args: pytest.fail("unexpected SM write"))
    config = NS() if combine is None else NS(get_nvl_buffer_size_hint=lambda h, n: combine << 20)
    monkeypatch.setattr(buffer, "get_combine_config", lambda ranks: config)
    with ht.prefill_ht_buffer(producer):
        assert manager._make_all2all_kwargs() == dict(baseline, num_nvl_bytes=expected << 20)
    assert (manager.num_sms, buffer.num_sms) == (20, 24)


@pytest.mark.parametrize("case", ["shape", "sms", "config", "oversize"])
def test_default_sms_capacity_guard(producer, monkeypatch, case):
    from test_deepep_ht_sm import _nvl_only_manager

    manager, buffer, baseline = _nvl_only_manager(
        monkeypatch, 1024, ranks=8, hidden_size=8192, sms=24, hint=2048 << 20)
    monkeypatch.delenv("VLLM_HCU_DEEPEP_NUM_SMS")
    monkeypatch.setattr(ht, "apply", lambda: False)
    if case == "shape":
        manager.hidden_bytes = None
    elif case == "sms":
        monkeypatch.delattr(buffer, "num_sms")
    elif case == "config":
        monkeypatch.delattr(buffer, "get_dispatch_config")
    with ht.prefill_ht_buffer(producer):
        if case == "oversize":
            with pytest.raises(ValueError, match="safe buffer budget"):
                manager._make_all2all_kwargs()
        else:
            assert manager._make_all2all_kwargs() == baseline
