# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
from __future__ import annotations

import asyncio
import importlib
import os
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
import torch

os.environ.setdefault("VLLM_PLUGINS", "__disabled__")

from vllm_hcu.patch.platform.framework_opt import patch_mooncake_connector


@pytest.fixture(scope="module")
def mooncake():
    return importlib.import_module(patch_mooncake_connector.TARGET_MODULE)


class _RegistrationEngine:
    def __init__(self):
        self.calls: list[tuple[list[int], list[int]]] = []

    def batch_register_memory(self, ptrs, lengths):
        self.calls.append((list(ptrs), list(lengths)))
        return 0


def _worker(
    mooncake,
    *,
    blocks_first: bool,
    split_k_and_v: bool = False,
    use_mla: bool = False,
    tp_size: int = 2,
    tp_rank: int = 0,
):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.use_mla = use_mla
    # Use the real v0.28 topology: it has no v0.25 cache-layout helpers.
    worker.transfer_topo = mooncake.TransferTopology(
        tp_rank=tp_rank, tp_size=tp_size, block_size=16, engine_id="test",
        is_mla=use_mla, is_mamba=False, total_num_kv_heads=16,
        attn_backends=[],
    )
    worker._pp_layer_range = None
    worker.pp_rank = 0
    worker.pp_size = 2
    worker.vllm_config = SimpleNamespace(speculative_config=None)
    worker.engine = _RegistrationEngine()
    worker.is_kv_consumer = True
    worker._layer_specs = {}
    worker._layer_group_indices = {}
    worker._physical_blocks_per_logical_kv_block = 1
    worker.tp_rank = tp_rank
    worker.tp_size = tp_size
    worker.finished_recving_reqs = set()
    worker._kv_load_error = None
    # object.__new__ skips MooncakeConnectorWorker.__init__.
    worker.dsa_layer_split_enabled = False
    worker.block_size = worker.transfer_topo.block_size
    worker._retired_transfers = mooncake._RetiredTransfers()
    worker._early_releases = mooncake._EarlyReleases()
    worker._active_destinations = {}
    worker._waiting_destinations = {}
    worker._kv_send_error = None
    return worker


def _metadata(mooncake, **overrides):
    fields = {
        "remote_hostname": "127.0.0.1",
        "remote_port": 1234,
        "remote_tp_size": 2,
        "remote_tp_rank": 0,
        "req_blocks": {},
        "kv_caches_base_addr": [],
        "block_lens": [],
        "kv_block_lens": [],
        "registered_layer_names": [],
        "registered_layer_indices": [],
        "registered_group_indices": [],
    }
    fields.update(overrides)
    return mooncake.MooncakeXferMetadata(**fields)


def _single_group_regions(mooncake, *, local_payload=8, remote_payload=8):
    local = [
        mooncake.TransferRegion(
            "model.layers.0.self_attn", 0, 1000, 32, local_payload, 0
        )
    ]
    remote = [
        mooncake.TransferRegion(
            "model.layers.0.self_attn", 0, 2000, 32, remote_payload, 0
        )
    ]
    return local, remote


def test_target_metadata_schema_and_round_trip(mooncake):
    assert mooncake.MooncakeXferMetadata.__struct_fields__ == (
        "remote_hostname",
        "remote_port",
        "remote_tp_size",
        "remote_tp_rank",
        "req_blocks",
        "kv_caches_base_addr",
        "block_lens",
        "kv_block_lens",
        "registered_layer_names",
        "registered_layer_indices",
        "registered_group_indices",
        "num_blocks_per_layer",
        "dsa_aux",
        "glm53_kda_tp2_to_tp1",
        "glm53_kda_layouts",
        "glm53_physical_blocks_per_logical",
        "glm53_kernel_block_size",
        "glm53_prefill_tokens",
        "glm53_kda_tp4_to_tp1",
        "glm53_indexer_producer_tp",
        "glm53_indexer_kcache_layout",
    )
    metadata = _metadata(
        mooncake,
        req_blocks={"r": ("x", [[3, 1]])},
        kv_caches_base_addr=[100],
        block_lens=[64],
        kv_block_lens=[24],
        num_blocks_per_layer=[8],
        registered_layer_names=["model.layers.0.self_attn"],
        registered_layer_indices=[0],
        registered_group_indices=[0],
    )
    encoded = msgspec.msgpack.encode(metadata)
    decoded = msgspec.msgpack.decode(encoded, type=mooncake.MooncakeXferMetadata)
    assert decoded == metadata


def test_non_step5_wire_payload_omits_empty_auxiliary_extension(mooncake):
    metadata = _metadata(mooncake)
    payload = msgspec.msgpack.decode(msgspec.msgpack.encode(metadata))
    assert "dsa_aux" not in payload


def test_mooncake_uses_v028_page_layout(mooncake):
    """Whole head slices must be contiguous within v0.28 pages."""
    config = SimpleNamespace(model_config=SimpleNamespace(use_mla=False))
    assert mooncake.MooncakeConnector.get_required_kvcache_layout(config) == "LBHNC"

    mla_config = SimpleNamespace(model_config=SimpleNamespace(use_mla=True))
    assert mooncake.MooncakeConnector.get_required_kvcache_layout(mla_config) is None

    incomplete_config = SimpleNamespace(model_config=None)
    assert (
        mooncake.MooncakeConnector.get_required_kvcache_layout(incomplete_config)
        is None
    )


@pytest.mark.parametrize(
    ("indexer_n_heads", "disable_qsa", "expected"),
    [(8, None, "BLHNC"), (8, "0", "BLHNC"), (8, "1", "LBHNC"), (None, None, "LBHNC")],
)
def test_mooncake_layout_follows_qwen4_exp_qsa(
    mooncake, monkeypatch, indexer_n_heads, disable_qsa, expected
):
    """QSA supports only block-first layouts; BLHNC keeps heads contiguous."""
    if disable_qsa is None:
        monkeypatch.delenv("VLLM_HCU_DISABLE_QSA", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_DISABLE_QSA", disable_qsa)
    hf_config = SimpleNamespace(indexer_n_heads=indexer_n_heads)
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False, hf_text_config=hf_config)
    )
    assert mooncake.MooncakeConnector.get_required_kvcache_layout(config) == expected


def test_qsa_layout_is_resolved_and_registrable(mooncake):
    from vllm.models.qwen4_exp.common.qsa_cache import QSAStateBackend
    from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    assert KVCacheLayout.BLHNC in QSAStateBackend.supported_kv_cache_layouts()
    assert KVCacheLayout.LBHNC not in QSAStateBackend.supported_kv_cache_layouts()

    name = "model.layers.0.self_attn"
    spec = mooncake.FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    raw = torch.zeros(4 * spec.page_size_bytes, dtype=torch.int8)
    placement = KVCacheTensor(
        size=raw.numel(), layers=[name],
        layer_stride=raw.numel(), block_stride=spec.page_size_bytes,
    )
    for layout, ok in ((KVCacheLayout.BLHNC, True), (KVCacheLayout.BLNHC, False)):
        cache = create_kv_cache_views(raw, spec, 4, layout, placement)[0]
        worker = _worker(mooncake, blocks_first=False, tp_size=1)
        worker._layer_specs[name] = spec
        worker._layer_group_indices[name] = 0
        if ok:
            worker.register_kv_caches({name: cache})
            assert worker.kv_block_len_per_layer == [spec.page_size_bytes]
        else:
            with pytest.raises(ValueError, match="BLHNC when Qwen4Exp QSA"):
                worker.register_kv_caches({name: cache})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"remote_block_lens": [64, 64]}, "inconsistent cache-entry counts"),
        ({"local_layer_indices": []}, "local identity fields"),
        ({"remote_base_addrs": [0]}, "positive base addresses"),
        ({"remote_block_lens": [0]}, "positive physical block strides"),
        ({"remote_kv_block_lens": [0]}, "positive KV payload sizes"),
        ({"remote_kv_block_lens": [65]}, "exceeds its physical block stride"),
        ({"remote_layer_names": [""]}, "non-empty layer name"),
        ({"remote_layer_indices": [-1]}, "non-negative layer indices"),
        ({"remote_group_indices": [-1]}, "non-negative group indices"),
        ({"remote_num_blocks_per_layer": []}, "positive block capacity"),
        ({"remote_num_blocks_per_layer": [0]}, "positive block capacity"),
        ({"remote_num_blocks_per_layer": [-1]}, "positive block capacity"),
        ({"remote_num_blocks_per_layer": [True]}, "positive block capacity"),
        ({"remote_num_blocks_per_layer": [2, 3]}, "positive block capacity"),
    ],
)
def test_phase1_metadata_is_structural_and_fail_closed(
    mooncake, overrides, message
):
    kwargs = {
        "local_layer_names": ["model.layers.0.self_attn"],
        "local_layer_indices": [0],
        "local_group_indices": [0],
        "remote_base_addrs": [100],
        "remote_block_lens": [64],
        "remote_kv_block_lens": [24],
        "remote_layer_names": ["model.layers.0.self_attn"],
        "remote_layer_indices": [0],
        "remote_group_indices": [0],
    }
    kwargs.update(overrides)
    assert message in mooncake._validate_phase1_metadata(**kwargs)


def test_phase1_metadata_defers_identity_to_region_alignment(mooncake):
    assert (
        mooncake._validate_phase1_metadata(
            local_layer_names=[
                "model.layers.1.self_attn",
                "model.layers.0.self_attn",
            ],
            local_layer_indices=[1, 0],
            local_group_indices=[0, 0],
            remote_base_addrs=[100, 200],
            remote_block_lens=[64, 64],
            remote_kv_block_lens=[24, 24],
            remote_layer_names=[
                "model.layers.0.self_attn",
                "model.layers.1.self_attn",
            ],
            remote_layer_indices=[0, 1],
            remote_group_indices=[0, 0],
        )
        is None
    )


def test_region_alignment_matches_occurrences_independent_of_order(mooncake):
    local = [
        mooncake.TransferRegion("layer.1", 1, 101, 32, 16, 0),
        mooncake.TransferRegion("layer.0", 0, 102, 32, 16, 0),
        mooncake.TransferRegion("layer.0", 0, 103, 32, 16, 0),
    ]
    remote = [
        mooncake.TransferRegion("layer.0", 0, 201, 32, 16, 0),
        mooncake.TransferRegion("layer.1", 1, 202, 32, 16, 0),
        mooncake.TransferRegion("layer.0", 0, 203, 32, 16, 0),
    ]

    aligned_local, aligned_remote, error = mooncake._align_transfer_regions(
        local, remote
    )

    assert error is None
    assert aligned_local == local
    assert [region.base_addr for region in aligned_remote] == [202, 201, 203]


def test_region_alignment_rejects_missing_repeated_occurrence(mooncake):
    local = [
        mooncake.TransferRegion("layer.0", 0, 101, 32, 16, 0),
        mooncake.TransferRegion("layer.0", 0, 102, 32, 16, 0),
    ]
    remote = [mooncake.TransferRegion("layer.0", 0, 201, 32, 16, 0)]

    aligned_local, aligned_remote, error = mooncake._align_transfer_regions(
        local, remote
    )

    assert aligned_local == []
    assert aligned_remote == []
    assert error is not None and "occurrence 1" in error


@pytest.mark.parametrize(
    ("remote", "message"),
    [
        (["layer.0", 1, 201, 32, 16, 0], "layer index mismatch"),
        (["layer.0", 0, 201, 32, 16, 1], "group index mismatch"),
    ],
)
def test_region_alignment_rejects_identity_mismatch(mooncake, remote, message):
    local = [mooncake.TransferRegion("layer.0", 0, 101, 32, 16, 0)]

    aligned_local, aligned_remote, error = mooncake._align_transfer_regions(
        local, [mooncake.TransferRegion(*remote)]
    )

    assert aligned_local == []
    assert aligned_remote == []
    assert error is not None and message in error


def test_phase1_feature_gates(mooncake):
    valid = SimpleNamespace(has_mamba_layers=False, kv_cache_groups=[object()])
    mooncake._validate_phase1_kv_cache_config(valid, 1)
    mooncake._validate_phase1_kv_cache_config(valid, 2)
    mooncake._validate_phase1_kv_cache_config(
        SimpleNamespace(
            has_mamba_layers=False,
            kv_cache_groups=[object(), object()],
        ),
        1,
    )
    with pytest.raises(ValueError, match="positive number"):
        mooncake._validate_phase1_kv_cache_config(valid, 0)
    # Mamba/GDN groups are accepted; per-layer support is checked at registration.
    mooncake._validate_phase1_kv_cache_config(
        SimpleNamespace(has_mamba_layers=True, kv_cache_groups=[object()]), 1
    )
    with pytest.raises(ValueError, match="at least one"):
        mooncake._validate_phase1_kv_cache_config(
            SimpleNamespace(has_mamba_layers=False, kv_cache_groups=[]), 1
        )


def test_logical_attention_blocks_expand_to_physical_kernel_blocks(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker._physical_blocks_per_logical_kv_block = 2
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object.__new__(mooncake.MLAAttentionSpec))]
    )

    assert worker._logical_to_kernel_block_ids([[2, 0, 1]]) == [
        [4, 5, 0, 1, 2, 3]
    ]


def test_sync_block_size_enables_exact_logical_to_physical_ratio(
    mooncake, monkeypatch
):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.block_size = 64
    worker.vllm_config = object()
    worker._physical_blocks_per_logical_kv_block = 1
    monkeypatch.setattr(mooncake, "get_current_attn_backends", lambda _: [])
    monkeypatch.setattr(
        mooncake,
        "select_common_block_size",
        lambda logical, backends: 32,
    )

    worker._sync_block_size_with_kernel()

    assert worker.block_size == 32
    assert worker._physical_blocks_per_logical_kv_block == 2


@pytest.mark.parametrize("kernel_block_size", [0, 48])
def test_sync_block_size_rejects_invalid_physical_ratio(
    mooncake, monkeypatch, kernel_block_size
):
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.block_size = 64
    worker.vllm_config = object()
    worker._physical_blocks_per_logical_kv_block = 1
    monkeypatch.setattr(mooncake, "get_current_attn_backends", lambda _: [])
    monkeypatch.setattr(
        mooncake,
        "select_common_block_size",
        lambda logical, backends: kernel_block_size,
    )

    with pytest.raises(ValueError, match="positive|integer multiple"):
        worker._sync_block_size_with_kernel()


def test_phase1_gate_runs_before_transfer_engine_creation(mooncake, monkeypatch):
    engine_creations = []

    class _ForbiddenEngine:
        def __init__(self):
            engine_creations.append(True)

    monkeypatch.setattr(mooncake, "TransferEngine", _ForbiddenEngine)
    monkeypatch.setattr(
        mooncake.torch.accelerator,
        "current_device_index",
        lambda: 0,
    )
    monkeypatch.setattr(mooncake.current_platform, "set_device", lambda _: None)
    monkeypatch.setattr(
        mooncake.MooncakeConnectorWorker,
        "_sync_block_size_with_kernel",
        lambda self: None,
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=64),
        model_config=SimpleNamespace(use_mla=False),
    )
    unsupported = SimpleNamespace(
        has_mamba_layers=False,
        kv_cache_groups=[],
    )

    with pytest.raises(ValueError, match="at least one"):
        mooncake.MooncakeConnectorWorker(config, "engine", unsupported)

    assert engine_creations == []


def test_region_expansion_splits_combined_kv_only_when_requested(mooncake):
    common = {
        "base_addrs": [100],
        "block_lens": [40],
        "kv_block_lens": [16],
        "layer_names": ["model.layers.0.self_attn"],
        "layer_indices": [0],
        "group_indices": [0],
    }
    split = mooncake._expand_transfer_regions(
        **common, is_kv_layout_blocks_first=True
    )
    assert [(r.base_addr, r.block_len, r.kv_block_len) for r in split] == [
        (100, 40, 16),
        (116, 40, 16),
    ]
    unsplit = mooncake._expand_transfer_regions(
        **common, is_kv_layout_blocks_first=False
    )
    assert len(unsplit) == 1
    assert unsplit[0].layer_name == "model.layers.0.self_attn"


def test_region_expansion_rejects_payload_larger_than_stride(mooncake):
    with pytest.raises(ValueError, match="exceeds its physical block stride"):
        mooncake._expand_transfer_regions(
            base_addrs=[100],
            block_lens=[24],
            kv_block_lens=[16],
            layer_names=["model.layers.0.self_attn"],
            layer_indices=[0],
            group_indices=[0],
            is_kv_layout_blocks_first=True,
        )


def _attention_spec(mooncake, *, heads=1, block_size=2, head_size=2, **kwargs):
    return mooncake.FullAttentionSpec(
        block_size=block_size, num_kv_heads=heads, head_size=head_size,
        dtype=torch.float16, **kwargs,
    )


def test_sender_registration_failure_reaches_model_worker(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker.is_kv_consumer = False
    worker.is_kv_producer = True
    worker.hostname = "localhost"
    worker.async_zmq_ctx = Mock()
    worker.register_worker_with_bootstrap = AsyncMock(
        side_effect=RuntimeError("bootstrap rejected registration")
    )
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    worker.sender_loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=worker.sender_loop.run_forever, daemon=True)
    loop_thread.start()
    failures = []

    def register():
        try:
            worker.register_kv_caches({name: torch.zeros(2, 1, 2, 4, dtype=torch.float16)})
        except Exception as exc:
            failures.append(exc)

    thread = threading.Thread(target=register, daemon=True)
    try:
        thread.start()
        thread.join(timeout=3)
        assert not thread.is_alive(), "worker hung waiting for failed registration"
        assert len(failures) == 1 and "bootstrap rejected" in str(failures[0])
        worker.async_zmq_ctx.socket.return_value.close.assert_called_once()
    finally:
        worker.sender_loop.call_soon_threadsafe(worker.sender_loop.stop)
        loop_thread.join(timeout=3)
        worker.sender_loop.close()


def test_registration_preserves_padded_stride_and_deduplicates_storage(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    raw = torch.zeros(128, dtype=torch.float16)
    caches = {
        f"model.layers.{i}.self_attn": torch.as_strided(
            raw, size=(2, 1, 2, 4), stride=(16, 8, 4, 1), storage_offset=offset,
        )
        for i, offset in enumerate((0, 40))
    }
    for i, name in enumerate(caches):
        worker._layer_specs[name] = _attention_spec(mooncake)
        worker._layer_group_indices[name] = i
    worker.register_kv_caches(caches)
    assert worker.block_len_per_layer == [32, 32]
    assert worker.kv_block_len_per_layer == [16, 16]
    assert worker.registered_layer_indices == [0, 1]
    assert worker.registered_group_indices == [0, 1]
    assert worker.kv_caches_base_addr == [cache.data_ptr() for cache in caches.values()]
    assert worker.engine.calls == [
        ([raw.untyped_storage().data_ptr()], [raw.untyped_storage().nbytes()])
    ]
    regions = worker._get_transfer_regions(
        worker.kv_caches_base_addr, worker.block_len_per_layer,
        worker.kv_block_len_per_layer, worker.registered_layer_names,
        worker.registered_layer_indices, worker.registered_group_indices,
    )
    # K and V are packed per head/state in C: do not split whole pages in half.
    assert len(regions) == 2
    assert [r.kv_block_len for r in regions] == [16, 16]
    assert [r.group_index for r in regions] == [0, 1]


@pytest.mark.parametrize("spec_type", ["MLAAttentionSpec", "SlidingWindowMLASpec"])
def test_registration_supports_aligned_mla_pages(mooncake, spec_type):
    worker = _worker(mooncake, blocks_first=False, use_mla=True)
    kwargs = {"sliding_window": 8} if spec_type == "SlidingWindowMLASpec" else {}
    spec = getattr(mooncake, spec_type)(
        block_size=2, num_kv_heads=1, head_size=3, dtype=torch.float16,
        alignment=32, **kwargs,
    )
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = spec
    worker._layer_group_indices[name] = 0
    raw = torch.zeros(32, dtype=torch.float16)
    cache = torch.as_strided(raw, size=(2, 1, 2, 3), stride=(16, 6, 3, 1))
    worker.register_kv_caches({name: cache})
    assert worker.kv_block_len_per_layer == [32]
    assert worker.block_len_per_layer == [32]


def test_registration_scales_payload_for_kernel_block_splitting(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    worker._physical_blocks_per_logical_kv_block = 2
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake, block_size=4)
    worker._layer_group_indices[name] = 0
    worker.register_kv_caches({name: torch.zeros((4, 1, 2, 4), dtype=torch.float16)})
    assert worker.kv_block_len_per_layer == [16]
    assert worker.block_len_per_layer == [16]


@pytest.mark.parametrize("cache", [
    torch.zeros((2, 2, 2, 4)).transpose(0, 1),
    (torch.zeros((2, 1, 2, 2)), torch.zeros((2, 1, 2, 2))),
])
def test_registration_rejects_non_page_or_scattered_layouts(mooncake, cache):
    worker = _worker(mooncake, blocks_first=False)
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    with pytest.raises(ValueError, match="canonical contiguous|page tensor"):
        worker.register_kv_caches({name: cache})
    assert worker.engine.calls == []


def test_registration_rejects_payload_larger_than_stride(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake, page_size_padded=64)
    worker._layer_group_indices[name] = 0
    with pytest.raises(ValueError, match="exceeds its physical block stride"):
        worker.register_kv_caches({name: torch.zeros((2, 1, 2, 4), dtype=torch.float16)})
    assert worker.engine.calls == []


def test_registration_rejects_view_outside_storage(mooncake, monkeypatch):
    worker = _worker(mooncake, blocks_first=True)
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    cache = torch.zeros((2, 1, 2, 4), dtype=torch.float16)
    real_storage = cache.untyped_storage()
    monkeypatch.setattr(
        torch.Tensor, "untyped_storage",
        lambda self: SimpleNamespace(data_ptr=real_storage.data_ptr, nbytes=lambda: 1),
    )
    with pytest.raises(ValueError, match="exceeds its registered storage"):
        worker.register_kv_caches({name: cache})


def _producer_worker(mooncake):
    worker = _worker(mooncake, blocks_first=True, tp_size=1)
    worker._has_mamba = worker._pcp_dummy_sender = False
    worker._retired_transfers = mooncake._RetiredTransfers()
    worker._early_releases = mooncake._EarlyReleases()
    worker.is_kv_producer, worker.is_kv_consumer = True, False
    worker._kv_send_error = None
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    worker.kv_caches_base_addr = [1000]
    worker.block_len_per_layer = worker.kv_block_len_per_layer = [16]
    worker.registered_layer_names = ["model.layers.0.self_attn"]
    worker.registered_layer_indices = worker.registered_group_indices = [0]
    worker.num_blocks_per_layer = [4]
    worker.finished_sending_reqs = set()
    worker.xfer_stats = Mock()
    worker._sender_executor = None
    worker._send_blocks = Mock(return_value=0)
    worker._encoder = msgspec.msgpack.Encoder()
    worker._step5_aux = Mock()
    worker._step5_aux.transfer_parameters.return_value = ([], [], [])
    worker.reqs_need_send = {}
    return worker


@pytest.fixture
def sender(mooncake):
    worker = _producer_worker(mooncake)
    send = mooncake.SendBlockMeta("p", "x", [[1]], asyncio.Event())
    send.ready.set()
    worker.reqs_need_send = {"x": send}

    async def transfer(rank=0, requests=None, *, tp_size=2):
        worker.sender_loop = asyncio.get_running_loop()
        socket = AsyncMock()
        meta = _metadata(
            mooncake, remote_tp_size=tp_size, remote_tp_rank=rank,
            req_blocks=requests or {"d": ("x", [[2]])},
            kv_caches_base_addr=[2000], block_lens=[16 // tp_size], kv_block_lens=[16 // tp_size],
            registered_layer_names=worker.registered_layer_names,
            registered_layer_indices=[0], registered_group_indices=[0],
            num_blocks_per_layer=[4],
        )
        await worker.send_kv_to_decode(b"id", socket, meta)
        return msgspec.msgpack.decode(
            socket.send_multipart.await_args.args[0][1], type=mooncake.MooncakeXferResponse
        )

    return worker, send, transfer


@pytest.mark.parametrize("step5,remote_layers,cleanup,valid", [
    (True, [0, 0], False, True),
    (True, [0], False, False),
    (True, [0, 0, 0], False, False),
    (True, [0, 0, 92, 92], False, False),
    (True, [0, 0, 92, 92], True, True),
    (False, [0, 0, 92, 92], False, True),
])
def test_step5_full_stage_requires_every_kv_region(
    mooncake, sender, step5, remote_layers, cleanup, valid,
):
    worker, entry, _ = sender
    worker._step5_pd = step5
    worker.pp_size, worker.pcp_size = (1 if step5 else 2), 1
    worker._step5_aux = None
    # Two occurrences of the same layer are the explicit K and V regions.
    worker.kv_caches_base_addr = [1000, 1100]
    worker.block_len_per_layer = worker.kv_block_len_per_layer = [16, 16]
    worker.registered_layer_names *= 2
    worker.registered_layer_indices = worker.registered_group_indices = [0, 0]
    worker.num_blocks_per_layer = [4, 4]
    count = len(remote_layers)
    meta = _metadata(
        mooncake, remote_tp_size=1, req_blocks={"d": ("x", [] if cleanup else [[2]])},
        kv_caches_base_addr=[2000 + 100 * i for i in range(count)],
        block_lens=[16] * count, kv_block_lens=[16] * count,
        registered_layer_names=[f"model.layers.{i}.self_attn" for i in remote_layers],
        registered_layer_indices=remote_layers, registered_group_indices=[0] * count,
        num_blocks_per_layer=[4] * count,
    )

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        sock = AsyncMock()
        await worker.send_kv_to_decode(b"id", sock, meta)
        response = msgspec.msgpack.decode(
            sock.send_multipart.await_args.args[0][1], type=mooncake.MooncakeXferResponse
        )
        if not valid:
            assert response.status == mooncake.MooncakeXferResponseStatus.ERROR
            worker._send_blocks.assert_not_called()
            assert not entry.sent_ranks and not worker.finished_sending_reqs
        else:
            assert response.ok_reqs == ["d"] and worker.finished_sending_reqs == {"p"}
            if cleanup:
                worker._send_blocks.assert_not_called()
            else:
                worker._send_blocks.assert_called_once_with(
                    "127.0.0.1:1234", [1016, 1116], [2032, 2132], [16, 16]
                )

    asyncio.run(run())


@pytest.mark.parametrize("producer_layers,consumer_layers,valid", [
    ([], [0], False), ([0], [0, 1], False), ([0, 1], [0], False),
    ([0, 1], [1, 0], True), ([], [], True),
])
def test_step5_full_stage_requires_matching_dsa_layers(
    mooncake, sender, producer_layers, consumer_layers, valid,
):
    worker, entry, _ = sender
    worker._step5_pd = True
    worker.pp_size = worker.pcp_size = 1
    names = ["model.layers.0.self_attn", "model.layers.1.self_attn"]
    worker.registered_layer_names = names
    worker.registered_layer_indices = [0, 1]
    worker.registered_group_indices = [0, 0]
    worker.kv_caches_base_addr = [1000, 1100]
    worker.block_len_per_layer = worker.kv_block_len_per_layer = [16, 16]
    worker.num_blocks_per_layer = [4, 4]
    if producer_layers:
        worker._step5_aux.indexers = {names[i]: object() for i in producer_layers}
    else:
        worker._step5_aux = None
    meta = _metadata(
        mooncake, remote_tp_size=1, req_blocks={"d": ("x", [[2]])},
        kv_caches_base_addr=[2000, 2100], block_lens=[16, 16], kv_block_lens=[16, 16],
        registered_layer_names=names, registered_layer_indices=[0, 1],
        registered_group_indices=[0, 0], num_blocks_per_layer=[4, 4],
        dsa_aux={"d": {names[i]: (0, 3000, 4, 4, 3100, 3200, 4, 1) for i in consumer_layers}},
    )

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        sock = AsyncMock()
        await worker.send_kv_to_decode(b"id", sock, meta)
        response = msgspec.msgpack.decode(
            sock.send_multipart.await_args.args[0][1], type=mooncake.MooncakeXferResponse
        )
        if valid:
            assert response.ok_reqs == ["d"] and worker.finished_sending_reqs == {"p"}
            worker._send_blocks.assert_called_once()
        else:
            assert response.status == mooncake.MooncakeXferResponseStatus.ERROR
            worker._send_blocks.assert_not_called()
            assert not entry.sent_ranks and not worker.finished_sending_reqs
            if worker._step5_aux is not None:
                worker._step5_aux.pin_source.assert_not_called()

    asyncio.run(run())


def test_send_does_not_count_a_repeated_consumer_twice(sender):
    worker, _, transfer = sender

    async def run():
        assert (await transfer()).ok_reqs == ["d"]
        duplicate = await transfer()
        assert not duplicate.ok_reqs
        assert not worker.finished_sending_reqs
        worker._step5_aux.release.assert_not_called()
        assert (await transfer(1)).ok_reqs == ["d"]
        assert worker.finished_sending_reqs == {"p"}
        worker._step5_aux.release.assert_called_once_with("x", worker._step5_aux.pin_source.return_value)
        assert worker._send_blocks.call_count == 2

    asyncio.run(run())


def test_step5_duplicate_transfer_in_one_message_never_reaches_dma(sender):
    worker, _, transfer = sender
    worker._step5_pd = True
    response = asyncio.run(transfer(requests={"d": ("x", [[2]]), "e": ("x", [[3]])}))
    assert not response.ok_reqs
    worker._send_blocks.assert_not_called()
    worker._step5_aux.release.assert_not_called()


@pytest.mark.parametrize("stage", ["planning", "engine"])
def test_failed_send_does_not_pin_expired_snapshot(sender, stage):
    worker, send, transfer = sender
    if stage == "planning":
        worker._build_transfer_params = AsyncMock(side_effect=RuntimeError(stage))
    else:
        worker._send_blocks.side_effect = RuntimeError(stage)

    async def run():
        with pytest.raises(RuntimeError, match=stage):
            await transfer()
        assert not worker._active_destinations
        send.expire_time = 0
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        worker._step5_aux.release.assert_called_once_with("x", worker._step5_aux.pin_source.return_value)

    asyncio.run(run())


def test_cancelled_send_pins_source_until_executor_stops(sender):
    worker, send, transfer = sender
    started, resume = threading.Event(), threading.Event()

    def write(*args):
        started.set()
        assert resume.wait(5)
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        task = asyncio.create_task(transfer())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            send.expire_time = 0
            assert not await worker.fetch_finished_sending_reqs()
            worker._step5_aux.release.assert_not_called()
        finally:
            resume.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        async def wait_for_expiry():
            while not await worker.fetch_finished_sending_reqs():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_expiry(), timeout=5)
        worker._step5_aux.release.assert_called_once_with("x", worker._step5_aux.pin_source.return_value)

    asyncio.run(run())


def test_orphaned_decode_query_times_out_without_retaining_placeholder(
    mooncake, sender, monkeypatch,
):
    worker, _, transfer = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.01)
    response = asyncio.run(transfer(requests={"early": ("missing", [[2]])}))
    assert response.err_reqs == ["early"]
    assert set(worker.reqs_need_send) == {"x"}


def test_retired_id_fast_path_is_bounded_and_never_confirms_real_kv(
    mooncake, sender, monkeypatch,
):
    worker, _, transfer = sender
    history = worker._retired_transfers = mooncake._RetiredTransfers(capacity=2)
    history.add("evicted")
    history.add("old")
    history.add("other")
    assert "evicted" not in history
    assert "old" in history and "other" in history
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def run():
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "wait", Mock(side_effect=AssertionError("waited")))
            ack = await transfer(requests={"a": ("old", []), "b": ("other", [[]])})
            assert set(ack.ok_reqs) == {"a", "b"}
        response = await transfer(requests={
            "evicted-cleanup": ("evicted", [[]]), "real": ("old", [[0]]),
        })
        assert response.err_reqs == ["real"]
        assert set(worker.reqs_need_send) == {"x"}
        worker._send_blocks.assert_not_called()
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["new"] = ("old", [])
        await worker.record_send_reqs(meta)
        meta.reqs_to_send["new"] = ("old", [[1]])
        await worker.record_send_reqs(meta)
        assert "old" not in history
        assert (await transfer(requests={"d": ("old", [[2]])})).ok_reqs == ["d"]
        worker._send_blocks.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["publish", "shutdown"])
def test_real_waiters_after_continue_do_not_block_ready_transfers(
    mooncake, sender, monkeypatch, finish,
):
    worker, _, _ = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 60)
    worker.num_sender_tasks = 2
    worker.hostname = "localhost"
    worker.register_worker_with_bootstrap = AsyncMock()
    worker._xfer_meta_decoder = msgspec.msgpack.Decoder(mooncake.MooncakeXferMetadata)
    worker.async_zmq_ctx = Mock()
    socket = worker.async_zmq_ctx.socket.return_value
    status = mooncake.MooncakeXferResponseStatus

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        worker.sender_worker_queue = asyncio.Queue()
        incoming, outgoing = asyncio.Queue(), asyncio.Queue()
        socket.recv_multipart = incoming.get
        socket.send_multipart = outgoing.put

        def enqueue(label, requests):
            for rank in (0, 1):
                msg = _metadata(
                    mooncake, remote_tp_rank=rank, req_blocks=requests,
                    kv_caches_base_addr=[2000], block_lens=[8], kv_block_lens=[8],
                    registered_layer_names=worker.registered_layer_names,
                    registered_layer_indices=[0], registered_group_indices=[0],
                    num_blocks_per_layer=[4],
                )
                incoming.put_nowait((f"{label}-{rank}", worker._encoder.encode(msg)))

        async def replies(label, expected, rid):
            identities = set()
            for _ in (0, 1):
                identity, data = await asyncio.wait_for(outgoing.get(), timeout=5)
                identities.add(identity)
                response = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferResponse)
                assert response.status == expected and response.ok_reqs == [rid]
            assert identities == {f"{label}-0", f"{label}-1"}

        ready = asyncio.Event()
        listener = asyncio.create_task(worker._mooncake_sender_listener(ready))
        try:
            await asyncio.wait_for(ready.wait(), timeout=5)
            # Both TP ranks get a partial reply, then wait for slow prefill.
            enqueue("early", {"first": ("x", [[1]]), "slow": ("slow", [[2]])})
            await replies("early", status.CONTINUE, "first")
            assert len(worker.reqs_need_send["slow"].waiters) == 2
            meta = mooncake.MooncakeConnectorMetadata()
            meta.reqs_to_send["p-fast"] = ("fast", [[3]])
            await worker.record_send_reqs(meta)
            enqueue("later", {"live": ("fast", [[3]])})
            await replies("later", status.FINISH, "live")
            assert await worker.fetch_finished_sending_reqs() == {"p", "p-fast"}
            assert not worker.reqs_need_send["slow"].ready.is_set()
            # Invalid metadata still gets a response and does not kill dispatch.
            incoming.put_nowait(("invalid", b"\xc1"))
            identity, data = await asyncio.wait_for(outgoing.get(), timeout=5)
            assert identity == "invalid"
            assert msgspec.msgpack.decode(data, type=mooncake.MooncakeXferResponse).status == status.ERROR
            if finish == "publish":
                meta.reqs_to_send = {"p-slow": ("slow", [[1]])}
                await worker.record_send_reqs(meta)
                await replies("early", status.FINISH, "slow")
                assert await worker.fetch_finished_sending_reqs() == {"p-slow"}
                await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
        await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
        assert not worker.reqs_need_send and worker._kv_send_error is None
        socket.close.assert_called_once()

    asyncio.run(run())


@pytest.mark.parametrize("finish", ["complete", "cancel", "error"])
def test_ready_waiter_survives_expiry_during_an_earlier_write_in_same_batch(
    mooncake, sender, finish,
):
    worker, _, transfer = sender
    started, resume = threading.Event(), threading.Event()

    def write(*args):
        started.set()
        assert resume.wait(5)
        if finish == "error":
            raise RuntimeError("write failed")
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        worker._sender_write_slots = asyncio.BoundedSemaphore(1)
        requests = {"a": ("x", [[1]]), "b": ("y", [[2]])}
        batch = asyncio.create_task(transfer(0, requests))
        try:
            # A's first response is still in flight. B has a real waiter
            # but cannot enter the next response until that write returns.
            assert await asyncio.to_thread(started.wait, 5)
            meta = mooncake.MooncakeConnectorMetadata()
            meta.reqs_to_send = {"p-b": ("y", [[2]]), "idle": ("z", [[3]])}
            await worker.record_send_reqs(meta)
            later = worker.reqs_need_send["y"]
            assert later.ready.is_set() and later.waiters == {0: 1}
            assert not later.sending_ranks
            later.expire_time = worker.reqs_need_send["z"].expire_time = 0
            assert await worker.fetch_finished_sending_reqs() == {"idle"}
            assert worker.reqs_need_send["y"] is later
            worker._step5_aux.release.assert_called_once_with("z", None)
            if finish == "cancel":
                batch.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await batch
        finally:
            resume.set()
            await asyncio.gather(batch, return_exceptions=True)
        assert not later.waiters
        if finish == "complete":
            assert batch.result().ok_reqs == ["b"]
            assert later.sent_ranks == {0}
            await transfer(1, requests)
            assert await worker.fetch_finished_sending_reqs() == {"p", "p-b"}
            assert worker._send_blocks.call_count == 3
        else:
            if finish == "error":
                with pytest.raises(RuntimeError, match="write failed"):
                    batch.result()
            # An abandoned waiter must not make an expired snapshot immortal.
            assert await worker.fetch_finished_sending_reqs() == {"p-b"}
            assert "y" not in worker.reqs_need_send
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


def test_timed_out_waiter_does_not_prevent_later_snapshot_expiry(mooncake, sender, monkeypatch):
    worker, _, transfer = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def run():
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["p-b"] = ("y", [])
        await worker.record_send_reqs(meta)
        assert (await transfer(0, {"b": ("y", [[2]])})).err_reqs == ["b"]
        assert not worker.reqs_need_send["y"].waiters
        meta.reqs_to_send["p-b"] = ("y", [[2]])
        await worker.record_send_reqs(meta)
        worker.reqs_need_send["y"].expire_time = 0
        assert await worker.fetch_finished_sending_reqs() == {"p-b"}
        worker._step5_aux.release.assert_called_once_with("y", None)

    asyncio.run(run())


def test_sender_write_limit_tracks_actual_executor_completion(sender):
    worker, entry, transfer = sender
    started, resume = threading.Event(), threading.Event()

    def write(*args):
        started.set()
        assert resume.wait(5)
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        waiting = asyncio.Event()

        class OneSlot(asyncio.BoundedSemaphore):
            async def acquire(self):
                if self.locked():
                    waiting.set()
                return await super().acquire()

        worker._sender_write_slots = OneSlot(1)
        first = asyncio.create_task(transfer(0))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            second = asyncio.create_task(transfer(1))
            await asyncio.wait_for(waiting.wait(), timeout=3)
            worker._send_blocks.assert_called_once()
            assert entry.sending_ranks == {0, 1}
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert entry.sending_ranks == {0}
            assert worker._sender_write_slots.locked()
        finally:
            resume.set()
        assert (await asyncio.wait_for(transfer(1), timeout=5)).ok_reqs == ["d"]
        assert not worker._sender_write_slots.locked() and not entry.sending_ranks
        assert entry.sent_ranks == {1}
        assert (await transfer(0)).ok_reqs == ["d"]
        assert worker.finished_sending_reqs == {"p"}

    asyncio.run(run())


def test_unknown_cleanup_burst_does_not_exhaust_sender_tasks(mooncake, sender, monkeypatch):
    worker, _, _ = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 60)
    worker._xfer_meta_decoder = msgspec.msgpack.Decoder(mooncake.MooncakeXferMetadata)
    socket = AsyncMock()

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        worker.sender_worker_queue = asyncio.Queue()
        tasks = [asyncio.create_task(worker._sender_worker(socket)) for _ in range(2)]
        try:
            for index in range(9):
                req = {"active": ("x", [[2]])} if index == 8 else {f"d{index}": (f"t{index}", [])}
                msg = _metadata(
                    mooncake, req_blocks=req, kv_caches_base_addr=[2000],
                    block_lens=[8], kv_block_lens=[8], num_blocks_per_layer=[4],
                    registered_layer_names=worker.registered_layer_names,
                    registered_layer_indices=[0], registered_group_indices=[0],
                )
                worker.sender_worker_queue.put_nowait((str(index), worker._encoder.encode(msg)))
            await asyncio.wait_for(worker.sender_worker_queue.join(), timeout=5)
            replies = {
                item.args[0][0]: msgspec.msgpack.decode(
                    item.args[0][1], type=mooncake.MooncakeXferResponse
                )
                for item in socket.send_multipart.await_args_list
            }
            assert len(replies) == 9 and replies["8"].ok_reqs == ["active"]
            assert set(worker.reqs_need_send) == {"x"}
            worker._send_blocks.assert_called_once()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_pending_cleanups_are_bounded_expire_and_do_not_override_real_waiters(
    mooncake, sender, monkeypatch,
):
    worker, _, transfer = sender
    pending = worker._early_releases = mooncake._EarlyReleases(capacity=2)
    now = [1.]
    monkeypatch.setattr(mooncake, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 60)

    async def run():
        for tid in ("a", "b", "c"):
            await transfer(0, {"cleanup": (tid, [])})
        assert pending.pop("a") is None
        assert pending.pop("b") == (2, {0}, {"cleanup"})
        now[0] += 61
        await worker.fetch_finished_sending_reqs()
        assert not pending._entries and pending._consumer_count == 0
        real = asyncio.create_task(transfer(0, {"live": ("c", [[2]])}))
        await asyncio.sleep(0)
        for rank in (0, 1):
            await transfer(rank, {"cleanup": ("c", [])})
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["p-c"] = ("c", [[1]])
        await worker.record_send_reqs(meta)
        assert not worker.finished_sending_reqs
        assert (await real).ok_reqs == ["live"]
        assert worker.finished_sending_reqs == {"p-c"}
        worker._send_blocks.assert_called_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_completed_consumer_cannot_retire_or_read_another_generation(mooncake, sender):
    worker, _, transfer = sender

    async def run():
        for rank in (0, 1):
            await transfer(rank, {"old": ("x", [[2]])})
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        assert (await transfer(0, {"old": ("x", [[2]])})).status == mooncake.MooncakeXferResponseStatus.ERROR
        assert not worker.reqs_need_send
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["new-p"] = ("x", [])
        await worker.record_send_reqs(meta)
        meta.reqs_to_send["new-p"] = ("x", [[3]])
        await worker.record_send_reqs(meta)
        for rank in (0, 1):
            await transfer(rank, {"old": ("x", [])})
            assert (await transfer(rank, {"old": ("x", [[2]])})).status == mooncake.MooncakeXferResponseStatus.ERROR
        assert not worker.finished_sending_reqs
        assert worker._send_blocks.call_count == 2
        assert not worker.reqs_need_send["x"].sent_ranks
        for rank in (0, 1):
            assert (await transfer(rank, {"new-d": ("x", [[2]])})).ok_reqs == ["new-d"]
        assert worker.finished_sending_reqs == {"new-p"}
        assert worker._send_blocks.call_count == 4

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_cancelled_producer_rejects_its_old_waiter_after_reuse(mooncake, sender):
    worker, _, transfer = sender

    async def run():
        first = mooncake.MooncakeConnectorMetadata()
        first.reqs_to_send["old-p"] = ("shared", [])
        await worker.record_send_reqs(first)
        old = {"old-d": ("shared", [[2]])}
        task = asyncio.create_task(transfer(0, old))
        await asyncio.sleep(0)
        assert worker.reqs_need_send["shared"].waiters
        cancel = mooncake.MooncakeConnectorMetadata()
        cancel.reqs_not_processed.add("shared")
        cancel.aborted_req_ids.add("old-p")
        await worker.record_send_reqs(cancel)
        assert not (await task).ok_reqs
        replacement = mooncake.MooncakeConnectorMetadata()
        replacement.reqs_to_send["new-p"] = ("shared", [])
        await worker.record_send_reqs(replacement)
        replacement.reqs_to_send["new-p"] = ("shared", [[3]])
        await worker.record_send_reqs(replacement)
        assert (await transfer(0, old)).status == mooncake.MooncakeXferResponseStatus.ERROR
        await transfer(0, {"old-d": ("shared", [])})
        assert not worker.reqs_need_send["shared"].sent_ranks
        worker._send_blocks.assert_not_called()
        for rank in (0, 1):
            assert (await transfer(rank, {"new-d": ("shared", [[2]])})).ok_reqs == ["new-d"]
        assert worker.finished_sending_reqs == {"new-p"}

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_retired_release_cannot_claim_next_producers_nonwaiting_rank(mooncake, sender):
    worker, _, transfer = sender

    async def run():
        for rank in (0, 1):
            await transfer(rank)
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        live = {"new-d": ("x", [[2]])}
        cleanup = {"retired": ("x", [])}
        first = asyncio.create_task(transfer(0, live))
        await asyncio.sleep(0)
        await transfer(1, cleanup)
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["new-p"] = ("x", [])
        await worker.record_send_reqs(meta)
        meta.reqs_to_send["new-p"] = ("x", [[1]])
        await worker.record_send_reqs(meta)
        assert (await first).ok_reqs == ["new-d"]
        await transfer(1, cleanup)
        assert not worker.finished_sending_reqs
        assert (await transfer(1, live)).ok_reqs == ["new-d"]
        assert worker.finished_sending_reqs == {"new-p"}

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_early_releases_preserve_identities_but_only_credit_a_rank_once(mooncake, sender):
    worker, _, transfer = sender

    async def run():
        for rid in ("a", "b", "b"):
            await transfer(0, {rid: ("shared", [])})
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["first"] = ("shared", [[1]])
        await worker.record_send_reqs(meta)
        assert worker.reqs_need_send["shared"].sent_ranks == {0}
        assert not worker.finished_sending_reqs
        await transfer(1, {"a": ("shared", [])})
        assert await worker.fetch_finished_sending_reqs() == {"first"}
        meta.reqs_to_send = {"second": ("shared", [])}
        await worker.record_send_reqs(meta)
        meta.reqs_to_send = {"second": ("shared", [[2]])}
        await worker.record_send_reqs(meta)
        for rank in (0, 1):
            await transfer(rank, {"b": ("shared", [])})
        assert not worker.finished_sending_reqs
        assert not worker.reqs_need_send["shared"].sent_ranks

    asyncio.run(run())


@pytest.mark.parametrize("order", ["early", "same_batch", "after_retirement"])
def test_ignored_cleanup_cannot_finish_a_reused_producer(mooncake, sender, order):
    worker, _, transfer = sender
    cleanup = {"cancelled": ("shared", [[]])}
    live = {"active": ("shared", [[2]])}

    async def publish(owner):
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send[owner] = ("shared", [])
        await worker.record_send_reqs(meta)
        meta.reqs_to_send[owner] = ("shared", [[1]])
        await worker.record_send_reqs(meta)

    async def run():
        if order == "early":
            for rank in (0, 1):
                await transfer(rank, cleanup)
            tasks = [asyncio.create_task(transfer(rank, live)) for rank in (0, 1)]
            await asyncio.sleep(0)
            await publish("first")
            for task in tasks:
                assert (await task).ok_reqs == ["active"]
        else:
            await publish("first")
            for rank in (0, 1):
                batch = {**cleanup, **live} if order == "same_batch" else live
                assert (await transfer(rank, batch)).ok_reqs == ["active"]
        assert await worker.fetch_finished_sending_reqs() == {"first"}
        if order == "after_retirement":
            for rank in (0, 1):
                await transfer(rank, cleanup)
        await publish("second")
        for rank in (0, 1):
            await transfer(rank, cleanup)
        assert not worker.finished_sending_reqs
        assert not worker.reqs_need_send["shared"].sent_ranks
        for rank in (0, 1):
            assert (await transfer(rank, {"new": ("shared", [[2]])})).ok_reqs == ["new"]
        assert await worker.fetch_finished_sending_reqs() == {"second"}
        assert worker._send_blocks.call_count == 4

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("cleanup_first", [True, False])
def test_early_cleanup_topology_cannot_override_real_waiters(
    mooncake, sender, cleanup_first,
):
    worker, _, transfer = sender

    async def cleanup():
        response = await transfer(3, {"cleanup": ("shared", [])}, tp_size=4)
        assert response.ok_reqs == ["cleanup"]

    async def run():
        if cleanup_first:
            await cleanup()
        first = asyncio.create_task(transfer(0, {"live": ("shared", [[2]])}))
        await asyncio.sleep(0)
        if not cleanup_first:
            await cleanup()
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["p-live"] = ("shared", [[1]])
        await worker.record_send_reqs(meta)
        assert (await first).ok_reqs == ["live"]
        assert worker.reqs_need_send["shared"].sent_ranks == {0}
        assert (await transfer(1, {"live": ("shared", [[2]])})).ok_reqs == ["live"]
        assert worker.finished_sending_reqs == {"p-live"}
        assert worker._send_blocks.call_count == 2

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_notified_timeout_blocks_orphan_retry_but_not_new_consumers(
    mooncake, sender, monkeypatch,
):
    worker, _, transfer = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def run():
        old = {"old": ("shared", [[2]])}
        assert (await transfer(0, old)).err_reqs == ["old"]
        assert "shared" not in worker.reqs_need_send
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["new-p"] = ("shared", [[1]])
        await worker.record_send_reqs(meta)
        assert (await transfer(0, old)).status == mooncake.MooncakeXferResponseStatus.ERROR
        worker._send_blocks.assert_not_called()
        for rank in (0, 1):
            assert (await transfer(rank, {"new": ("shared", [[2]])})).ok_reqs == ["new"]
        assert worker.finished_sending_reqs == {"new-p"}

    asyncio.run(run())


@pytest.mark.parametrize("evict_history", [False, True])
@pytest.mark.parametrize("admitted", [False, True])
def test_step5_timed_out_consumer_does_not_reopen_or_reject_another_pull(
    mooncake, sender, monkeypatch, evict_history, admitted,
):
    worker, _, transfer = sender
    worker._step5_pd = True
    worker._retired_transfers = mooncake._RetiredTransfers(capacity=1)
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.05)

    async def run():
        waiting = mooncake.MooncakeConnectorMetadata()
        if admitted:
            waiting.reqs_to_send["late-p"] = ("late", [])
            await worker.record_send_reqs(waiting)
        old = {"cancelled": ("late", [[2]])}
        timeout = await transfer(0, old)
        assert timeout.err_reqs == timeout.retired_reqs == ["cancelled"]
        if evict_history:
            worker._retired_transfers.remember_consumer("other", "another")
            assert worker._retired_transfers.completed("late", "cancelled") is not admitted
        if not admitted:
            assert "late" not in worker.reqs_need_send
            assert (await transfer(0, old)).retired_reqs == ["cancelled"]
        # Publication after the timeout must not write into released blocks,
        # even if a delayed consumer message accompanies a fresh request.
        waiting.reqs_to_send["late-p"] = ("late", [[3]])
        await worker.record_send_reqs(waiting)
        assert not worker._retired_transfers._unclaimed
        assert (await transfer(0, old)).retired_reqs == ["cancelled"]
        worker._send_blocks.assert_not_called()
        await transfer(0, {"cancelled": ("late", [])})
        assert not worker.reqs_need_send["late"].sent_ranks
        response = await transfer(1, {**old, "live": ("x", [[1]])})
        assert response.ok_reqs == ["live"]
        assert response.err_reqs == response.retired_reqs == ["cancelled"]
        assert not worker.reqs_need_send["late"].sent_ranks
        worker._send_blocks.assert_called_once()
        # A different consumer can still pull the published snapshot.
        fresh = await transfer(0, {"fresh": ("late", [[2]])})
        assert fresh.ok_reqs == ["fresh"]

    asyncio.run(run())


def test_step5_unclaimed_retirement_capacity_and_abort(mooncake, sender, monkeypatch):
    worker, _, transfer = sender
    worker._step5_pd = True
    history = worker._retired_transfers = mooncake._RetiredTransfers(capacity=1)
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def run():
        assert (await transfer(0, {"a": ("first", [[1]])})).retired_reqs == ["a"]
        second = {"b": ("second", [[2]])}
        failed = await transfer(0, second)
        assert failed.err_reqs == ["b"] and not failed.retired_reqs
        assert history.completed("first", "a")
        abort = mooncake.MooncakeConnectorMetadata()
        abort.reqs_not_processed.add("first")
        await worker.record_send_reqs(abort)
        assert "first" in history
        assert (await transfer(0, second)).retired_reqs == ["b"]
        worker._send_blocks.assert_not_called()

    asyncio.run(run())


def test_step5_ready_timeout_still_fails_a_live_consumer(
    mooncake, sender, receiver, monkeypatch,
):
    worker, _, transfer = sender
    worker._step5_pd = receiver._step5_pd = True
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.05)
    pull = mooncake.PullReqMeta("live", "absent", [[1]], "engine", "addr", producer_tp_size=2, pull_tasks_count=1)

    async def run():
        timeout = await transfer(0, {"live": ("absent", [[1]])})
        assert timeout.retired_reqs == ["live"]
        receiver.process_pulling_result(timeout, {"live": pull})
        assert not receiver.finished_recving_reqs
        with pytest.raises(RuntimeError, match="already retired"):
            await receiver.fetch_finished_recving_reqs()
        worker._send_blocks.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("in_flight", ["waiting", "writing"])
def test_step5_completed_consumer_cannot_confirm_a_busy_rank(sender, mooncake, in_flight):
    worker, entry, transfer = sender
    worker._step5_pd = True
    worker._retired_transfers.remember_consumer("x", "d")
    if in_flight == "waiting":
        entry.waiters[0] = 1
    else:
        entry.active_pulls[0, ("d",)] = _metadata(mooncake)
    result = asyncio.run(transfer(0))
    assert result.status == mooncake.MooncakeXferResponseStatus.ERROR
    assert not result.retired_reqs
    worker._send_blocks.assert_not_called()


def test_step5_worker_rejects_overlapping_producer_ids(mooncake, sender):
    worker, old, _ = sender
    worker._step5_pd = True
    meta = mooncake.MooncakeConnectorMetadata()
    meta.reqs_to_send["replacement"] = ("x", [[3]])
    with pytest.raises(ValueError, match="active producer"):
        asyncio.run(worker.record_send_reqs(meta))
    assert worker.reqs_need_send["x"] is old
    assert old.p_req_id == "p" and old.local_block_ids == [[1]]


def test_release_notification_before_producer_admission_still_releases_once(mooncake, sender):
    worker, _, transfer = sender
    worker._step5_pd = True
    requests = {"cleanup": ("early", [[]])}

    async def run():
        early = asyncio.create_task(transfer(0, requests))
        await asyncio.sleep(0)
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["producer"] = ("early", [[1]])
        await worker.record_send_reqs(meta)
        assert (await early).ok_reqs == ["cleanup"]
        duplicate = await transfer(0, requests)
        assert duplicate.status == mooncake.MooncakeXferResponseStatus.FINISH
        assert not duplicate.err_reqs
        worker._step5_aux.release.assert_not_called()
        assert (await transfer(1, requests)).ok_reqs == ["cleanup"]
        assert worker.finished_sending_reqs == {"producer"}
        assert "early" in worker._retired_transfers
        worker._step5_aux.release.assert_called_once_with("early", None)
        worker._send_blocks.assert_not_called()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_replayed_cleanup_does_not_break_delayed_step5_pull(
    mooncake, sender, receiver, monkeypatch,
):
    worker, entry, transfer = sender
    worker._step5_pd = receiver._step5_pd = True
    worker._step5_aux = None
    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [8]
    receiver.registered_layer_names = worker.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    pulls = {
        rid: mooncake.PullReqMeta(rid, tid, blocks, "engine", "addr",
                                  pull_tasks_count=1, producer_tp_size=1)
        for rid, tid, blocks in (("cleanup", "x", []), ("live", "y", [[2]]))
    }
    replies = []
    sock = AsyncMock()
    sock.setsockopt = Mock()

    async def send(data):
        message = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
        reply = AsyncMock()
        task = asyncio.create_task(worker.send_kv_to_decode(b"mixed", reply, message))
        # The repeated release becomes ready before the live prefill publishes.
        await asyncio.sleep(0)
        while entry.waiters:
            await asyncio.sleep(0)
        publish = mooncake.MooncakeConnectorMetadata()
        publish.reqs_to_send["p-y"] = ("y", [[3]])
        await worker.record_send_reqs(publish)
        await task
        replies.extend(call.args[0][1] for call in reply.send_multipart.await_args_list)

    async def run():
        assert (await transfer(0, {"cleanup": ("x", [])})).ok_reqs == ["cleanup"]
        sock.send = send
        sock.recv.side_effect = lambda: replies.pop(0)
        monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))
        await receiver.receive_kv_from_single_worker("producer", pulls)
        assert await receiver.fetch_finished_recving_reqs() == {"live"}
        assert not await receiver.fetch_finished_recving_reqs()
        assert not replies and entry.sent_ranks == {0}
        assert not await worker.fetch_finished_sending_reqs()
        worker._send_blocks.assert_called_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("step5", [False, True])
@pytest.mark.parametrize("finish", ["publish", "cancel", "timeout"])
def test_waiting_source_reserves_destination_until_handoff(
    mooncake, sender, monkeypatch, step5, finish,
):
    worker, ready, transfer = sender
    worker._step5_pd = step5
    worker._step5_aux = None
    unrelated = mooncake.SendBlockMeta("p-z", "z", [[3]], asyncio.Event())
    unrelated.ready.set()
    worker.reqs_need_send["z"] = unrelated
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.2 if finish == "timeout" else 5)

    async def run():
        waiting = asyncio.create_task(transfer(0, {"slow": ("y", [[2]])}, tp_size=1))
        await asyncio.sleep(0)
        assert worker.reqs_need_send["y"].waiters == {0: 1}
        batch = {"conflict": ("x", [[2]]), "safe": ("z", [[1]])}
        result = await transfer(0, batch, tp_size=1)
        assert result.err_reqs == ["conflict"] and result.ok_reqs == ["safe"]
        assert not ready.sent and not ready.sending
        worker._send_blocks.assert_called_once_with("127.0.0.1:1234", [1048], [2016], [16])
        assert await worker.fetch_finished_sending_reqs() == {"p-z"}

        if finish == "publish":
            publish = mooncake.MooncakeConnectorMetadata()
            publish.reqs_to_send["p-y"] = ("y", [[2]])
            await worker.record_send_reqs(publish)
            assert (await waiting).ok_reqs == ["slow"]
            assert await worker.fetch_finished_sending_reqs() == {"p-y"}
        elif finish == "cancel":
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        else:
            assert (await waiting).err_reqs == ["slow"]
        assert "y" not in worker.reqs_need_send
        assert not worker._waiting_destinations
        assert (await transfer(0, {"fresh": ("x", [[2]])}, tp_size=1)).ok_reqs == ["fresh"]
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        assert not worker._active_destinations

    asyncio.run(asyncio.wait_for(run(), timeout=6))


def test_waiter_retry_keeps_exact_mapping_until_last_waiter_leaves(mooncake, sender):
    worker, _, transfer = sender
    worker._step5_aux = None

    async def run():
        original = {"a": ("y", [[1, 2]])}
        tasks = [asyncio.create_task(transfer(0, original, tp_size=1)) for _ in range(2)]
        await asyncio.sleep(0)
        assert worker.reqs_need_send["y"].waiters == {0: 2}
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        assert worker.reqs_need_send["y"].waiters == {0: 1}
        # The page set is unchanged, but changing the order remaps the KV.
        changed = await transfer(0, {"a": ("y", [[2, 1]])}, tp_size=1)
        assert changed.err_reqs == ["a"]
        assert (await transfer(0, {"b": ("x", [[1]])}, tp_size=1)).err_reqs == ["b"]
        worker._send_blocks.assert_not_called()

        publish = mooncake.MooncakeConnectorMetadata()
        publish.reqs_to_send["p-y"] = ("y", [[1, 3]])
        await worker.record_send_reqs(publish)
        assert (await tasks[1]).ok_reqs == ["a"]
        worker._send_blocks.assert_called_once()
        assert not worker._waiting_destinations and not worker._active_destinations

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("cancel", [False, True])
def test_destination_held_across_sources_until_executor_returns(mooncake, sender, cancel):
    worker, first, transfer = sender
    worker._step5_aux = None
    other = mooncake.SendBlockMeta("second", "y", [[3]], asyncio.Event())
    other.ready.set()
    worker.reqs_need_send["y"] = other
    started, release = threading.Event(), threading.Event()

    def write(*args):
        if not started.is_set():
            started.set()
            assert release.wait(5)
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        task = asyncio.create_task(transfer(0, {"a": ("x", [[2]])}, tp_size=1))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            retry = {"b": ("y", [[2]])}
            assert (await transfer(0, retry, tp_size=1)).err_reqs == ["b"]
            worker._send_blocks.assert_called_once()
            assert not other.sending and not other.sent
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        while first.sending:
            await asyncio.sleep(0)
        assert (await transfer(0, retry, tp_size=1)).ok_reqs == ["b"]
        assert not worker._active_destinations

    asyncio.run(asyncio.wait_for(run(), timeout=6))


def test_destination_conflict_is_detected_before_late_source_publishes(mooncake, sender):
    worker, first, transfer = sender
    worker._step5_aux = None
    other = mooncake.SendBlockMeta("p-z", "z", [[3]], asyncio.Event())
    other.ready.set()
    worker.reqs_need_send["z"] = other

    async def run():
        result = await transfer(0, {
            "early": ("x", [[2]]), "late": ("y", [[2]]), "safe": ("z", [[1]]),
        }, tp_size=1)
        assert set(result.err_reqs) == {"early", "late"}
        assert result.ok_reqs == ["safe"]
        worker._send_blocks.assert_called_once_with("127.0.0.1:1234", [1048], [2016], [16])
        assert not first.waiters and not first.sent
        assert "y" not in worker.reqs_need_send
        assert await worker.fetch_finished_sending_reqs() == {"p-z"}

    asyncio.run(asyncio.wait_for(run(), timeout=5))


@pytest.mark.parametrize("collision", ["distinct_sources", "within_request"])
def test_conflicting_destination_pages_never_reach_dma(mooncake, sender, collision):
    worker, first, transfer = sender
    worker._step5_aux = None
    second = mooncake.SendBlockMeta("p-y", "y", [[3]], asyncio.Event())
    second.ready.set()
    worker.reqs_need_send["y"] = second
    if collision == "distinct_sources":
        requests = {"a": ("x", [[2]]), "b": ("y", [[2]])}
    else:
        first.local_block_ids = [[1, 3]]
        requests = {"a": ("x", [[2, 2]])}

    async def run():
        response = await transfer(0, requests, tp_size=1)
        worker._send_blocks.assert_not_called()
        assert not response.ok_reqs
        assert not first.sent_ranks and not second.sent_ranks
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


def test_duplicate_cleanup_does_not_take_a_live_consumers_slot(sender):
    worker, _, transfer = sender

    async def run():
        requests = {"retired": ("x", []), "live": ("x", [[2]]), "retry": ("x", [[]])}
        assert (await transfer(0, requests)).ok_reqs == ["live"]
        worker._step5_aux.release.assert_not_called()
        worker._send_blocks.assert_called_once()
        releases = {"retired": ("x", []), "retry": ("x", [[]])}
        assert (await transfer(1, releases)).ok_reqs == ["retired"]
        assert worker.finished_sending_reqs == {"p"}
        worker._send_blocks.assert_called_once()

    asyncio.run(run())


def test_concurrent_same_rank_cannot_release_other_ranks_snapshot(sender):
    worker, send, transfer = sender
    started, resume = threading.Event(), threading.Event()

    def write(*args):
        if not started.is_set():
            started.set()
            assert resume.wait(5)
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        first = asyncio.create_task(transfer(0))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert not (await transfer(0)).ok_reqs
            assert (await transfer(1)).ok_reqs == ["d"]
            send.expire_time = 0
            assert not await worker.fetch_finished_sending_reqs()
            worker._step5_aux.release.assert_not_called()
        finally:
            resume.set()
            await first
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        worker._step5_aux.release.assert_called_once_with("x", worker._step5_aux.pin_source.return_value)

    asyncio.run(run())


def test_early_query_cleanup_preserves_other_waiters_and_producer(mooncake, sender):
    worker, _, transfer = sender
    requests = {"d": ("early", [[1]])}

    async def run():
        first = asyncio.create_task(transfer(0, requests))
        second = asyncio.create_task(transfer(1, requests))
        await asyncio.sleep(0)
        early = worker.reqs_need_send["early"]
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert worker.reqs_need_send["early"] is early
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["producer"] = ("early", [])
        await worker.record_send_reqs(meta)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        assert worker.reqs_need_send["early"] is early
        meta.reqs_to_send["producer"] = ("early", [[1]])
        await worker.record_send_reqs(meta)
        for rank in (0, 1):
            assert (await transfer(rank, requests)).ok_reqs == ["d"]
        assert worker.finished_sending_reqs == {"producer"}

    asyncio.run(run())


def test_random_block_transfer_uses_stride_and_payload(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local_regions = mooncake._expand_transfer_regions(
        base_addrs=[1000],
        block_lens=[32],
        kv_block_lens=[8],
        layer_names=["model.layers.0.self_attn"],
        layer_indices=[0],
        group_indices=[0],
        is_kv_layout_blocks_first=True,
    )
    remote_regions = mooncake._expand_transfer_regions(
        base_addrs=[2000],
        block_lens=[40],
        kv_block_lens=[8],
        layer_names=["model.layers.0.self_attn"],
        layer_indices=[0],
        group_indices=[0],
        is_kv_layout_blocks_first=True,
    )
    send_meta = mooncake.SendBlockMeta(
        p_req_id="p",
        transfer_id="x",
        local_block_ids=[[2, 0, 1]],
        ready=asyncio.Event(),
    )
    metadata = _metadata(
        mooncake,
        req_blocks={"d": ("x", [[1, 2, 0]])},
    )
    src, dst, lengths, errors, message = asyncio.run(
        worker._build_transfer_params(
            [("d", send_meta)], metadata, local_regions, remote_regions
        )
    )
    assert errors == [] and message is None
    assert lengths == [8] * 6
    assert src == [1064, 1000, 1032, 1072, 1008, 1040]
    assert dst == [2040, 2080, 2000, 2048, 2088, 2008]


@pytest.mark.parametrize(
    ("local_blocks", "remote_blocks", "message"),
    [
        ([[0]], [[0], [1]], "KV group count mismatch"),
        ([[0]], [[0, 1]], "P num blocks less than D"),
        ([[-1]], [[0]], "Mooncake producer block ID -1 is negative"),
        ([[0]], [[-1]], "Mooncake consumer block ID -1 is negative"),
    ],
)
def test_transfer_planning_rejects_incompatible_block_tables(
    mooncake, local_blocks, remote_blocks, message
):
    worker = _worker(mooncake, blocks_first=True)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local, remote = _single_group_regions(mooncake)
    send_meta = mooncake.SendBlockMeta(
        p_req_id="p",
        transfer_id="x",
        local_block_ids=local_blocks,
        ready=asyncio.Event(),
    )
    metadata = _metadata(mooncake, req_blocks={"d": ("x", remote_blocks)})

    src, dst, lengths, errors, error = asyncio.run(
        worker._build_transfer_params([("d", send_meta)], metadata, local, remote)
    )

    assert (src, dst, lengths) == ([], [], [])
    assert errors == ["d"]
    assert error is not None and message in error


def test_failed_pull_result_is_fatal_without_marking_kv_ready(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    pull_meta = mooncake.PullReqMeta(
        d_req_id="d",
        transfer_id="x",
        local_block_ids=[[0]],
        remote_engine_id="engine",
        remote_bootstrap_addr="bootstrap",
        pull_tasks_count=1,
    )

    worker.process_pulling_result(
        mooncake.MooncakeXferResponse(
            status=mooncake.MooncakeXferResponseStatus.ERROR,
            err_reqs=["d"],
            err_msg="transfer failed",
        ),
        {"d": pull_meta},
    )

    assert worker.finished_recving_reqs == set()
    with pytest.raises(RuntimeError, match="Mooncake KV receive failed"):
        asyncio.run(worker.fetch_finished_recving_reqs())


def test_bootstrap_failure_is_fatal_without_started_tasks(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    pull_meta = mooncake.PullReqMeta(
        d_req_id="d",
        transfer_id="x",
        local_block_ids=[[0]],
        remote_engine_id="missing",
        remote_bootstrap_addr="bootstrap",
    )

    worker._fail_pull_metas({"d": pull_meta}, "engine not found")

    assert worker.finished_recving_reqs == set()
    with pytest.raises(RuntimeError, match="Mooncake KV receive failed"):
        asyncio.run(worker.fetch_finished_recving_reqs())


def test_transfer_planning_uses_only_uncached_suffix(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local, remote = _single_group_regions(mooncake)
    send_meta = mooncake.SendBlockMeta(
        p_req_id="p",
        transfer_id="x",
        local_block_ids=[[7, 8, 9]],
        ready=asyncio.Event(),
    )
    metadata = _metadata(mooncake, req_blocks={"d": ("x", [[3, 4]])})

    src, dst, lengths, errors, error = asyncio.run(
        worker._build_transfer_params([("d", send_meta)], metadata, local, remote)
    )

    assert (src, dst, lengths) == ([1256, 1288], [2096, 2128], [8, 8])
    assert errors == [] and error is None


@pytest.mark.parametrize(
    (
        "local_tp_rank",
        "local_tp_size",
        "remote_tp_rank",
        "remote_tp_size",
        "local_payload",
        "remote_payload",
        "expected_src",
        "expected_dst",
    ),
    [
        (0, 2, 0, 4, 8, 4, [1000, 1008], [2000, 2004]),
        (0, 2, 1, 4, 8, 4, [1004, 1012], [2000, 2004]),
        (0, 4, 0, 2, 4, 8, [1000, 1004], [2000, 2008]),
        (1, 4, 0, 2, 4, 8, [1000, 1004], [2004, 2012]),
    ],
)
def test_cutlass_asymmetric_tp_uses_hnd_head_slice_transfer_plan(
    mooncake,
    local_tp_rank,
    local_tp_size,
    remote_tp_rank,
    remote_tp_size,
    local_payload,
    remote_payload,
    expected_src,
    expected_dst,
):
    """Cover asymmetric TP planning only for the CUTLASS/HND contract."""
    worker = _worker(
        mooncake, blocks_first=True, tp_rank=local_tp_rank, tp_size=local_tp_size,
    )
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local = mooncake._expand_transfer_regions(
        base_addrs=[1000],
        block_lens=[32],
        kv_block_lens=[local_payload],
        layer_names=["model.layers.0.self_attn"],
        layer_indices=[0],
        group_indices=[0],
        is_kv_layout_blocks_first=True,
    )
    remote = mooncake._expand_transfer_regions(
        base_addrs=[2000],
        block_lens=[32],
        kv_block_lens=[remote_payload],
        layer_names=["model.layers.0.self_attn"],
        layer_indices=[0],
        group_indices=[0],
        is_kv_layout_blocks_first=True,
    )
    send_meta = mooncake.SendBlockMeta(
        p_req_id="p", transfer_id="x", local_block_ids=[[0]], ready=asyncio.Event()
    )
    metadata = _metadata(
        mooncake,
        remote_tp_rank=remote_tp_rank,
        remote_tp_size=remote_tp_size,
        req_blocks={"d": ("x", [[0]])},
    )
    src, dst, lengths, errors, message = asyncio.run(
        worker._build_transfer_params([("d", send_meta)], metadata, local, remote)
    )
    assert errors == [] and message is None
    assert src == expected_src
    assert dst == expected_dst
    assert lengths == [min(local_payload, remote_payload)] * 2


def test_contiguous_dense_blocks_can_coalesce(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local = [
        mooncake.TransferRegion("model.layers.0.self_attn", 0, 100, 8, 8, 0)
    ]
    remote = [
        mooncake.TransferRegion("model.layers.0.self_attn", 0, 200, 8, 8, 0)
    ]
    send_meta = mooncake.SendBlockMeta(
        p_req_id="p",
        transfer_id="x",
        local_block_ids=[[1, 2, 3]],
        ready=asyncio.Event(),
    )
    metadata = _metadata(
        mooncake,
        req_blocks={"d": ("x", [[5, 6, 7]])},
    )
    src, dst, lengths, errors, message = asyncio.run(
        worker._build_transfer_params([("d", send_meta)], metadata, local, remote)
    )
    assert (src, dst, lengths) == ([108], [240], [24])
    assert errors == [] and message is None


@pytest.mark.parametrize(
    ("tp_rank", "pp_rank", "local_only", "dp_local", "dp_index", "expected"),
    [
        (1, 0, True, 0, 0, False),
        (0, 1, True, 0, 0, False),
        (0, 0, True, 0, 3, True),
        (0, 0, True, 1, 0, False),
        (0, 0, False, 0, 0, True),
        (0, 0, False, 0, 1, False),
    ],
)
def test_bootstrap_launch_is_owned_by_designated_tp_pp_dp_rank(
    mooncake,
    monkeypatch,
    tp_rank,
    pp_rank,
    local_only,
    dp_local,
    dp_index,
    expected,
):
    monkeypatch.setattr(mooncake, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(
        mooncake, "get_pp_group", lambda: SimpleNamespace(rank_in_group=pp_rank)
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            local_engines_only=local_only,
            data_parallel_rank_local=dp_local,
            data_parallel_index=dp_index,
        )
    )

    assert mooncake.should_launch_bootstrap_server(config) is expected


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both", None])
def test_hyv4_producer_only_pcp_launches_one_bootstrap_per_global_first_rank(
    mooncake, monkeypatch, role,
):
    from vllm.distributed import parallel_state

    # GroupCoordinator.rank is global; each PCP group is strided across TP.
    group = object.__new__(parallel_state.GroupCoordinator)
    monkeypatch.setattr(parallel_state, "_PCP", group)
    monkeypatch.setattr(mooncake, "get_tensor_model_parallel_rank", lambda: group.rank % 2)
    monkeypatch.setattr(mooncake, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=4, local_engines_only=False,
            data_parallel_index=0,
        ),
    )
    owners = []
    for global_rank in range(8):
        group.rank = global_rank
        group.ranks = [0, 2, 4, 6] if global_rank % 2 == 0 else [1, 3, 5, 7]
        group.rank_in_group = global_rank // 2
        if mooncake.should_launch_bootstrap_server(config):
            owners.append(global_rank)
    assert owners == ([0] if role == "kv_producer" else [])


@pytest.mark.parametrize("role,expected", [
    ("kv_producer", True), ("kv_both", True), ("kv_consumer", False), (None, False),
])
def test_mooncake_pp1_bootstrap_preserves_sending_roles(mooncake, monkeypatch, role, expected):
    monkeypatch.setattr(mooncake, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mooncake, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, local_engines_only=False,
            data_parallel_index=0,
        ),
    )
    assert mooncake.should_launch_bootstrap_server(config) is expected


@pytest.mark.parametrize(
    ("local_only", "nodes", "expected_host"),
    [
        (True, 1, "127.0.0.1"),
        (False, 2, "model-master"),
        (False, 1, "dp-master"),
    ],
)
def test_bootstrap_address_follows_engine_topology(
    mooncake, monkeypatch, local_only, nodes, expected_host
):
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_BOOTSTRAP_PORT", 9876)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            local_engines_only=local_only,
            nnodes_within_dp=nodes,
            master_addr="model-master",
            data_parallel_master_ip="dp-master",
        )
    )

    assert mooncake.get_mooncake_bootstrap_addr(config) == (expected_host, 9876)


@pytest.fixture
def receiver(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker.is_kv_producer = False
    worker.hostname, worker.rpc_port = "localhost", 1234
    worker.kv_caches_base_addr = worker.block_len_per_layer = []
    worker.kv_block_len_per_layer = worker.num_blocks_per_layer = []
    worker.registered_layer_names = worker.registered_layer_indices = []
    worker.registered_group_indices = []
    worker.async_zmq_ctx = worker.xfer_stats = Mock()
    worker._encoder = msgspec.msgpack.Encoder()
    worker._xfer_resp_decoder = msgspec.msgpack.Decoder(mooncake.MooncakeXferResponse)
    return worker


@pytest.mark.parametrize("stage", ["readiness", "bootstrap", "topology", "encoding"])
def test_receive_setup_failure_reaches_worker_poll(mooncake, receiver, stage):
    worker = receiver
    worker._remote_agents = {
        ("engine", "bootstrap"): mooncake.HCUEngineEntry("engine", {0: {0: "addr"}})
    }
    worker._pending_bootstrap_queries = {}
    worker.transfer_topo.handshake_target_ranks = lambda size: [0]
    worker.receiver_loop = asyncio.new_event_loop()
    pull = mooncake.PullReqMeta("d", "transfer", [[0]], "engine", "bootstrap", producer_tp_size=2)
    if stage == "readiness":
        event = Mock()
        event.synchronize.side_effect = RuntimeError("readiness failed")
        worker._step5_aux = SimpleNamespace(prepare_pulls=lambda pulls: event)
    elif stage == "bootstrap":
        worker._remote_agents.clear()

        async def bootstrap(addr):
            raise ValueError("bootstrap failed")

        worker._connect_to_prefiller_bootstrap = bootstrap
    elif stage == "topology":
        worker._remote_agents["engine", "bootstrap"].worker_addr[0] = {}
    else:
        worker._encoder = Mock()
        worker._encoder.encode.side_effect = ValueError("encoding failed")

    async def drain():
        await asyncio.sleep(0)
        while pending := asyncio.all_tasks() - {asyncio.current_task()}:
            await asyncio.gather(*pending, return_exceptions=True)

    try:
        worker.start_load_kv(SimpleNamespace(reqs_to_recv={"engine": {"d": pull}}))
        worker.receiver_loop.run_until_complete(drain())
        with pytest.raises(RuntimeError, match=stage):
            worker.receiver_loop.run_until_complete(worker.fetch_finished_recving_reqs())
        assert not worker.finished_recving_reqs
    finally:
        worker.receiver_loop.close()


@pytest.mark.parametrize("last_ids", [["b"], ["a", "b"], ["b", "b"], [], ["unknown"]])
def test_receive_counts_each_producer_once_per_request(mooncake, receiver, monkeypatch, last_ids):
    worker = receiver
    status = mooncake.MooncakeXferResponseStatus
    replies = iter([
        mooncake.MooncakeXferResponse(status.CONTINUE, ok_reqs=["a"]),
        mooncake.MooncakeXferResponse(status.FINISH, ok_reqs=last_ids),
    ])

    class Socket:
        def setsockopt(self, *args):
            pass

        async def send(self, data):
            pass

        async def recv(self):
            return msgspec.msgpack.encode(next(replies))

    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(Socket()))
    pulls = {
        key: mooncake.PullReqMeta(key, key, [[0]], "engine", "addr", producer_tp_size=2, pull_tasks_count=2)
        for key in ("a", "b")
    }
    # The producer may have already retired the release-only notification.
    pulls["aborted"] = mooncake.PullReqMeta("aborted", "z", [[]], "engine", "addr", producer_tp_size=2)
    asyncio.run(worker.receive_kv_from_single_worker("addr", pulls))
    assert not worker.finished_recving_reqs
    assert pulls["a"].pull_tasks_count == 1
    if last_ids == ["b"]:
        assert pulls["b"].pull_tasks_count == 1
        assert worker._kv_load_error is None
        worker.process_pulling_result(
            mooncake.MooncakeXferResponse(status.FINISH, ok_reqs=["a", "b"]), pulls
        )
        assert asyncio.run(worker.fetch_finished_recving_reqs()) == {"a", "b"}
    else:
        assert pulls["b"].pull_tasks_count == 2
        with pytest.raises(RuntimeError, match="acknowledg"):
            asyncio.run(worker.fetch_finished_recving_reqs())


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("retirement", ["abort", "expiry", "unknown"])
def test_throttled_cancel_after_producer_retirement(
    mooncake, sender, receiver, monkeypatch, mixed, retirement,
):
    producer, _, _ = sender
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    active, cancelled = _pd_request(0), _pd_request(1)
    active.kv_transfer_params["transfer_id"] = "x"
    _allocate_pd(connector, active, 0, 5)
    assert connector.get_num_new_matched_tokens(cancelled, 0) == (None, False)
    cancelled.status = mooncake.RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(cancelled, ())
    pulls = connector.build_connector_meta(
        SimpleNamespace(finished_req_ids={cancelled.request_id})
    ).reqs_to_recv["remote"]
    if not mixed:
        pulls.pop(active.request_id)
    for pull in pulls.values():
        pull.pull_tasks_count = 1
        pull.producer_tp_size = 1

    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [8]
    receiver.registered_layer_names = producer.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    replies = []

    async def send(data):
        meta = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
        sock = AsyncMock()
        producer.sender_loop = asyncio.get_running_loop()
        await producer.send_kv_to_decode(b"id", sock, meta)
        replies.extend(call.args[0][1] for call in sock.send_multipart.await_args_list)

    sock = AsyncMock()
    sock.setsockopt = Mock()
    sock.send = send
    sock.recv.side_effect = lambda: replies.pop(0)
    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))

    async def run():
        tid = cancelled.kv_transfer_params["transfer_id"]
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send["retired"] = (tid, [[1]] if retirement == "expiry" else [])
        if retirement != "unknown":
            await producer.record_send_reqs(meta)
        if retirement == "expiry":
            producer.reqs_need_send[tid].expire_time = 0
            assert await producer.fetch_finished_sending_reqs() == {"retired"}
        elif retirement == "abort":
            abort = mooncake.MooncakeConnectorMetadata()
            abort.reqs_not_processed.add(tid)
            abort.aborted_req_ids.add("retired")
            await producer.record_send_reqs(abort)
        assert tid not in producer.reqs_need_send
        assert (tid in producer._retired_transfers) == (retirement != "unknown")
        await receiver.receive_kv_from_single_worker("addr", pulls)
        assert tid not in producer.reqs_need_send
        assert not replies
        assert producer._send_blocks.call_count == int(mixed)
        assert await receiver.fetch_finished_recving_reqs() == (
            {active.request_id} if mixed else set()
        )
        assert not await receiver.fetch_finished_recving_reqs()
        receiver.xfer_stats.record_failed_recv.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize(
    "last", ["legacy", "terminal", "socket", "same_message", "continue", "duplicate", "real", "missing"]
)
def test_cleanup_failure_only_affects_unconfirmed_data(mooncake, receiver, monkeypatch, last):
    status = mooncake.MooncakeXferResponseStatus
    response = mooncake.MooncakeXferResponse
    pulls = {
        "live": mooncake.PullReqMeta("live", "x", [[], [0]], "e", "addr", producer_tp_size=2, pull_tasks_count=1),
        "cleanup": mooncake.PullReqMeta("cleanup", "y", [[]], "e", "addr", producer_tp_size=2, pull_tasks_count=1),
    }
    messages = []
    if last in ("legacy", "terminal", "socket"):
        messages.append(msgspec.msgpack.encode(response(status.CONTINUE, ok_reqs=["live"])))
    if last == "socket":
        messages.append(TimeoutError("timeout"))
    elif last == "continue":
        messages.append(msgspec.msgpack.encode(response(status.CONTINUE, err_reqs=["cleanup"])))
        messages.append(msgspec.msgpack.encode(response(status.FINISH, ok_reqs=["live"])))
    elif last == "duplicate":
        messages.append(msgspec.msgpack.encode(response(status.CONTINUE, ok_reqs=["cleanup"])))
        messages.append(msgspec.msgpack.encode(response(status.FINISH, ok_reqs=["cleanup", "live"])))
    else:
        messages.append(msgspec.msgpack.encode(response(
            status.ERROR if last == "terminal" else status.FINISH,
            ok_reqs=["live"] if last == "same_message" else None,
            err_reqs=["cleanup", "live"] if last == "real" else ["cleanup"],
            err_msg="timeout",
        )))
    sock = AsyncMock()
    sock.setsockopt = Mock()
    sock.recv.side_effect = messages
    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))
    asyncio.run(receiver.receive_kv_from_single_worker("addr", pulls))
    if last in ("real", "missing"):
        assert not receiver.finished_recving_reqs
        for _ in range(2):
            with pytest.raises(RuntimeError, match="timeout" if last == "real" else "Missing"):
                asyncio.run(receiver.fetch_finished_recving_reqs())
    else:
        assert asyncio.run(receiver.fetch_finished_recving_reqs()) == {"live"}
        assert not asyncio.run(receiver.fetch_finished_recving_reqs())


@pytest.mark.parametrize("stage", ["bootstrap", "topology", "encoding"])
def test_cleanup_setup_failure_does_not_block_another_engine(mooncake, receiver, stage):
    receiver._remote_agents = {
        ("active", "addr"): mooncake.HCUEngineEntry("active", {0: {0: "addr"}, 1: {0: "addr-1"}})
    }
    if stage != "bootstrap":
        workers = {0: {}, 1: {}} if stage == "topology" else {0: {0: "bad"}, 1: {0: "bad-1"}}
        receiver._remote_agents["stale", "addr"] = mooncake.HCUEngineEntry("stale", workers)
    receiver.handle_new_engine_id = AsyncMock(side_effect=RuntimeError("bootstrap"))

    async def receive(addr, pulls):
        if addr == "bad":
            raise RuntimeError("encoding")
        receiver.process_pulling_result(
            mooncake.MooncakeXferResponse(mooncake.MooncakeXferResponseStatus.FINISH,
                                          ok_reqs=["live"]), pulls,
        )

    receiver.receive_kv_from_single_worker = receive

    async def run():
        await receiver._start_load_kv({
            "stale": {"old": mooncake.PullReqMeta("old", "x", [], "stale", "addr", producer_tp_size=2)},
            "active": {"live": mooncake.PullReqMeta("live", "y", [[0]], "active", "addr", producer_tp_size=2)},
        })
        await asyncio.sleep(0)
        assert await receiver.fetch_finished_recving_reqs() == {"live"}
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


@pytest.fixture
def bootstrap_transport(mooncake, receiver, monkeypatch):
    receiver._remote_agents = {}
    receiver._pending_bootstrap_queries = {}
    receiver.pp_size = 1
    io = SimpleNamespace(queries=[], sends=[], gate=None, topology=None, producers={})

    async def query(request):
        io.queries.append(str(request.url))
        if io.topology is not None:
            return mooncake.httpx.Response(200, json=await io.topology(len(io.queries)))
        if io.gate is not None:
            io.started.set()
            await io.gate.wait()
        if request.url.host == "stale":
            return mooncake.httpx.Response(503)
        return mooncake.httpx.Response(200, json={"0": {
            "engine_id": "remote",
            "worker_addr": {
                str(rank): {"0": f"tcp://{request.url.host}-{rank}"}
                for rank in range(receiver.tp_size)
            },
        }})

    client = mooncake.httpx.AsyncClient
    monkeypatch.setattr(mooncake.httpx, "AsyncClient", lambda **kwargs: client(
        transport=mooncake.httpx.MockTransport(query), **kwargs,
    ))

    def socket(ctx, addr, *args, **kwargs):
        sock = AsyncMock()
        sock.setsockopt = Mock()

        async def send(data):
            msg = msgspec.msgpack.decode(data, type=mooncake.MooncakeXferMetadata)
            io.sends.append((addr, msg.req_blocks))
            if io.producers:
                reply = AsyncMock()
                await io.producers[addr].send_kv_to_decode(b"id", reply, msg)
                sock.recv.side_effect = [
                    call.args[0][1] for call in reply.send_multipart.await_args_list
                ]
                if hasattr(io, "replied"):
                    io.replied.set()
                return
            sock.recv.return_value = msgspec.msgpack.encode(mooncake.MooncakeXferResponse(
                mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=list(msg.req_blocks),
            ))

        sock.send = send
        return nullcontext(sock)

    monkeypatch.setattr(mooncake, "make_zmq_socket", socket)
    return io


async def _drain_bootstrap(receiver):
    while pending := asyncio.all_tasks() - {asyncio.current_task()}:
        await asyncio.wait_for(asyncio.gather(*pending), timeout=5)
    assert not receiver._pending_bootstrap_queries


async def _load_first_batch(receiver, batch):
    await receiver._start_load_kv(batch.reqs_to_recv)
    await _drain_bootstrap(receiver)


@pytest.mark.parametrize("cleanup_first", [True, False])
@pytest.mark.parametrize("cleanup_addr,live_addr", [
    ("stale", "good"), ("good", "good"), ("good", "stale"), ("stale", "stale"),
    ("wrong", "good"),
])
def test_first_bootstrap_uses_live_request_route(
    mooncake, receiver, bootstrap_transport, cleanup_first, cleanup_addr, live_addr,
):
    """On first contact an aborted request must not choose the live KV source."""
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    old, live = _pd_request(0), _pd_request(1)
    old.kv_transfer_params["remote_bootstrap_addr"] = f"http://{cleanup_addr}"
    live.kv_transfer_params["remote_bootstrap_addr"] = f"http://{live_addr}"
    for req in ([old, live] if cleanup_first else [live, old]):
        connector.on_new_request(req)
        if req is old:
            req.status = mooncake.RequestStatus.FINISHED_ABORTED
            connector.request_finished_all_groups(req, ())
        else:
            assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
            _allocate_pd(connector, req, 1, 5)
    batch = connector.build_connector_meta(SimpleNamespace(finished_req_ids={old.request_id}))
    pulls = batch.reqs_to_recv["remote"]
    assert not any(pulls[old.request_id].local_block_ids)
    assert pulls[live.request_id].local_block_ids == [[2]]
    queries, sends = bootstrap_transport.queries, bootstrap_transport.sends

    async def run():
        await _load_first_batch(receiver, batch)
        assert sorted(queries) == sorted({f"http://{host}/query" for host in (cleanup_addr, live_addr)})
        expected = {}
        if cleanup_addr != "stale":
            expected[f"tcp://{cleanup_addr}-0"] = {old.request_id: ("xfer-0", [])}
        if live_addr != "stale":
            expected.setdefault(f"tcp://{live_addr}-0", {})[live.request_id] = ("xfer-1", [[2]])
        assert len(sends) == len(expected) and dict(sends) == expected
        if live_addr == "stale":
            assert not receiver.finished_recving_reqs
            for _ in range(2):
                with pytest.raises(RuntimeError, match="stale"):
                    await receiver.fetch_finished_recving_reqs()
        else:
            assert await receiver.fetch_finished_recving_reqs() == {live.request_id}
            assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


@pytest.mark.parametrize("original,alias,canonical", [
    ("http://node:8998", "http://NODE:8998", "http://node:8998"),
    ("http://NODE:80", "http://node", "http://node"),
    ("HTTP://NODE:80", "http://node", "http://node"),
    ("HtTpS://NODE:443/", "https://node", "https://node"),
    ("https://NODE:443/Case", "https://node/Case", "https://node/Case"),
    ("http://node/", "http://node", "http://node"),
    ("http://[2001:db8::1]:8998", "http://[2001:0db8:0000:0000:0000:0000:0000:0001]:8998",
     "http://[2001:db8::1]:8998"),
    ("https://[2001:0DB8:0:0:0:0:0:1]:443/Case/", "https://[2001:db8::1]/Case",
     "https://[2001:db8::1]/Case"),
])
def test_throttled_alias_cancel_preserves_original_pull(
    mooncake, receiver, bootstrap_transport, original, alias, canonical,
):
    io = bootstrap_transport
    producer = _producer_worker(mooncake)
    io.producers = {f"tcp://{mooncake.httpx.URL(addr).host}-0": producer
                    for addr in (original, alias, canonical)}
    receiver.tp_size = 1
    receiver.transfer_topo = _worker(mooncake, blocks_first=True, tp_size=1).transfer_topo
    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [16]
    receiver.registered_layer_names = producer.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    batch = SimpleNamespace(finished_req_ids=set())
    busy, owner, duplicate = [_pd_request(i) for i in range(3)]
    _allocate_pd(connector, busy, 0, 5)
    connector.build_connector_meta(batch)
    for req, addr in ((owner, original), (duplicate, alias)):
        req.kv_transfer_params.update(transfer_id="same", remote_bootstrap_addr=addr)
        connector.on_new_request(req)
        assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    duplicate.status = mooncake.RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(duplicate, ())

    async def run():
        producer.sender_loop = asyncio.get_running_loop()
        publish = mooncake.MooncakeConnectorMetadata()
        publish.reqs_to_send["p"] = ("same", [[1]])
        await producer.record_send_reqs(publish)
        await _load_first_batch(receiver, connector.build_connector_meta(batch))
        assert not io.sends
        assert "same" in producer.reqs_need_send
        connector.update_connector_output(mooncake.KVConnectorOutput(
            finished_recving={busy.request_id},
            kv_connector_worker_meta=mooncake.Step5ImportReleases(
                {busy.request_id: {(0, 0), (0, 1)}}
            ),
        ))
        assert connector.get_num_new_matched_tokens(owner, 0) == (5, True)
        _allocate_pd(connector, owner, 1, 5)
        await _load_first_batch(receiver, connector.build_connector_meta(batch))
        assert io.queries == [canonical + "/query"]
        assert ("remote", canonical) in receiver._remote_agents
        assert await receiver.fetch_finished_recving_reqs() == {owner.request_id}
        assert not await receiver.fetch_finished_recving_reqs()
        producer._send_blocks.assert_called_once()
        assert await producer.fetch_finished_sending_reqs() == {"p"}

    asyncio.run(run())


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("order", ["cleanup_only", "cleanup_first", "live_first"])
def test_same_engine_cleanup_reaches_only_its_producer(
    mooncake, receiver, bootstrap_transport, warm, order,
):
    io = bootstrap_transport
    a, b = _producer_worker(mooncake), _producer_worker(mooncake)
    io.producers = {"tcp://a-0": a, "tcp://b-0": b}
    receiver.tp_size = 1
    receiver.transfer_topo = _worker(mooncake, blocks_first=True, tp_size=1).transfer_topo
    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [16]
    receiver.registered_layer_names = a.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    old, live = _pd_request(0), _pd_request(1)
    old.kv_transfer_params["remote_bootstrap_addr"] = "http://a"
    live.kv_transfer_params["remote_bootstrap_addr"] = "http://b"
    requests = [old] if order == "cleanup_only" else [old, live]
    if order == "live_first":
        requests.reverse()
    for req in requests:
        connector.on_new_request(req)
        if req is old:
            req.status = mooncake.RequestStatus.FINISHED_ABORTED
            connector.request_finished_all_groups(req, ())
        else:
            _allocate_pd(connector, req, 1, 5)
    batch = connector.build_connector_meta(SimpleNamespace(finished_req_ids={old.request_id}))

    async def publish(producer, name, tid):
        meta = mooncake.MooncakeConnectorMetadata()
        meta.reqs_to_send[name] = (tid, [[1]])
        await producer.record_send_reqs(meta)

    async def run():
        a.sender_loop = b.sender_loop = asyncio.get_running_loop()
        await publish(a, "p-a", "xfer-0")
        mixed = order != "cleanup_only"
        if mixed:
            await publish(b, "p-b", "xfer-1")
        if warm:
            for host in ("a", "b"):
                await receiver._resolve_bootstrap("remote", f"http://{host}", True)
            io.queries.clear()
        await _load_first_batch(receiver, batch)
        assert await receiver.fetch_finished_recving_reqs() == ({live.request_id} if mixed else set())
        assert not await receiver.fetch_finished_recving_reqs()
        assert await a.fetch_finished_sending_reqs() == {"p-a"}
        a._step5_aux.release.assert_called_once_with("xfer-0", None)
        a._send_blocks.assert_not_called()
        assert await b.fetch_finished_sending_reqs() == ({"p-b"} if mixed else set())
        assert b._send_blocks.call_count == int(mixed)
        assert "xfer-0" not in b._early_releases._entries
        await publish(b, "p-b-next", "xfer-0")
        assert not await b.fetch_finished_sending_reqs()
        assert b.reqs_need_send["xfer-0"].p_req_id == "p-b-next"
        assert not b.reqs_need_send["xfer-0"].sent_ranks
        addresses = ["http://a/query"] + (["http://b/query"] if mixed else [])
        assert sorted(io.queries) == ([] if warm else addresses)

    asyncio.run(run())


@pytest.mark.parametrize("warm", [False, True])
def test_delayed_cleanup_timeout_cannot_block_a_live_pull(
    mooncake, receiver, bootstrap_transport, monkeypatch, warm,
):
    io = bootstrap_transport
    connect = receiver._connect_to_prefiller_bootstrap
    batch = _live_bootstrap_batch(mooncake, ["good"])
    pulls = batch.reqs_to_recv["remote"]
    pulls["old"] = mooncake.PullReqMeta("old", "retired", [[]], "remote", "http://slow")

    async def run():
        started, finish = asyncio.Event(), asyncio.Event()

        async def delayed(addr):
            if addr == "http://slow":
                started.set()
                await finish.wait()
                raise TimeoutError("release-only deadline")
            return await connect(addr)

        if warm:
            await receiver._resolve_bootstrap("remote", "http://good", True)
        monkeypatch.setattr(receiver, "_connect_to_prefiller_bootstrap", delayed)
        await receiver._start_load_kv(batch.reqs_to_recv)
        # Await the worker's dispatch tasks. The inner HTTP task is expected
        # to raise, and the release-only wrapper must handle that exception.
        dispatch = asyncio.all_tasks() - {asyncio.current_task()}
        try:
            await asyncio.wait_for(started.wait(), timeout=3)

            async def wait_for_live():
                while not (ready := await receiver.fetch_finished_recving_reqs()):
                    await asyncio.sleep(0)
                return ready

            assert await asyncio.wait_for(wait_for_live(), timeout=3) == {"req-0"}
            assert io.sends == [("tcp://good-0", {"req-0": ("xfer-0", [[1]])})]
        finally:
            finish.set()
            await asyncio.wait_for(asyncio.gather(*dispatch), timeout=3)
        assert not receiver._pending_bootstrap_queries
        assert not await receiver.fetch_finished_recving_reqs()
        assert receiver._kv_load_error is None

    asyncio.run(run())


@pytest.mark.parametrize("cleanup_host", ["stale", "old"])
def test_cleanup_bootstrap_does_not_redirect_next_pull(
    mooncake, receiver, bootstrap_transport, cleanup_host,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    old, live = _pd_request(0), _pd_request(1)
    old.kv_transfer_params["remote_bootstrap_addr"] = f"http://{cleanup_host}"
    live.kv_transfer_params["remote_bootstrap_addr"] = "http://good"
    queries, sends = bootstrap_transport.queries, bootstrap_transport.sends

    async def run():
        connector.on_new_request(old)
        old.status = mooncake.RequestStatus.FINISHED_ABORTED
        connector.request_finished_all_groups(old, ())
        cleanup = connector.build_connector_meta(SimpleNamespace(finished_req_ids={old.request_id}))
        await _load_first_batch(receiver, cleanup)
        assert not await receiver.fetch_finished_recving_reqs()
        if cleanup_host == "stale":
            assert not sends
        else:
            assert sends == [("tcp://old-0", {old.request_id: ("xfer-0", [])})]
            sends.clear()
        connector.on_new_request(live)
        assert connector.get_num_new_matched_tokens(live, 0) == (5, True)
        _allocate_pd(connector, live, 1, 5)
        active = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        await _load_first_batch(receiver, active)
        assert await receiver.fetch_finished_recving_reqs() == {live.request_id}
        assert not await receiver.fetch_finished_recving_reqs()
        assert queries == [f"http://{cleanup_host}/query", "http://good/query"]
        assert sends == [("tcp://good-0", {live.request_id: ("xfer-1", [[2]])})]

    asyncio.run(run())


def _live_bootstrap_batch(mooncake, hosts):
    connector = _pd_scheduler(mooncake, "kv_consumer", len(hosts))
    for i, host in enumerate(hosts):
        req = _pd_request(i)
        req.kv_transfer_params["remote_bootstrap_addr"] = f"http://{host}"
        connector.on_new_request(req)
        assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
        _allocate_pd(connector, req, i, 5)
    return connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))


def test_http_aliases_share_one_live_batch_and_cache(mooncake, receiver, bootstrap_transport):
    io = bootstrap_transport
    batch = _live_bootstrap_batch(mooncake, ["NODE:80", "node"])

    async def run():
        await _load_first_batch(receiver, batch)
        assert await receiver.fetch_finished_recving_reqs() == {"req-0", "req-1"}
        assert len(io.sends) == 1
        assert set(io.sends[0][1]) == {"req-0", "req-1"}
        await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["Node/"]))
        assert await receiver.fetch_finished_recving_reqs() == {"req-0"}
        assert io.queries == ["http://node/query"]
        assert list(receiver._remote_agents) == [("remote", "http://node")]

    asyncio.run(run())


@pytest.mark.parametrize("addr", [
    "node:8998", "node", "http:///node", "ftp://node:8998", "//node:8998",
    "http://node:invalid", "http://node:0", "https://node:65536",
    "http://node bad:8998", "http://node%20bad:8998", "https://a..b:8998",
    "http://.node", "http://node..", "http://node%09bad:8080",
    "http://node%00bad", "http://-bad.example", "http://bad-.example",
    "http://[fe80::1%bad name]:8998",
    "http://" + "a" * 64 + ".example",
])
@pytest.mark.parametrize("abort", [False, True])
def test_invalid_bootstrap_does_not_claim_transfer_or_enter_remote_wait(
    mooncake, receiver, bootstrap_transport, addr, abort,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    req = _pd_request(1)
    req.kv_transfer_params["remote_bootstrap_addr"] = addr
    connector.on_new_request(req)
    scheduler = connector.connector_scheduler
    assert not scheduler._transfer_owners and not scheduler._request_transfers
    assert not req.kv_transfer_params["do_remote_prefill"]
    if abort:
        req.status = mooncake.RequestStatus.FINISHED_ABORTED
        assert connector.request_finished_all_groups(req, ()) == (False, None)
    else:
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
        _allocate_pd(connector, req, 1, 0)
    batch = SimpleNamespace(finished_req_ids=set())
    assert not connector.build_connector_meta(batch).reqs_to_recv
    assert not scheduler._imports
    assert not bootstrap_transport.queries and not bootstrap_transport.sends

    valid = _pd_request(2)
    valid.kv_transfer_params.update(
        remote_bootstrap_addr="http://node:8998", transfer_id=req.kv_transfer_params["transfer_id"],
    )
    connector.on_new_request(valid)
    assert connector.get_num_new_matched_tokens(valid, 0) == (5, True)
    _allocate_pd(connector, valid, 2, 5)
    live = connector.build_connector_meta(batch)
    pulls = live.reqs_to_recv["remote"]
    assert list(pulls) == [valid.request_id]
    assert pulls[valid.request_id].transfer_id == "xfer-1"

    async def run():
        await _load_first_batch(receiver, live)
        assert bootstrap_transport.queries == ["http://node:8998/query"]
        assert await receiver.fetch_finished_recving_reqs() == {valid.request_id}
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


@pytest.mark.parametrize("address,canonical,endpoint", [
    ("HTTP://NODE:80/Case/?tenant=x&v=2#ignored",
     "http://node/Case?tenant=x&v=2", "http://node/Case/query?tenant=x&v=2"),
    ("https://NODE:443/Case%2FPart/?key=a%23b&key=c/",
     "https://node/Case%2FPart?key=a%23b&key=c/",
     "https://node/Case%2FPart/query?key=a%23b&key=c/"),
    ("http://NODE/?#", "http://node", "http://node/query"),
    ("http://node/#part", "http://node", "http://node/query"),
    ("https://[2001:DB8:0:0::1]:8443/Case/?t=3#f",
     "https://[2001:db8::1]:8443/Case?t=3", "https://[2001:db8::1]:8443/Case/query?t=3"),
    ("http://NODE_1.cluster.local./", "http://node_1.cluster.local.", "http://node_1.cluster.local./query"),
    ("http://bücher.example", "http://xn--bcher-kva.example", "http://xn--bcher-kva.example/query"),
    ("http://[fe80:0:0:0:0:0:0:1%25eth0]:8998",
     "http://[fe80::1%25eth0]:8998", "http://[fe80::1%25eth0]:8998/query"),
])
def test_bootstrap_query_suffix_precedes_query_and_ignores_fragment(
    mooncake, receiver, bootstrap_transport, address, canonical, endpoint,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 2)
    for i, route in enumerate((address, canonical)):
        req = _pd_request(i)
        req.kv_transfer_params["remote_bootstrap_addr"] = route
        connector.on_new_request(req)
        assert req.kv_transfer_params["remote_bootstrap_addr"] == canonical
        assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
        _allocate_pd(connector, req, i, 5)
    batch = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))

    async def run():
        await _load_first_batch(receiver, batch)
        assert bootstrap_transport.queries == [endpoint]
        assert list(receiver._remote_agents) == [("remote", canonical)]
        assert await receiver.fetch_finished_recving_reqs() == {"req-0", "req-1"}

    asyncio.run(run())


def test_same_engine_bootstrap_routes_each_live_pull_to_its_own_host(
    mooncake, receiver, bootstrap_transport,
):
    batch = _live_bootstrap_batch(mooncake, ["a", "b"])

    async def run():
        await _load_first_batch(receiver, batch)
        assert sorted(bootstrap_transport.queries) == ["http://a/query", "http://b/query"]
        assert sorted(bootstrap_transport.sends) == [
            ("tcp://a-0", {"req-0": ("xfer-0", [[1]])}),
            ("tcp://b-0", {"req-1": ("xfer-1", [[2]])}),
        ]
        assert await receiver.fetch_finished_recving_reqs() == {"req-0", "req-1"}
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


def test_direct_bootstrap_rejects_mixed_addresses_before_query(mooncake, receiver, bootstrap_transport):
    pulls = _live_bootstrap_batch(mooncake, ["a", "b"]).reqs_to_recv["remote"]
    with pytest.raises(ValueError, match="one producer address"):
        asyncio.run(receiver.handle_new_engine_id("remote", pulls))
    assert not bootstrap_transport.queries and not bootstrap_transport.sends
    assert not receiver._pending_bootstrap_queries


def test_shared_bootstrap_survives_initiator_cancellation(mooncake, receiver, bootstrap_transport):
    io = bootstrap_transport
    pulls = _live_bootstrap_batch(mooncake, ["good", "good"]).reqs_to_recv["remote"]

    async def run():
        io.started, io.gate = asyncio.Event(), asyncio.Event()
        first = asyncio.create_task(receiver.handle_new_engine_id(
            "remote", {"req-0": pulls["req-0"]},
        ))
        await asyncio.wait_for(io.started.wait(), timeout=5)
        second = asyncio.create_task(receiver.handle_new_engine_id(
            "remote", {"req-1": pulls["req-1"]},
        ))
        await asyncio.sleep(0)
        first.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, timeout=5)
        finally:
            io.gate.set()
        await asyncio.wait_for(second, timeout=5)
        await _drain_bootstrap(receiver)
        assert io.queries == ["http://good/query"]
        assert io.sends == [("tcp://good-0", {"req-1": ("xfer-1", [[2]])})]
        assert await receiver.fetch_finished_recving_reqs() == {"req-1"}
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


def test_same_route_is_cached_before_shared_bootstrap_task_retires(
    mooncake, receiver, bootstrap_transport, monkeypatch,
):
    pulls = _live_bootstrap_batch(mooncake, ["good", "good"]).reqs_to_recv["remote"]
    connect = receiver._connect_to_prefiller_bootstrap

    async def query(addr):
        if bootstrap_transport.queries:
            raise RuntimeError("unexpected duplicate bootstrap")
        result = await connect(addr)
        # Queue another scheduler step just before the HTTP future completes.
        # Its waiter can run after the done callback but before the first
        # shielded caller resumes and dispatches its own transfer.
        asyncio.create_task(receiver._start_load_kv({"remote": {"req-1": pulls["req-1"]}}))
        return result

    async def run():
        monkeypatch.setattr(receiver, "_connect_to_prefiller_bootstrap", query)
        await receiver._start_load_kv({"remote": {"req-0": pulls["req-0"]}})
        await _drain_bootstrap(receiver)
        assert await receiver.fetch_finished_recving_reqs() == {"req-0", "req-1"}
        assert bootstrap_transport.queries == ["http://good/query"]
        assert len(bootstrap_transport.sends) == 2

    asyncio.run(run())


@pytest.mark.parametrize("first_kind", ["cleanup", "other_engine"])
def test_live_pull_does_not_join_an_older_partial_bootstrap(
    mooncake, receiver, bootstrap_transport, first_kind,
):
    io = bootstrap_transport
    receiver.transfer_topo.handshake_target_ranks = lambda size: list(range(size))
    first_engine = "remote" if first_kind == "cleanup" else "other"
    old = mooncake.PullReqMeta("old", "x", [] if first_kind == "cleanup" else [[3]],
                              first_engine, "http://good")
    live = _live_bootstrap_batch(mooncake, ["good"])

    async def run():
        started, resume = asyncio.Event(), asyncio.Event()

        async def topology(attempt):
            # The first query saw TP0 only. The remaining workers have
            # registered by the time the live transfer starts.
            if attempt == 1:
                started.set()
                await resume.wait()
            workers = {str(i): {"0": f"tcp://tp-{i}"} for i in range(1 if attempt == 1 else 4)}
            return {
                "0": {"engine_id": "remote", "worker_addr": workers},
                "1": {"engine_id": "other", "worker_addr": {"0": {"0": "tcp://other"}}},
            }

        io.topology = topology
        older = asyncio.create_task(receiver.handle_new_engine_id(first_engine, {"old": old}))
        await asyncio.wait_for(started.wait(), timeout=5)
        try:
            await receiver._start_load_kv(live.reqs_to_recv)
            await asyncio.sleep(0)
        finally:
            resume.set()
        await older
        await _drain_bootstrap(receiver)
        expected = {"req-0"} if first_kind == "cleanup" else {"old", "req-0"}
        assert await receiver.fetch_finished_recving_reqs() == expected
        assert sorted(addr for addr, blocks in io.sends if "req-0" in blocks) == [
            f"tcp://tp-{i}" for i in range(4)
        ]
        io.sends.clear()
        await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["good"]))
        assert len(io.queries) == 2
        assert len(io.sends) == 4

    asyncio.run(run())


@pytest.mark.parametrize("tp,pp,pcp,split,visible_tp,visible_pp", [
    (4, 1, 1, False, 0, 0),  # new server hides an incomplete registration
    (4, 1, 1, False, 1, 1),
    (4, 1, 1, False, 2, 1),
    (2, 2, 1, False, 2, 1),  # complete TP but missing the final PP stage
    (2, 1, 2, False, 1, 1),  # replicated PCP registers virtual ranks 0 and 2
    (2, 1, 2, True, 2, 1),   # only the first TP's PCP shards are registered
])
def test_first_live_bootstrap_waits_for_complete_producer_topology(
    mooncake, receiver, bootstrap_transport, tp, pp, pcp, split, visible_tp, visible_pp,
):
    io = bootstrap_transport
    handshake = Mock(side_effect=lambda size: list(range(size)))
    receiver.transfer_topo.handshake_target_ranks = handshake
    ranks = list(range(tp * pcp)) if split else [i * pcp for i in range(tp)]
    expected = sorted(f"tcp://tp-{i}-pp-{j}" for i in ranks for j in range(pp))

    async def topology(attempt):
        visible = ranks[:visible_tp] if attempt == 1 else ranks
        stages = visible_pp if attempt == 1 else pp
        workers = {
            str(i): {str(j): f"tcp://tp-{i}-pp-{j}" for j in range(stages)}
            for i in visible
        }
        return {"0": dict(
            engine_id="remote", tp_size=tp, pp_size=pp, pcp_size=pcp,
            enable_dsa_cache_layer_split=split, worker_addr=workers,
        )}

    async def run():
        io.topology = topology
        for _ in range(2):
            io.sends.clear()
            await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["good"]))
            assert sorted(addr for addr, _ in io.sends) == expected
            assert await receiver.fetch_finished_recving_reqs() == {"req-0"}
            assert not await receiver.fetch_finished_recving_reqs()
            assert len(io.queries) == 2  # incomplete, complete, then cache hit
        assert [call.args[0] for call in handshake.call_args_list] == [tp, tp]

    asyncio.run(run())


@pytest.mark.parametrize("before", ["empty", "other_dp"])
@pytest.mark.parametrize("outcome", ["registered", "timeout", "cleanup"])
def test_bootstrap_before_target_dp_first_registration(
    mooncake, receiver, bootstrap_transport, monkeypatch, before, outcome,
):
    io = bootstrap_transport
    if outcome == "timeout":
        monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def topology(attempt):
        entries = {}
        if before == "other_dp":
            entries["0"] = dict(engine_id="other", tp_size=1, pp_size=1,
                                worker_addr={"0": {"0": "tcp://other"}})
        if attempt > 1 and outcome != "timeout":
            host = "cleanup" if outcome == "cleanup" and attempt == 2 else "live"
            entries["1"] = dict(engine_id="remote", tp_size=2, pp_size=1,
                                worker_addr={str(i): {"0": f"tcp://{host}-{i}"} for i in range(2)})
        return entries

    async def run():
        io.topology = topology
        if outcome == "cleanup":
            release = mooncake.PullReqMeta("old", "retired", [], "remote", "http://good")
            await receiver._start_load_kv({"remote": {"old": release}})
            await _drain_bootstrap(receiver)
            assert io.sends == [("tcp://cleanup-0", {"old": ("retired", [])})]
            assert not receiver._remote_agents and not await receiver.fetch_finished_recving_reqs()
            io.sends.clear()
        await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["good"]))
        if outcome == "timeout":
            assert not io.sends and not receiver._remote_agents
            assert not receiver.finished_recving_reqs
            for _ in range(2):
                with pytest.raises(RuntimeError, match="incomplete"):
                    await receiver.fetch_finished_recving_reqs()
        else:
            assert len(io.queries) == (3 if outcome == "cleanup" else 2)
            assert io.sends == [("tcp://live-0", {"req-0": ("xfer-0", [[1]])})]
            assert await receiver.fetch_finished_recving_reqs() == {"req-0"}
            assert not await receiver.fetch_finished_recving_reqs()
            assert set(receiver._remote_agents) == {("remote", "http://good")}

    asyncio.run(run())


def test_incomplete_live_bootstrap_timeout_never_dispatches_partial_kv(
    mooncake, receiver, bootstrap_transport, monkeypatch,
):
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.01)

    async def topology(attempt):
        return {"0": dict(engine_id="remote", tp_size=4, pp_size=1,
                          worker_addr={"0": {"0": "tcp://tp-0"}})}

    async def run():
        bootstrap_transport.topology = topology
        await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["good"]))
        assert not bootstrap_transport.sends and not receiver._remote_agents
        assert not receiver.finished_recving_reqs
        for _ in range(2):
            with pytest.raises(RuntimeError, match="incomplete"):
                await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


def test_bootstrap_server_hides_partial_dp_and_rejects_duplicate_endpoints(mooncake):
    from fastapi import HTTPException

    server = mooncake.HCUMooncakeBootstrapServer("127.0.0.1", 0, tp_size=2, pp_size=1)

    async def register(dp, tp, pp=0, addr=None):
        await server.register_worker(mooncake.HCURegisterWorkerPayload(
            engine_id=f"e{dp}", dp_rank=dp, tp_rank=tp, pp_rank=pp,
            addr=addr or f"tcp://dp-{dp}-tp-{tp}",
        ))

    async def run():
        await register(0, 0)
        await register(1, 0)
        await register(1, 1)
        for tp, pp, addr in [(2, 0, None), (1, 1, None), (1, 0, "tcp://dp-0-tp-0")]:
            with pytest.raises(HTTPException) as exc:
                await register(0, tp, pp, addr)
            assert exc.value.status_code == 400
        partial = await server.query()
        assert (partial[0].tp_size, partial[0].pp_size) == (2, 1)
        assert not partial[0].worker_addr
        assert partial[1].worker_addr == {
            0: {0: "tcp://dp-1-tp-0"}, 1: {0: "tcp://dp-1-tp-1"},
        }
        await register(0, 1)
        assert (await server.query())[0].worker_addr == {
            0: {0: "tcp://dp-0-tp-0"}, 1: {0: "tcp://dp-0-tp-1"},
        }

    asyncio.run(run())


@pytest.mark.parametrize("invalid", [
    "other", "target", "missing", "ambiguous", "empty_pp", "duplicate_endpoint",
    "missing_tp", "missing_pp", "excess_tp", "excess_pp", "zero_tp", "negative_pp",
])
def test_bootstrap_validates_only_the_requested_engine(
    mooncake, receiver, bootstrap_transport, invalid,
):
    io = bootstrap_transport

    async def topology(attempt):
        valid = {"0": {"0": "tcp://ready"}, "1": {"0": "tcp://ready-1"}}
        partial = {"1": {"0": "tcp://starting"}}
        target = {"0": {}} if invalid == "empty_pp" else valid
        target_entry = {"engine_id": "unrelated" if invalid == "missing" else "remote",
                        "worker_addr": partial if invalid == "target" else target}
        if invalid == "duplicate_endpoint":
            target_entry.update(tp_size=2, pp_size=1, worker_addr={"0": valid["0"], "1": valid["0"]})
        elif invalid == "missing_tp":
            target_entry.update(pp_size=1)
        elif invalid == "missing_pp":
            target_entry.update(tp_size=2)
        elif invalid == "excess_tp":
            target_entry.update(tp_size=1, pp_size=1)
        elif invalid == "excess_pp":
            target_entry.update(tp_size=1, pp_size=1, worker_addr={"0": {
                "0": "tcp://ready", "1": "tcp://unexpected",
            }})
        elif invalid == "zero_tp":
            target_entry.update(tp_size=0, pp_size=1)
        elif invalid == "negative_pp":
            target_entry.update(tp_size=2, pp_size=-1)
        return {
            "0": {"engine_id": "remote" if invalid == "ambiguous" else "other",
                  "worker_addr": partial if invalid == "other" else valid},
            "1": target_entry,
        }

    async def run():
        io.topology = topology
        await _load_first_batch(receiver, _live_bootstrap_batch(mooncake, ["good"]))
        if invalid == "other":
            assert await receiver.fetch_finished_recving_reqs() == {"req-0"}
            assert list(receiver._remote_agents) == [("remote", "http://good")]
        else:
            assert not io.sends and not receiver._remote_agents
            assert io.queries == ["http://good/query"]
            with pytest.raises(RuntimeError, match="receive setup failed"):
                await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


def _pd_scheduler(mooncake, role, limit, *, model="step5"):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model)),
        cache_config=SimpleNamespace(block_size=16),
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector", kv_role=role),
        scheduler_config=SimpleNamespace(
            max_num_seqs=limit, disable_hybrid_kv_cache_manager=True,
        ),
        parallel_config=SimpleNamespace(world_size=2),
    )
    connector = object.__new__(mooncake.MooncakeConnector)
    connector.connector_worker = None
    connector.connector_scheduler = mooncake.MooncakeConnectorScheduler(
        config, "local", SimpleNamespace(kv_cache_groups=[], has_mamba_layers=False)
    )
    return connector


def _pd_request(i, *, producer=False):
    return SimpleNamespace(
        request_id=f"req-{i}", prompt_token_ids=list(range(5)), num_prompt_tokens=5,
        kv_transfer_params=dict(
            transfer_id=f"xfer-{i}", remote_engine_id="remote",
            remote_bootstrap_addr="http://bootstrap", do_remote_prefill=not producer,
            do_remote_decode=producer,
        ),
    )


def _allocate_pd(connector, req, i, tokens):
    blocks = SimpleNamespace(get_unhashed_block_ids_all_groups=lambda: ([i + 1],))
    connector.update_state_after_alloc(req, blocks, tokens)


@pytest.mark.parametrize("block", [0, 2])
def test_duplicate_attention_destinations_rejected_before_dma(sender, block):
    worker, entry, transfer = sender
    worker._step5_aux = None
    conflict = {"a": ("x", [[block]]), "b": ("x", [[block]])}

    async def run():
        result = await transfer(0, conflict, tp_size=2)
        assert set(result.err_reqs or ()) == set(conflict)
        worker._send_blocks.assert_not_called()
        assert not entry.sent_ranks and not entry.sending
        # An invalid first pull must not determine the next consumer's TP.
        retry = await transfer(0, {"fresh": ("x", [[3]])}, tp_size=1)
        assert retry.ok_reqs == ["fresh"]
        assert await worker.fetch_finished_sending_reqs() == {"p"}

    asyncio.run(run())


def test_attention_page_zero_cannot_overlap_an_active_pull(sender):
    worker, entry, transfer = sender
    worker._step5_aux = None
    started, release = threading.Event(), threading.Event()

    def write(*args):
        started.set()
        assert release.wait(5)
        return 0

    worker._send_blocks.side_effect = write

    async def run():
        first = asyncio.create_task(transfer(0, {"a": ("x", [[0]])}))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert (await transfer(0, {"b": ("x", [[0]])})).err_reqs == ["b"]
            assert entry.sending == 1
            worker._send_blocks.assert_called_once()
        finally:
            release.set()
            assert (await first).ok_reqs == ["a"]
        # A successful rank still pins the original TP width.
        assert (await transfer(0, {"retry": ("x", [[2]])}, tp_size=1)).err_reqs == ["retry"]
        assert not await worker.fetch_finished_sending_reqs()
        assert (await transfer(1, {"a": ("x", [[0]])})).ok_reqs == ["a"]
        assert await worker.fetch_finished_sending_reqs() == {"p"}

    asyncio.run(run())


@pytest.mark.parametrize("overlap", [False, True])
def test_sampling_siblings_and_independent_source_share_batch(mooncake, sender, receiver, overlap):
    worker, source, transfer = sender
    worker._step5_pd = False
    worker._step5_aux = None
    other = mooncake.SendBlockMeta("p-other", "y", [[3]], asyncio.Event())
    other.ready.set()
    worker.reqs_need_send["y"] = other
    scheduler = _pd_scheduler(mooncake, "kv_consumer", 4, model="glm5")
    for key, tid, block in [("a", "x", 2), ("b", "x", 2 if overlap else 3), ("other", "y", 1)]:
        child = _pd_request(key)
        child.request_id = key
        child.kv_transfer_params["transfer_id"] = tid
        scheduler.on_new_request(child)
        assert scheduler.get_num_new_matched_tokens(child, 0) == (5, True)
        _allocate_pd(scheduler, child, block - 1, 5)
    pulls = scheduler.build_connector_meta(SimpleNamespace()).reqs_to_recv["remote"]
    assert set(pulls) == {"a", "b", "other"}

    async def run():
        response = await transfer(0, {
            k: (v.transfer_id, v.local_block_ids) for k, v in pulls.items()
        }, tp_size=1)
        assert set(response.ok_reqs) == ({"other"} if overlap else set(pulls))
        assert set(response.err_reqs or ()) == ({"a", "b"} if overlap else set())
        if not overlap:
            for pull in pulls.values():
                pull.pull_tasks_count = 1
            assert receiver.process_pulling_result(response, pulls)
            assert await receiver.fetch_finished_recving_reqs() == set(pulls)
            assert not await receiver.fetch_finished_recving_reqs()
        worker._send_blocks.assert_called_once()
        _, src, dst, _ = worker._send_blocks.call_args.args
        assert sorted(zip(src, dst)) == ([(1048, 2016)] if overlap else
                                         [(1016, 2032), (1016, 2048), (1048, 2016)])
        assert source.sent == int(not overlap) and other.sent == 1
        assert await worker.fetch_finished_sending_reqs() == (
            {"p-other"} if overlap else {"p", "p-other"})
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


@pytest.mark.parametrize("published", [False, True])
def test_non_owner_abort_preserves_producer_and_worker_poll(mooncake, sender, published):
    worker, source, transfer = sender
    worker._step5_pd = False
    worker._step5_aux = None
    if not published:
        source.ready.clear()
        source.local_block_ids = []
    scheduler = _pd_scheduler(mooncake, "kv_producer", 4, model="glm5")
    duplicate = _pd_request(1, producer=True)
    duplicate.kv_transfer_params["transfer_id"] = "x"
    duplicate.status = mooncake.RequestStatus.FINISHED_ABORTED
    scheduler.on_new_request(duplicate)
    assert scheduler.request_finished_all_groups(duplicate, ()) == (False, None)
    meta = scheduler.build_connector_meta(SimpleNamespace())
    assert meta.aborted_req_ids == {duplicate.request_id}

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        waiting = None
        if not published:
            waiting = asyncio.create_task(transfer(tp_size=1))
            await asyncio.sleep(0)
            assert source.waiters == {0: 1}
        recorded = asyncio.Event()
        record = worker.record_send_reqs

        async def observe(*args):
            try:
                await record(*args)
            finally:
                recorded.set()

        worker.record_send_reqs = observe
        worker.start_load_kv(meta)
        await asyncio.wait_for(recorded.wait(), timeout=2)
        for _ in range(2):
            assert not await worker.fetch_finished_sending_reqs()
        assert worker.reqs_need_send["x"] is source
        assert source.ready.is_set() == published
        if not published:
            assert not waiting.done() and source.waiters == {0: 1}
            publish = mooncake.MooncakeConnectorMetadata()
            publish.reqs_to_send[source.p_req_id] = ("x", [[1]])
            await worker.record_send_reqs(publish)
        result = await asyncio.wait_for(waiting or transfer(tp_size=1), timeout=2)
        assert result.ok_reqs == ["d"]
        assert await worker.fetch_finished_sending_reqs() == {"p"}
        assert not await worker.fetch_finished_sending_reqs()

    asyncio.run(run())


def test_step5_first_batch_filter_does_not_hide_another_route_or_attempt(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    for i, (host, attempt) in enumerate([("one", "a"), ("two", "a"), ("one", "b")]):
        req = _pd_request(i)
        req.kv_transfer_params.update(transfer_id="same", transfer_attempt_id=attempt,
                                      remote_bootstrap_addr=f"http://{host}")
        connector.on_new_request(req)
        assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
        _allocate_pd(connector, req, i, 5)
        batch = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        pull = batch.reqs_to_recv["remote"][req.request_id]
        assert pull.remote_bootstrap_addr == f"http://{host}"
        assert pull.transfer_id == mooncake._step5_wire_id(req.kv_transfer_params)
    assert not connector.connector_scheduler._dispatched_pulls
    assert not connector.connector_scheduler._queued_pulls


@pytest.mark.parametrize("finish", ["ack", "cancel", "preempt"])
def test_step5_transfer_id_has_one_producer_until_cleanup(mooncake, finish):
    connector = _pd_scheduler(mooncake, "kv_producer", 4)
    first, duplicate, retry = [_pd_request(i, producer=True) for i in range(3)]
    batch = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={})
    for req in (first, duplicate, retry):
        req.kv_transfer_params["transfer_id"] = "same"
        connector.on_new_request(req)
    assert connector.get_num_new_matched_tokens(first, 0) == (0, False)
    _allocate_pd(connector, first, 6, 0)
    assert connector.get_num_new_matched_tokens(duplicate, 0) == (None, False)
    duplicate.status = mooncake.RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(duplicate, ()) == (False, None)
    meta = connector.build_connector_meta(batch)
    assert not meta.reqs_not_processed
    assert meta.dsa_source_blocks == {"same": [[7]]}
    if finish == "preempt":
        meta = connector.build_connector_meta(SimpleNamespace(
            preempted_req_ids={first.request_id}, num_scheduled_tokens={},
        ))
        assert meta.dsa_preempted == {"same"}
        assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
        assert connector.get_num_new_matched_tokens(first, 0) == (0, False)
        _allocate_pd(connector, first, 7, 0)
        assert connector.build_connector_meta(batch).dsa_source_blocks == {"same": [[8]]}
    if finish == "cancel":
        first.status = mooncake.RequestStatus.FINISHED_ABORTED
        assert connector.request_finished_all_groups(first, ()) == (False, None)
        assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
        assert connector.build_connector_meta(batch).reqs_not_processed == {"same"}
    else:
        first.status = mooncake.RequestStatus.FINISHED_LENGTH_CAPPED
        block = 8 if finish == "preempt" else 7
        assert connector.request_finished_all_groups(first, ([block],)) == (True, None)
        connector.build_connector_meta(batch)
        assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
        connector.update_connector_output(mooncake.KVConnectorOutput(
            finished_sending={first.request_id},
        ))
    # An ambiguous retry can run locally, but must not publish new KV under
    # the old identity. A first-ever message from the old D may still arrive.
    assert connector.get_num_new_matched_tokens(retry, 0) == (0, False)
    _allocate_pd(connector, retry, 8, 0)
    stale = connector.build_connector_meta(batch)
    assert not stale.reqs_to_send and not stale.dsa_source_blocks
    retry.status = mooncake.RequestStatus.FINISHED_LENGTH_CAPPED
    assert connector.request_finished_all_groups(retry, ([9],)) == (False, None)
    fresh = _pd_request(3, producer=True)
    fresh.kv_transfer_params.update(transfer_id="same", transfer_attempt_id="retry")
    _allocate_pd(connector, fresh, 8, 0)
    fresh_meta = connector.build_connector_meta(batch)
    tid, _ = fresh_meta.reqs_to_send[fresh.request_id]
    assert tid != "same"
    assert fresh_meta.dsa_source_blocks == {tid: [[9]]}


def test_step5_worker_never_reopens_a_cancelled_attempt(mooncake):
    worker = _producer_worker(mooncake)
    worker._step5_pd = True

    async def run():
        cancel = mooncake.MooncakeConnectorMetadata()
        cancel.reqs_not_processed.add("retired")
        await worker.record_send_reqs(cancel)
        publication = mooncake.MooncakeConnectorMetadata()
        publication.reqs_to_send["p2"] = ("retired", [[3]])
        with pytest.raises(ValueError, match="retired"):
            await worker.record_send_reqs(publication)
        assert "retired" in worker._retired_transfers
        assert not worker.reqs_need_send

    asyncio.run(run())


@pytest.mark.parametrize("producer", [False, True])
@pytest.mark.parametrize("attempt", [None, "", " ", 1, []])
def test_invalid_step5_attempt_does_not_fall_back_to_business_id(mooncake, producer, attempt):
    connector = _pd_scheduler(mooncake, "kv_producer" if producer else "kv_consumer", 2)
    req = _pd_request(1, producer=producer)
    req.kv_transfer_params["transfer_attempt_id"] = attempt
    connector.on_new_request(req)
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    _allocate_pd(connector, req, 1, 0)
    req.status = mooncake.RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(req, ()) == (False, None)
    meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    assert not (meta.reqs_to_send or meta.reqs_to_recv or meta.reqs_not_processed)
    assert not connector.connector_scheduler._transfer_owners


def test_step5_attempts_keep_overlapping_snapshots_and_cancellation_separate(mooncake):
    producer = _pd_scheduler(mooncake, "kv_producer", 4)
    batch = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={})
    requests = []
    for i, (business, attempt) in enumerate([("a", "b:c"), ("a:b", "c"), ("a", "c")]):
        req = _pd_request(i, producer=True)
        req.kv_transfer_params.update(transfer_id=business, transfer_attempt_id=attempt)
        producer.on_new_request(req)
        _allocate_pd(producer, req, i, 0)
        assert req.kv_transfer_params["transfer_id"] == business
        requests.append(req)
    start = producer.build_connector_meta(batch)
    ids = [start.reqs_to_send[req.request_id][0] for req in requests]
    assert len(set(ids)) == 3
    assert start.dsa_source_blocks == {tid: [[i + 1]] for i, tid in enumerate(ids)}
    assert mooncake._step5_wire_id({"transfer_id": ids[0]}) is None
    requests[0].status = mooncake.RequestStatus.FINISHED_ABORTED
    producer.request_finished_all_groups(requests[0], ())
    batch.preempted_req_ids = {requests[1].request_id}
    cancelled = producer.build_connector_meta(batch)
    assert cancelled.reqs_not_processed == {ids[0]}
    assert cancelled.dsa_preempted == {ids[1]}
    assert producer.connector_scheduler._snapshots == {requests[2].request_id: ids[2]}


def test_distinct_attempts_are_safe_after_retirement_history_eviction(mooncake, sender, monkeypatch):
    worker, _, transfer = sender
    worker._step5_pd = True
    old, fresh = [
        mooncake._step5_wire_id({"transfer_id": "key", "transfer_attempt_id": attempt})
        for attempt in ("old", "fresh")
    ]
    history = worker._retired_transfers = mooncake._RetiredTransfers(capacity=1)
    history.add(old)
    history.add("unrelated")
    assert old not in history
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.02)

    async def run():
        publication = mooncake.MooncakeConnectorMetadata()
        publication.reqs_to_send["second"] = (fresh, [[3]])
        await worker.record_send_reqs(publication)
        await transfer(0, {"late-release": (old, [])})
        result = await transfer(0, {"late-data": (old, [[1]])})
        assert result.err_reqs == ["late-data"]
        assert not worker.finished_sending_reqs
        worker._step5_aux.release.assert_not_called()
        worker._send_blocks.assert_not_called()
        for rank in (0, 1):
            result = await transfer(rank, {"new": (fresh, [[2]])})
            assert result.ok_reqs == ["new"]
        assert worker.finished_sending_reqs == {"second"}
        assert worker._send_blocks.call_count == 2

    asyncio.run(run())


@pytest.mark.parametrize("retirement", ["abort", "expiry", "ready_timeout"])
@pytest.mark.parametrize("mixed", [False, True])
def test_cancelled_pull_does_not_poison_same_decode_worker(
    mooncake, receiver, bootstrap_transport, monkeypatch, mixed, retirement,
):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.step5_aux import (
        Step5AuxManager, _ImportLease,
    )

    io = bootstrap_transport
    worker = _producer_worker(mooncake)
    worker._step5_pd = receiver._step5_pd = True
    io.producers = {"tcp://bootstrap-0": worker}
    receiver.tp_size = 1
    receiver.transfer_topo = _worker(mooncake, blocks_first=True, tp_size=1).transfer_topo
    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [16]
    receiver.registered_layer_names = worker.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    receiver._step5_aux = aux = object.__new__(Step5AuxManager)
    aux._imports = {"req-0": _ImportLease()}
    reservation = Mock()
    owner = aux._imports["req-0"].owner
    aux._imports["req-0"].rows.append((SimpleNamespace(pending=reservation), 7))
    aux._released_imports = set()
    producer = _pd_scheduler(mooncake, "kv_producer", 4)
    decoder = _pd_scheduler(mooncake, "kv_consumer", 4)
    stage = object.__new__(mooncake.MooncakeConnector)
    stage.connector_worker = receiver

    def request(i, send):
        req = _pd_request(i, producer=send)
        req.kv_transfer_params["transfer_attempt_id"] = f"try-{i}"
        return req

    def batch(*done):
        return SimpleNamespace(finished_req_ids=set(done), num_scheduled_tokens={})

    def allocate(req, i):
        decoder.on_new_request(req)
        assert decoder.get_num_new_matched_tokens(req, 0) == (5, True)
        _allocate_pd(decoder, req, i, 5)

    def publish(req, block):
        req.status = mooncake.RequestStatus.FINISHED_LENGTH_CAPPED
        assert producer.request_finished_all_groups(req, ([block],)) == (True, None)

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        a, b = request(0, True), request(1, True)
        da, db = request(0, False), request(1, False)
        _allocate_pd(producer, a, 0, 0)
        if retirement == "expiry":
            publish(a, 1)
        meta = producer.build_connector_meta(batch())
        tid, _ = meta.reqs_to_send[a.request_id]
        await worker.record_send_reqs(meta)
        allocate(da, 0)
        if mixed:
            allocate(db, 1)
        io.started, io.gate = asyncio.Event(), asyncio.Event()
        pulls = decoder.build_connector_meta(batch())
        stage.bind_connector_metadata(pulls)
        await receiver._start_load_kv(pulls.reqs_to_recv)
        await asyncio.wait_for(io.started.wait(), 2)
        da.status = mooncake.RequestStatus.FINISHED_ABORTED
        decoder.request_finished_all_groups(da, ([1],))
        stage.bind_connector_metadata(decoder.build_connector_meta(batch(da.request_id)))
        assert aux._imports[da.request_id].finished
        reservation.release_reservation.assert_not_called()
        assert not aux.take_released_imports()
        if retirement == "expiry":
            worker.reqs_need_send[tid].expire_time = 0
            assert await worker.fetch_finished_sending_reqs() == {a.request_id}
        elif retirement == "ready_timeout":
            # D cancelled A after allocation. P has not yet published A.
            monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.05)
        else:
            a.status = mooncake.RequestStatus.FINISHED_ABORTED
            producer.request_finished_all_groups(a, ())
            await worker.record_send_reqs(producer.build_connector_meta(batch()))
        _allocate_pd(producer, b, 2, 0)
        publish(b, 3)
        await worker.record_send_reqs(producer.build_connector_meta(batch()))
        # The mock runs the producer on D's event loop. Wait for its reply
        # before draining D so we don't gather P's cancelled readiness waiter.
        io.replied = asyncio.Event()
        io.gate.set()
        await asyncio.wait_for(io.replied.wait(), 2)
        await _drain_bootstrap(receiver)
        if not mixed:
            allocate(db, 1)
            later = decoder.build_connector_meta(batch())
            stage.bind_connector_metadata(later)
            await _load_first_batch(receiver, later)
        worker._send_blocks.assert_called_once()
        assert worker._send_blocks.call_args.args[1:] == ([1048], [2032], [16])
        assert await worker.fetch_finished_sending_reqs() == {b.request_id}
        # Core uses A's terminal notification to free delayed blocks, and
        # only B is still waiting for remote KV and can proceed to decode.
        assert receiver.finished_recving_reqs == {db.request_id}
        reservation.release_reservation.assert_not_called()
        done = await receiver.fetch_finished_recving_reqs()
        receiver.get_finished = lambda: (None, done)
        assert stage.get_finished(set()) == (None, {da.request_id, db.request_id})
        reservation.release_reservation.assert_called_once_with(7, owner)
        assert not stage._step5_active_pulls
        assert aux.take_released_imports() == {da.request_id}
        assert not await receiver.fetch_finished_recving_reqs()
        if retirement == "ready_timeout":
            assert worker._retired_transfers.completed(tid, da.request_id)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["http", "timeout"])
@pytest.mark.parametrize("cancel", ["during", "after", "shared_live"])
def test_cancelled_bootstrap_is_local_to_the_failed_pull(
    mooncake, receiver, bootstrap_transport, failure, cancel, monkeypatch,
):
    from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.step5_aux import (
        Step5AuxManager, _ImportLease,
    )

    receiver._step5_pd = True
    receiver.tp_size = 1
    receiver.transfer_topo = _worker(mooncake, blocks_first=True, tp_size=1).transfer_topo
    stage = object.__new__(mooncake.MooncakeConnector)
    stage.connector_worker = receiver
    aux = receiver._step5_aux = object.__new__(Step5AuxManager)
    aux._released_imports = set()
    lease = _ImportLease()
    aux._imports = {"req-0": lease}
    receiver.bootstrap_tp_rank = 0
    state = SimpleNamespace(pending=Mock())
    lease.rows.append((state, 7))
    decoder = _pd_scheduler(mooncake, "kv_consumer", 4)

    def metadata(*done):
        return decoder.build_connector_meta(SimpleNamespace(finished_req_ids=set(done)))

    def cancel_request(req):
        req.status = mooncake.RequestStatus.FINISHED_ABORTED
        decoder.request_finished_all_groups(req, ([1],))
        stage.bind_connector_metadata(metadata(req.request_id))
        assert lease.finished

    async def run():
        io = bootstrap_transport
        io.started, io.gate = asyncio.Event(), asyncio.Event()
        if failure == "timeout":
            monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.2)
        a, b = _pd_request(0), _pd_request(1)
        a.kv_transfer_params.update(remote_engine_id="missing", remote_bootstrap_addr="http://stale")
        if cancel == "shared_live":
            b.kv_transfer_params.update(remote_engine_id="missing", remote_bootstrap_addr="http://stale")
        for i, req in enumerate((a, b)):
            req.kv_transfer_params["transfer_attempt_id"] = f"attempt-{i}"
            decoder.on_new_request(req)
            _allocate_pd(decoder, req, i, 5)
        batch = metadata()
        stage.bind_connector_metadata(batch)
        pull = batch.reqs_to_recv["missing"][a.request_id]
        await receiver._start_load_kv({"missing": batch.reqs_to_recv["missing"]})
        # Await the outer dispatch task only. The shared HTTP task itself
        # fails by design and its exception belongs to the dispatcher.
        dispatch = asyncio.all_tasks() - {asyncio.current_task()}
        await asyncio.wait_for(io.started.wait(), 2)
        if cancel != "after":
            cancel_request(a)
            assert pull.cancelled
        assert not await receiver.fetch_finished_recving_reqs()
        state.pending.release_reservation.assert_not_called()
        if failure == "http":
            io.gate.set()
        await asyncio.wait_for(asyncio.gather(*dispatch), 3)
        assert not receiver._pending_bootstrap_queries
        assert pull.pull_tasks_count == 0 and not io.sends
        if cancel == "shared_live":
            for _ in range(2):
                with pytest.raises(RuntimeError, match="req-1"):
                    await receiver.fetch_finished_recving_reqs()
            return
        if cancel == "after":
            with pytest.raises(RuntimeError, match="req-0"):
                await receiver.fetch_finished_recving_reqs()
            cancel_request(a)
        io.gate.set()
        await receiver._start_load_kv({"remote": batch.reqs_to_recv["remote"]})
        await _drain_bootstrap(receiver)
        assert len(io.sends) == 1 and set(io.sends[0][1]) == {b.request_id}
        assert receiver.finished_recving_reqs == {b.request_id}
        assert receiver._kv_load_error is None
        done = await receiver.fetch_finished_recving_reqs()
        receiver.get_finished = lambda: (None, done)
        assert stage.get_finished(set()) == (None, {a.request_id, b.request_id})
        state.pending.release_reservation.assert_called_once_with(7, lease.owner)
        released = stage.build_connector_worker_meta()
        assert released.ranks == {a.request_id: {(0, 0)}}
        assert stage.build_connector_worker_meta() is None
        decoder.update_connector_output(mooncake.KVConnectorOutput(kv_connector_worker_meta=released))
        # Another rank may already be writing its destination. Keep the
        # import charged until that rank sends its own terminal notification.
        assert a.request_id in decoder.connector_scheduler._imports
        decoder.update_connector_output(mooncake.KVConnectorOutput(
            kv_connector_worker_meta=mooncake.Step5ImportReleases({a.request_id: {(0, 1)}}),
        ))
        assert a.request_id not in decoder.connector_scheduler._imports
        assert not stage._step5_active_pulls
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


def test_cancelled_receive_timeout_after_send_is_not_a_bootstrap_failure(
    mooncake, receiver, monkeypatch,
):
    receiver._step5_pd = True
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "addr", producer_tp_size=2, pull_tasks_count=1)
    pull.cancelled = True
    sock = AsyncMock()
    sock.setsockopt = Mock()
    sock.recv.side_effect = TimeoutError("unconfirmed DMA")
    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))
    asyncio.run(receiver.receive_kv_from_single_worker("addr", {"d": pull}))
    sock.send.assert_awaited_once()
    with pytest.raises(RuntimeError, match="unconfirmed DMA"):
        asyncio.run(receiver.fetch_finished_recving_reqs())
    assert pull.pull_tasks_count == 1
    assert not receiver.finished_recving_reqs


@pytest.mark.parametrize("retired_first", [False, True])
def test_cancelled_pull_waits_for_every_sender(mooncake, receiver, monkeypatch, retired_first):
    receiver._step5_pd = True
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "addr", producer_tp_size=2, pull_tasks_count=2)
    pull.cancelled = True
    status = mooncake.MooncakeXferResponseStatus
    reply = mooncake.MooncakeXferResponse
    retired = reply(status.FINISH, err_reqs=["d"], retired_reqs=["d"])
    written = reply(status.FINISH, ok_reqs=["d"])
    first, last = (retired, written) if retired_first else (written, retired)
    entered, gate = asyncio.Event(), asyncio.Event()

    def socket(ctx, addr, *args, **kwargs):
        async def receive():
            if addr == "last":
                entered.set()
                await gate.wait()
            return msgspec.msgpack.encode(first if addr == "first" else last)

        sock = AsyncMock()
        sock.setsockopt = Mock()
        sock.recv = receive
        return nullcontext(sock)

    monkeypatch.setattr(mooncake, "make_zmq_socket", socket)

    async def run():
        pending = asyncio.create_task(receiver.receive_kv_from_single_worker("last", {"d": pull}))
        await asyncio.wait_for(entered.wait(), 2)
        await receiver.receive_kv_from_single_worker("first", {"d": pull})
        assert pull.pull_tasks_count == 1
        assert not await receiver.fetch_finished_recving_reqs()
        gate.set()
        await pending
        assert pull.pull_tasks_count == 0
        assert not receiver.finished_recving_reqs
        assert await receiver.fetch_finished_recving_reqs() == {"d"}
        assert not await receiver.fetch_finished_recving_reqs()

    asyncio.run(run())


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("bad", [
    "empty-frame", "empty-continue", "error-with-success", "error-with-retirement",
])
def test_invalid_trailing_reply_after_data_ack(mooncake, receiver, monkeypatch, mixed, bad):
    status, reply = mooncake.MooncakeXferResponseStatus, mooncake.MooncakeXferResponse
    pulls = {"live": mooncake.PullReqMeta(
        "live", "x", [[1]], "engine", "addr", producer_tp_size=1, pull_tasks_count=1,
    )}
    if mixed:
        pulls["cleanup"] = mooncake.PullReqMeta(
            "cleanup", "y", [], "engine", "addr", producer_tp_size=1, pull_tasks_count=1,
        )
    frames = {
        "empty-frame": b"",
        "empty-continue": msgspec.msgpack.encode(reply(status.CONTINUE)),
        "error-with-success": msgspec.msgpack.encode(reply(status.ERROR, ok_reqs=["foreign"])),
        "error-with-retirement": msgspec.msgpack.encode(reply(status.ERROR, retired_reqs=["live"])),
    }
    sock = AsyncMock()
    sock.setsockopt = Mock()
    sock.recv.side_effect = [
        msgspec.msgpack.encode(reply(status.CONTINUE, ok_reqs=list(pulls))),
        frames[bad],
    ]
    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))
    asyncio.run(receiver.receive_kv_from_single_worker("p0", pulls))
    assert all(p.pull_tasks_count == 0 for p in pulls.values())
    assert receiver.finished_recving_reqs == {"live"}
    with pytest.raises(RuntimeError, match="Mooncake KV receive failed"):
        asyncio.run(receiver.fetch_finished_recving_reqs())
    receiver.xfer_stats.record_failed_recv.assert_called_once()


@pytest.mark.parametrize("bad", ["duplicate", "duplicate_error", "unknown", "overlap", "missing", "replay", "transport"])
def test_retirement_requires_a_distinct_confirmed_reply(mooncake, receiver, monkeypatch, bad):
    receiver._step5_pd = True
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "addr", producer_tp_size=2, pull_tasks_count=2)
    pull.cancelled = True
    status = mooncake.MooncakeXferResponseStatus
    reply = mooncake.MooncakeXferResponse
    replies = []
    if bad == "replay":
        replies.append(reply(status.CONTINUE, err_reqs=["d"], retired_reqs=["d"]))
    retired = {"duplicate": ["d", "d"], "unknown": ["unknown"]}.get(bad, ["d"])
    replies.append(reply(
        status.ERROR if bad == "transport" else status.FINISH,
        ok_reqs=["d"] if bad == "overlap" else None,
        err_reqs=None if bad == "missing" else (["d", "d"] if bad == "duplicate_error" else retired),
        retired_reqs=retired,
    ))
    sock = AsyncMock()
    sock.setsockopt = Mock()
    sock.recv.side_effect = [msgspec.msgpack.encode(r) for r in replies]
    monkeypatch.setattr(mooncake, "make_zmq_socket", lambda *a, **kw: nullcontext(sock))
    asyncio.run(receiver.receive_kv_from_single_worker("addr", {"d": pull}))
    assert pull.pull_tasks_count == (1 if bad == "replay" else 2)
    with pytest.raises(RuntimeError, match="Mooncake KV receive failed"):
        asyncio.run(receiver.fetch_finished_recving_reqs())
    assert not receiver.finished_recving_reqs


def test_late_cancel_releases_retired_pull_without_hiding_missing_live_kv(mooncake, receiver):
    receiver._step5_pd = True
    pull = mooncake.PullReqMeta("d", "x", [[1]], "engine", "addr", producer_tp_size=2, pull_tasks_count=1)
    response = mooncake.MooncakeXferResponse(
        mooncake.MooncakeXferResponseStatus.FINISH, err_reqs=["d"], retired_reqs=["d"],
    )
    receiver.process_pulling_result(response, {"d": pull})
    for _ in range(2):
        with pytest.raises(RuntimeError, match="already retired"):
            asyncio.run(receiver.fetch_finished_recving_reqs())
    pull.cancelled = True
    assert asyncio.run(receiver.fetch_finished_recving_reqs()) == {"d"}
    assert not asyncio.run(receiver.fetch_finished_recving_reqs())


@pytest.mark.parametrize("cleanup", [False, True])
@pytest.mark.parametrize("reuse_business_id", [False, True])
def test_late_first_decode_message_cannot_take_replacement_kv(
    mooncake, receiver, bootstrap_transport, monkeypatch, cleanup, reuse_business_id,
):
    import copy

    io = bootstrap_transport
    worker = _producer_worker(mooncake)
    worker._step5_pd = True
    io.producers = {"tcp://bootstrap-0": worker}
    receiver.tp_size = 1
    receiver.transfer_topo = _worker(mooncake, blocks_first=True, tp_size=1).transfer_topo
    receiver.kv_caches_base_addr = [2000]
    receiver.block_len_per_layer = receiver.kv_block_len_per_layer = [16]
    receiver.registered_layer_names = worker.registered_layer_names
    receiver.registered_layer_indices = receiver.registered_group_indices = [0]
    receiver.num_blocks_per_layer = [4]
    # The cancelled producer's real consumer must still report missing KV.
    # Use an independent D for the retry, without clearing any worker error.
    other = copy.copy(receiver)
    other.finished_recving_reqs = set()
    other._remote_agents, other._pending_bootstrap_queries = {}, {}
    producer = _pd_scheduler(mooncake, "kv_producer", 4)
    batch = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={})

    def request(i, send):
        req = _pd_request(i, producer=send)
        if reuse_business_id:
            req.kv_transfer_params.update(transfer_id="shared", transfer_attempt_id=f"try-{i}")
        return req

    def pull(i, cancel):
        decoder = _pd_scheduler(mooncake, "kv_consumer", 4)
        req = request(i, False)
        decoder.on_new_request(req)
        if cancel:
            req.status = mooncake.RequestStatus.FINISHED_ABORTED
            decoder.request_finished_all_groups(req, ())
        else:
            assert decoder.get_num_new_matched_tokens(req, 0) == (5, True)
            _allocate_pd(decoder, req, i, 5)
        return decoder.build_connector_meta(batch)

    async def run():
        worker.sender_loop = asyncio.get_running_loop()
        first = request(0, True)
        _allocate_pd(producer, first, 0, 0)
        await worker.record_send_reqs(producer.build_connector_meta(batch))
        io.started, io.gate = asyncio.Event(), asyncio.Event()
        await receiver._start_load_kv(pull(0, cleanup).reqs_to_recv)
        await asyncio.wait_for(io.started.wait(), 2)
        assert not io.sends
        first.status = mooncake.RequestStatus.FINISHED_ABORTED
        producer.request_finished_all_groups(first, ())
        cancel = producer.build_connector_meta(batch)
        await worker.record_send_reqs(cancel)
        second = request(1, True)
        _allocate_pd(producer, second, 2, 0)
        second.status = mooncake.RequestStatus.FINISHED_LENGTH_CAPPED
        assert producer.request_finished_all_groups(second, ([3],)) == (True, None)
        publish = producer.build_connector_meta(batch)
        tid, _ = publish.reqs_to_send[second.request_id]
        assert publish.dsa_source_blocks == {tid: [[3]]}
        await worker.record_send_reqs(publish)
        monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0.1)
        io.gate.set()
        await _drain_bootstrap(receiver)
        worker._send_blocks.assert_not_called()
        worker._step5_aux.release.assert_not_called()
        assert not await worker.fetch_finished_sending_reqs()
        assert worker.reqs_need_send[tid].p_req_id == second.request_id
        if cleanup:
            assert not await receiver.fetch_finished_recving_reqs()
        else:
            with pytest.raises(RuntimeError):
                await receiver.fetch_finished_recving_reqs()
        await _load_first_batch(other, pull(1, False))
        assert await other.fetch_finished_recving_reqs() == {"req-1"}
        assert await worker.fetch_finished_sending_reqs() == {second.request_id}
        worker._send_blocks.assert_called_once()
        assert worker._send_blocks.call_args.args[1:] == ([1048], [2032], [16])
        worker._step5_aux.release.assert_called_once_with(tid, worker._step5_aux.pin_source.return_value)

    asyncio.run(run())


def _bind_decode_budget(connector, free, *, sliding_groups=0, drafts=3, lookahead=0,
                        threshold=0, dynamic=False):
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager, SlidingWindowManager,
    )

    # Use Core's actual per-group page calculation, including SWA skipped pages.
    groups = [object.__new__(FullAttentionManager)]
    for _ in range(sliding_groups):
        group = object.__new__(SlidingWindowManager)
        group.sliding_window = 4096
        group.extra_retained_tokens = 0
        groups.append(group)
    for group in groups:
        group.block_size = 64
        group.req_to_blocks = {}
        group.num_cached_block = {}
        group._max_admission_blocks_per_request = None
    coordinator = SimpleNamespace(single_type_managers=groups)
    coordinator.get_num_blocks_to_allocate = KVCacheCoordinator.get_num_blocks_to_allocate.__get__(
        coordinator
    )
    pool = SimpleNamespace(num_gpu_blocks=free + 1, free=free)
    pool.get_num_free_blocks = lambda: pool.free
    manager = SimpleNamespace(
        coordinator=coordinator, block_pool=pool, watermark_blocks=0,
        empty_kv_cache_blocks=SimpleNamespace(blocks=tuple([] for _ in groups)),
    )

    class Scheduler:
        pass

    scheduler = Scheduler()
    manager.allocate_slots = lambda *args, **kwargs: object()
    scheduler.kv_cache_manager = manager
    scheduler.num_spec_tokens = drafts
    scheduler.num_lookahead_tokens = lookahead
    scheduler.num_sampled_tokens_per_step = 1
    scheduler.dynamic_sd_lookup = [drafts] if dynamic else None
    scheduler.max_model_len = 140000
    scheduler.max_num_scheduled_tokens = 512
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=threshold, max_num_batched_tokens=512)
    scheduler.vllm_config = SimpleNamespace(speculative_config=None)
    scheduler.running = []
    scheduler.scheduler_reserve_full_isl = True
    scheduler._inflight_prefill_reserved_blocks = lambda: 0
    connector._bind_step5_kv_admission(scheduler)
    return scheduler


def _schedule_running_decode(mooncake, scheduler):
    active = SimpleNamespace(status=mooncake.RequestStatus.RUNNING, is_prefill_chunk=False)
    scheduler.running = [active]
    scheduler.kv_cache_manager.allocate_slots(active, 1)


def _long_pull(i, n=131072):
    req = _pd_request(i)
    req.prompt_token_ids = range(n)
    req.num_prompt_tokens = req.num_tokens = n
    return req


@pytest.mark.parametrize("swa", [0, 3])
@pytest.mark.parametrize("lookahead", [0, 3])
def test_async_admission_leaves_room_for_first_padded_mtp_step(mooncake, swa, lookahead):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    pages = 2048 + 64 * swa
    scheduler = _bind_decode_budget(connector, 2 * pages, sliding_groups=swa, lookahead=lookahead)
    pool = scheduler.kv_cache_manager.block_pool
    first, second = _long_pull(1), _long_pull(2)
    assert connector.get_num_new_matched_tokens(first, 0) == (131072, True)
    _allocate_pd(connector, first, 0, 131072)
    pool.free -= pages
    assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
    # A non-aligned candidate cannot consume the first request's headroom.
    assert connector.get_num_new_matched_tokens(_long_pull(3, 131064), 0) == (None, False)
    pool.free += 1 + swa
    assert connector.get_num_new_matched_tokens(second, 0) == (131072, True)
    assert scheduler.kv_cache_manager.block_pool.free == pages + 1 + swa


@pytest.mark.parametrize("local", [False, True])
def test_priority_waiter_cannot_block_a_ready_import(mooncake, local):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4095, drafts=0)
    first, second = _long_pull(1), _long_pull(2)
    assert connector.get_num_new_matched_tokens(first, 0) == (131072, True)
    _allocate_pd(connector, first, 0, 131072)
    connector.update_connector_output(mooncake.KVConnectorOutput(finished_recving={first.request_id}))
    scheduler.kv_cache_manager.block_pool.free = 2047
    if local:
        second.kv_transfer_params = None
    assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(first, 0) == (0, False)
    scheduler.kv_cache_manager.block_pool.free += 1
    assert connector.get_num_new_matched_tokens(second, 0) == ((0, False) if local else (131072, True))


def test_local_priority_retry_counts_chunk_lookahead(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 2049, lookahead=3)
    first = _long_pull(1, 131064)
    assert connector.get_num_new_matched_tokens(first, 0) == (131064, True)
    _allocate_pd(connector, first, 0, 131064)
    scheduler.kv_cache_manager.block_pool.free = 1
    retry = _long_pull(2, 64)
    retry.kv_transfer_params = None
    assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
    scheduler.scheduler_config.long_prefill_token_threshold = 32
    # A smaller first chunk still needs two pages to finish the last chunk.
    assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
    scheduler.kv_cache_manager.block_pool.free += 1
    assert connector.get_num_new_matched_tokens(retry, 0) == (0, False)


@pytest.mark.parametrize("full_isl", [False, True])
@pytest.mark.parametrize("swa", [0, 3])
def test_priority_retry_must_fit_final_lookahead_while_import_is_ready(mooncake, full_isl, swa):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    groups = 1 + swa
    scheduler = _bind_decode_budget(connector, 64 * groups, sliding_groups=swa, lookahead=3)
    scheduler.scheduler_reserve_full_isl = full_isl
    ready = _long_pull(1, 2049)
    assert connector.get_num_new_matched_tokens(ready, 0) == (2049, True)
    _allocate_pd(connector, ready, 0, 2049)
    connector.update_connector_output(mooncake.KVConnectorOutput(finished_recving={ready.request_id}))
    pool = scheduler.kv_cache_manager.block_pool
    pool.free = 31 * groups
    local = _long_pull(2, 1984)
    local.kv_transfer_params = None
    # 31 pages cover the prompt but the last MTP chunk needs 32. A higher
    # priority retry must yield to the import instead of being preempted in a loop.
    assert connector.get_num_new_matched_tokens(local, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(ready, 0) == (0, False)
    pool.free = 32 * groups
    assert connector.get_num_new_matched_tokens(local, 0) == (0, False)


def test_step5_mtp_single_import_too_large_uses_local_prefill(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 2048)
    req = _long_pull(1)
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    _allocate_pd(connector, req, 0, 0)
    meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    assert not any(meta.reqs_to_recv["remote"][req.request_id].local_block_ids)
    assert not connector.connector_scheduler._imports
    assert not connector.connector_scheduler._transfer_owners
    # Near the model length limit Core disables draft padding.
    scheduler.max_model_len = 131073
    assert connector.get_num_new_matched_tokens(_long_pull(2), 0) == (131072, True)


@pytest.mark.parametrize("budget,threshold,batched,slots,can_import", [
    (3, 0, 512, 0, False), (512, 3, 512, 0, False), (4, 0, 512, 0, True),
    (512, 4, 512, 0, True), (512, 0, 3, 0, False), (512, 0, 4, 0, True),
    (512, 0, 4, 1, False), (512, 0, 5, 1, True),
])
def test_mtp_import_requires_room_for_the_first_padded_step(
    mooncake, budget, threshold, batched, slots, can_import,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4096)
    scheduler.max_num_scheduled_tokens = budget
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    scheduler.scheduler_config.max_num_batched_tokens = batched
    scheduler.vllm_config.speculative_config = SimpleNamespace(max_num_new_slots_for_drafting=slots)
    req = _long_pull(1, 64)
    if not can_import:
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
        _allocate_pd(connector, req, 0, 0)
        meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        assert not any(meta.reqs_to_recv["remote"][req.request_id].local_block_ids)
        assert not connector.connector_scheduler._imports
        assert not connector.connector_scheduler._transfer_owners
    else:
        assert connector.get_num_new_matched_tokens(req, 0) == (64, True)
    # Core does not pad with dynamic speculation or at the model limit.
    scheduler.dynamic_sd_lookup = [3]
    assert connector.get_num_new_matched_tokens(_long_pull(2, 64), 0) == (64, True)
    scheduler.dynamic_sd_lookup = None
    scheduler.max_model_len = 65
    assert connector.get_num_new_matched_tokens(_long_pull(3, 64), 0) == (64, True)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("threshold,dynamic,expected", [
    (3, False, (None, False)), (4, False, (1, True)),
    (0, False, (1, True)), (3, True, (1, True)),
    (32, False, (1, True)),
])
def test_one_token_mtp_fallback_avoids_truncating_mixed_decode(
    mooncake, remote, threshold, dynamic, expected,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4096, threshold=threshold, dynamic=dynamic)
    if threshold == 0 or threshold > 3 or dynamic:
        assert not hasattr(scheduler.kv_cache_manager.allocate_slots, "__wrapped__")
    _schedule_running_decode(mooncake, scheduler)
    req = _long_pull(1, 1)
    if not remote:
        req.kv_transfer_params = None
        if expected == (1, True):
            expected = (0, False)
    assert connector.get_num_new_matched_tokens(req, 0) == expected
    if expected[0] is None:
        assert not connector.connector_scheduler._imports
        connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        scheduler.running.clear()
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
        _allocate_pd(connector, req, 0, 0)
        meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        if remote:
            assert not any(meta.reqs_to_recv["remote"][req.request_id].local_block_ids)
        else:
            assert not meta.reqs_to_recv
        assert not connector.connector_scheduler._transfer_owners


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_one_token_fallback_drains_running_decodes_without_starving(
    mooncake, remote, cancel,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4096, threshold=3)
    _schedule_running_decode(mooncake, scheduler)
    first, later = _long_pull(1, 1), _long_pull(2, 2)
    if not remote:
        first.kv_transfer_params = later.kv_transfer_params = None
    for req in (first, later):
        connector.on_new_request(req)
    # An endless stream of two-token prompts must not replace each
    # finishing decode ahead of the skipped one-token waiter.
    assert connector.get_num_new_matched_tokens(first, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(later, 0) == (None, False)
    assert not connector.connector_scheduler._imports
    if cancel:
        first.status = mooncake.RequestStatus.FINISHED_ABORTED
        connector.request_finished_all_groups(first, ())
    batch = SimpleNamespace(finished_req_ids={first.request_id} if cancel else set())
    meta = connector.build_connector_meta(batch)
    if cancel and remote:
        assert meta.reqs_to_recv["remote"][first.request_id].local_block_ids == []
    else:
        assert not meta.reqs_to_recv
    if not cancel:
        scheduler.running.clear()
        assert connector.get_num_new_matched_tokens(first, 0) == (0, False)
        _allocate_pd(connector, first, 0, 0)
    # Cancellation removes the drain even with another decode still running.
    assert connector.get_num_new_matched_tokens(later, 0) == (0, False)


def test_one_token_drain_does_not_block_an_existing_import(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4096, threshold=3)
    # Core can import at the context limit without padding any drafts.
    imported = _long_pull(0, scheduler.max_model_len - 1)
    assert connector.get_num_new_matched_tokens(imported, 0) == (imported.num_tokens, True)
    _allocate_pd(connector, imported, 0, imported.num_tokens)
    _schedule_running_decode(mooncake, scheduler)
    assert connector.get_num_new_matched_tokens(_long_pull(1, 1), 0) == (None, False)
    assert connector.get_num_new_matched_tokens(imported, 0) == (0, False)


def test_step5_admission_honors_reservations_and_releases_headroom(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    scheduler = _bind_decode_budget(connector, 4098)
    first, second = _long_pull(1), _long_pull(2, 131064)
    assert connector.get_num_new_matched_tokens(first, 0) == (131072, True)
    _allocate_pd(connector, first, 0, 131072)
    scheduler.kv_cache_manager.block_pool.free = 2050
    scheduler.running = [object()]
    scheduler.kv_cache_manager.watermark_blocks = 1
    scheduler._inflight_prefill_reserved_blocks = lambda: 1
    assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
    connector.update_connector_output(mooncake.KVConnectorOutput(
        finished_recving={first.request_id},
    ))
    assert connector.get_num_new_matched_tokens(second, 0) == (None, False)
    connector.update_connector_output(mooncake.KVConnectorOutput(
        kv_connector_worker_meta=mooncake.Step5ImportReleases(
            {first.request_id: {(0, 0), (0, 1)}}
        ),
    ))
    assert connector.get_num_new_matched_tokens(second, 0) == (131064, True)


@pytest.mark.parametrize("first,second", [
    ("http://a", "http://b"),
    ("http://node:8998", "http://node:8999"),
    ("http://node/Case", "http://node/case"),
    ("http://node", "https://node"),
    ("http://[2001:db8::1]", "http://[2001:db8::2]"),
    ("http://[2001:db8::1]:8998", "http://[2001:db8::1]:8999"),
    ("http://[2001:db8::1]/a", "http://[2001:db8::1]/A"),
    ("http://[fe80::1%25eth0]", "http://[fe80::1%25eth1]"),
])
def test_step5_transfer_ownership_is_scoped_to_the_bootstrap_address(mooncake, first, second):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    live, cancel, retry = [_pd_request(i) for i in range(3)]
    for req, addr in ((live, first), (cancel, second), (retry, second)):
        req.kv_transfer_params.update(transfer_id="same", remote_bootstrap_addr=addr)
        connector.on_new_request(req)
    _allocate_pd(connector, live, 0, 5)
    assert connector.get_num_new_matched_tokens(cancel, 0) == (5, True)
    assert connector.get_num_new_matched_tokens(retry, 0) == (None, False)
    cancel.status = mooncake.RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(cancel, ())
    meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids={cancel.request_id}))
    pulls = meta.reqs_to_recv["remote"]
    assert pulls[cancel.request_id].local_block_ids == []
    assert pulls[live.request_id].local_block_ids == [[1]]
    assert connector.get_num_new_matched_tokens(retry, 0) == (0, False)
    assert not retry.kv_transfer_params["do_remote_prefill"]
    fresh = _pd_request(4)
    fresh.kv_transfer_params.update(transfer_id="same", remote_bootstrap_addr=second,
                                    transfer_attempt_id="retry")
    assert connector.get_num_new_matched_tokens(fresh, 0) == (5, True)
    duplicate = _pd_request(3)
    duplicate.kv_transfer_params.update(live.kv_transfer_params, do_remote_prefill=True)
    assert connector.get_num_new_matched_tokens(duplicate, 0) == (None, False)


def test_step5_duplicate_decode_abort_does_not_release_live_prefill(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    live, duplicate, independent = [_pd_request(i) for i in range(3)]
    independent.kv_transfer_params["remote_engine_id"] = "other"
    for req in (live, duplicate, independent):
        req.kv_transfer_params["transfer_id"] = "same"
        connector.on_new_request(req)
    assert connector.get_num_new_matched_tokens(live, 0) == (5, True)
    _allocate_pd(connector, live, 0, 5)
    assert connector.get_num_new_matched_tokens(duplicate, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(independent, 0) == (5, True)
    duplicate.status = mooncake.RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(duplicate, ())
    meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    assert set(meta.reqs_to_recv["remote"]) == {live.request_id}


@pytest.mark.parametrize("field", ["transfer_id", "remote_engine_id", "remote_bootstrap_addr"])
@pytest.mark.parametrize("aborted", [False, True])
def test_step5_missing_pull_route_cannot_create_an_unfinishable_wait(
    mooncake, field, aborted,
):
    connector = _pd_scheduler(mooncake, "kv_consumer", 4)
    request = _pd_request(0)
    del request.kv_transfer_params[field]
    connector.on_new_request(request)
    if aborted:
        request.status = mooncake.RequestStatus.FINISHED_ABORTED
        assert connector.request_finished_all_groups(request, ()) == (False, None)
    else:
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        _allocate_pd(connector, request, 0, 0)
    assert not connector.build_connector_meta(SimpleNamespace()).reqs_to_recv


@pytest.mark.parametrize("producer", [True, False])
def test_step5_wrong_role_cannot_submit_kv_work(mooncake, producer):
    connector = _pd_scheduler(mooncake, "kv_producer" if producer else "kv_consumer", 1)
    req = _pd_request(0, producer=not producer)
    connector.on_new_request(req)
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    _allocate_pd(connector, req, 0, 0)
    req.status = mooncake.RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(req, ()) == (False, None)
    meta = connector.build_connector_meta(SimpleNamespace())
    assert not (meta.reqs_to_send or meta.reqs_to_recv or meta.reqs_not_processed)
    assert not connector.connector_scheduler._transfer_owners


@pytest.mark.parametrize("limit", [4, 64])
def test_step5_imports_delay_bursts_until_all_workers_consume(mooncake, limit):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    connector = _pd_scheduler(mooncake, "kv_consumer", limit)
    batch = SimpleNamespace(finished_req_ids=set())
    # The core can visit every waiting request without adding a running seq.
    for i in range(3 * limit + 17):
        req = _pd_request(i)
        matched = connector.get_num_new_matched_tokens(req, 0)
        if i < limit:
            assert matched == (5, True)
            _allocate_pd(connector, req, i, 5)
        else:
            assert matched == (None, False)
    assert len(connector.build_connector_meta(batch).reqs_to_recv["remote"]) == limit
    assert connector.get_num_new_matched_tokens(req, 5) == (0, False)
    connector.update_connector_output(mooncake.KVConnectorOutput(finished_recving={"req-0"}))
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)

    def released(rank):
        worker = object.__new__(mooncake.MooncakeConnector)
        worker.connector_worker = SimpleNamespace(
            _step5_pd=True, is_kv_consumer=True, pp_rank=0, bootstrap_tp_rank=rank,
            _step5_aux=SimpleNamespace(take_released_imports=lambda: {"req-0"}),
        )
        return worker.build_connector_worker_meta()

    # A repeated report from one rank cannot provide another rank's credit.
    output = mooncake.KVConnectorOutput(kv_connector_worker_meta=released(0))
    connector.update_connector_output(output)
    connector.update_connector_output(output)
    assert connector.get_num_new_matched_tokens(req, 0) == (None, False)
    results = [
        SimpleNamespace(kv_connector_output=mooncake.KVConnectorOutput(
            kv_connector_worker_meta=released(rank),
        )) for rank in (0, 1)
    ]
    aggregated = KVOutputAggregator(2).aggregate(results).kv_connector_output
    assert not aggregated.is_empty()
    connector.update_connector_output(aggregated)
    assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
    _allocate_pd(connector, req, limit, 5)
    assert connector.get_num_new_matched_tokens(_pd_request(999), 0) == (None, False)


def test_step5_preemption_keeps_import_charged_until_worker_release(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    req = _pd_request(0)
    _allocate_pd(connector, req, 0, 5)
    connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    batch = SimpleNamespace(finished_req_ids=set(), preempted_req_ids={req.request_id})
    meta = connector.build_connector_meta(batch)
    assert meta.dsa_finished == {req.request_id}
    assert not meta.cancelled_pulls
    waiting = _pd_request(1)
    assert connector.get_num_new_matched_tokens(waiting, 0) == (None, False)
    connector.update_connector_output(mooncake.KVConnectorOutput(
        kv_connector_worker_meta=mooncake.Step5ImportReleases(
            {req.request_id: {(0, 0), (0, 1)}}
        ),
    ))
    assert connector.get_num_new_matched_tokens(waiting, 0) == (5, True)


def test_step5_cancel_waits_for_dma_and_stage_without_sparse_layers(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 1)
    req = _pd_request(0)
    _allocate_pd(connector, req, 0, 5)
    connector.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
    req.status = mooncake.RequestStatus.FINISHED_ABORTED
    connector.request_finished_all_groups(req, ([1],))
    meta = connector.build_connector_meta(SimpleNamespace(finished_req_ids={"req-0"}))
    assert meta.dsa_finished == {"req-0"}
    assert meta.cancelled_pulls == {"req-0"}
    waiting = _pd_request(1)
    assert connector.get_num_new_matched_tokens(waiting, 0) == (None, False)

    for pp in (0, 1):
        stage = object.__new__(mooncake.MooncakeConnector)
        stage.connector_worker = SimpleNamespace(
            _step5_pd=True, is_kv_consumer=True, pp_rank=pp, bootstrap_tp_rank=0,
            get_finished=lambda: (None, {"req-0"}),
        )
        assert stage.build_connector_worker_meta() is None
        stage.get_finished(set())
        result = stage.build_connector_worker_meta()
        assert stage.build_connector_worker_meta() is None
        connector.update_connector_output(mooncake.KVConnectorOutput(
            kv_connector_worker_meta=result,
        ))
        assert connector.get_num_new_matched_tokens(waiting, 0) == (
            (5, True) if pp else (None, False)
        )


@pytest.mark.parametrize("limit", [4, 64])
def test_step5_snapshot_backpressure_until_send_completion_or_abort(mooncake, limit):
    connector = _pd_scheduler(mooncake, "kv_producer", limit)
    batch = SimpleNamespace(finished_req_ids=set())
    capacity = 4 * limit + 32
    for i in range(capacity):
        req = _pd_request(i, producer=True)
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
        _allocate_pd(connector, req, i, 0)
        if i < capacity - 1:
            req.status = mooncake.RequestStatus.FINISHED_LENGTH_CAPPED
            assert connector.request_finished_all_groups(req, ([i + 1],)) == (True, None)
        connector.build_connector_meta(batch)
    waiting = _pd_request(capacity, producer=True)
    assert connector.get_num_new_matched_tokens(waiting, 0) == (None, False)
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    # ACKs and safe sender timeouts both use finished_sending.
    connector.update_connector_output(mooncake.KVConnectorOutput(finished_sending={"req-0"}))
    assert connector.get_num_new_matched_tokens(waiting, 0) == (0, False)
    _allocate_pd(connector, waiting, capacity, 0)
    another = _pd_request(capacity + 1, producer=True)
    assert connector.get_num_new_matched_tokens(another, 0) == (None, False)
    req.status = mooncake.RequestStatus.FINISHED_ABORTED
    assert connector.request_finished_all_groups(req, ([capacity],)) == (False, None)
    assert connector.get_num_new_matched_tokens(another, 0) == (0, False)
    assert req.kv_transfer_params["transfer_id"] in connector.build_connector_meta(batch).reqs_not_processed


def test_non_step5_mooncake_has_no_dsa_admission_limit(mooncake):
    connector = _pd_scheduler(mooncake, "kv_consumer", 1, model="other")
    for i in range(30):
        req = _pd_request(i)
        assert connector.get_num_new_matched_tokens(req, 0) == (5, True)
        _allocate_pd(connector, req, i, 5)


def test_receive_kv_selects_matching_remote_pp_workers(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker.pp_size = 2
    worker.pp_rank = 1
    agent = mooncake.HCUEngineEntry("engine", {
        0: {0: "tp0-pp0", 1: "tp0-pp1"},
        1: {0: "tp1-pp0", 1: "tp1-pp1"},
    })
    worker.transfer_topo.handshake_target_ranks = lambda remote_tp_size: [0, 1]
    calls = []

    async def receive(worker_addr, pull_metas):
        calls.append((worker_addr, pull_metas))

    worker.receive_kv_from_single_worker = receive
    pull_meta = mooncake.PullReqMeta("request", "x", [[0]], "engine", "addr", producer_tp_size=2)
    pull_metas = {"request": pull_meta}

    async def run():
        worker.receive_kv(agent, pull_metas)
        await asyncio.sleep(0)

    asyncio.run(run())

    assert [address for address, _ in calls] == ["tp0-pp1", "tp1-pp1"]
    assert all(metadata is pull_metas for _, metadata in calls)
    assert pull_meta.pull_tasks_count == 2


def test_target_first_patch_contract_is_idempotent(
    mooncake,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delattr(
        mooncake,
        patch_mooncake_connector._MARKER,
        raising=False,
    )
    first = patch_mooncake_connector.apply_to_module(mooncake)
    second = patch_mooncake_connector.apply_to_module(mooncake)
    assert first is True
    assert second is False


def test_ttft_transfer_identity(mooncake):
    req_id = "cmpl-12345678-1234-1234-1234-123456789abc-extra"
    assert (
        mooncake.transfer_id_from_req(req_id)
        == "xfer-12345678-1234-1234-1234-123456789abc"
    )
    assert mooncake.transfer_id_from_req(req_id, {"transfer_id": "explicit"}) == (
        "explicit"
    )


@pytest.mark.parametrize("partition", ["41,37", " 41, 37 "])
def test_mooncake_custom_pp_partition_and_stage_ranges(mooncake, monkeypatch, partition):
    monkeypatch.setattr(mooncake.envs, "VLLM_PP_LAYER_PARTITION", partition)
    assert mooncake._normalize_pp_layer_partition(partition, 78, 2) == (41, 37)
    assert mooncake._get_pp_stage_layer_range(78, 0, 2) == (0, 41)
    assert mooncake._get_pp_stage_layer_range(78, 1, 2) == (41, 78)


@pytest.mark.parametrize("partition", [
    "", "41", "41,37,0", "41,,37", "41,36", "-1,79", "0,78",
    "41.0,37", "+41,37", "True,37",
])
def test_mooncake_invalid_pp_partition_is_rejected(mooncake, monkeypatch, partition):
    monkeypatch.setattr(mooncake.envs, "VLLM_PP_LAYER_PARTITION", partition)
    with pytest.raises(ValueError, match="partition"):
        mooncake._get_pp_stage_layer_range(78, 0, 2)


@pytest.mark.parametrize("layers,rank,size", [
    (0, 0, 1), (78, -1, 2), (78, 2, 2), (78, 0, 0),
    (1, 0, 2), (78, True, 2), (78.0, 0, 2),
])
def test_mooncake_invalid_pp_range_is_rejected(mooncake, monkeypatch, layers, rank, size):
    monkeypatch.setattr(mooncake.envs, "VLLM_PP_LAYER_PARTITION", None)
    with pytest.raises(ValueError, match="PP"):
        mooncake._get_pp_stage_layer_range(layers, rank, size)


def test_mooncake_default_pp_ranges_keep_upstream_distribution(mooncake, monkeypatch):
    monkeypatch.setattr(mooncake.envs, "VLLM_PP_LAYER_PARTITION", None)
    assert mooncake._get_pp_stage_layer_range(78, 0, 1) == (0, 78)
    assert [mooncake._get_pp_stage_layer_range(10, rank, 4) for rank in range(4)] == [
        (0, 2), (2, 5), (5, 8), (8, 10),
    ]


def test_mooncake_pp_registration_rejects_foreign_stage_layer(mooncake):
    worker = _worker(mooncake, blocks_first=True)
    worker._pp_layer_range = (41, 78)
    name = "model.layers.40.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    with pytest.raises(ValueError, match="stage.*41.*78"):
        worker.register_kv_caches({name: torch.zeros((2, 1, 2, 4))})
    assert worker.engine.calls == []


@pytest.mark.parametrize("local_tp,remote_tp", [(1, 1), (2, 4), (4, 2)])
@pytest.mark.parametrize("local_payload,remote_payload", [(8, 4), (4, 8)])
def test_mooncake_replicated_regions_reject_mismatched_lengths(
    mooncake, local_tp, remote_tp, local_payload, remote_payload,
):
    local, remote = _single_group_regions(
        mooncake, local_payload=local_payload, remote_payload=remote_payload,
    )
    error = mooncake._validate_asymmetric_region_lengths(
        local, remote,
        _worker(mooncake, blocks_first=False, tp_size=local_tp).transfer_topo,
        remote_tp, True,
    )
    assert error is not None and "replicated" in error


@pytest.mark.parametrize("local_tp,remote_tp,local_payload,remote_payload,replicated", [
    (1, 1, 8, 8, False), (4, 2, 4, 8, False), (2, 4, 8, 4, False),
    (1, 1, 8, 8, True), (4, 2, 8, 8, True), (2, 4, 8, 8, True),
])
def test_mooncake_valid_asymmetric_region_lengths(
    mooncake, local_tp, remote_tp, local_payload, remote_payload, replicated,
):
    local, remote = _single_group_regions(
        mooncake, local_payload=local_payload, remote_payload=remote_payload,
    )
    assert mooncake._validate_asymmetric_region_lengths(
        local, remote,
        _worker(mooncake, blocks_first=False, tp_size=local_tp).transfer_topo,
        remote_tp, replicated,
    ) is None


@pytest.mark.parametrize("role,expected", [
    ("kv_producer", True), ("kv_both", True), ("kv_consumer", False), (None, False),
])
def test_mooncake_pp1_bootstrap_preserves_sending_roles(mooncake, monkeypatch, role, expected):
    monkeypatch.setattr(mooncake, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mooncake, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0))
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role=role),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, local_engines_only=False,
            data_parallel_index=0,
        ),
    )
    assert mooncake.should_launch_bootstrap_server(config) is expected


@pytest.mark.parametrize("producer_tp,consumer_tp,use_mla", [
    (1, 2, False), (2, 1, False), (8, 1, True), (1, 8, True),
])
@pytest.mark.parametrize("padded", [False, True])
def test_v028_allocated_pages_transfer_exact_bytes(
    mooncake, producer_tp, consumer_tp, use_mla, padded,
):
    """Exercise allocator views, real topology, and transfer address planning.

    Copy planned CPU byte spans to check both K/V content, MLA replication,
    nonconsecutive block IDs, and page padding without using real RDMA.
    """
    import ctypes
    from vllm.v1.kv_cache_interface import KVCacheTensor, create_kv_cache_views
    from vllm.v1.kv_cache_layout import KVCacheLayout

    name = "model.layers.0.self_attn"
    global_heads = 1 if use_mla else 4
    content = 3 if use_mla else 5  # Unequal K/V widths catch accidental half-splits.
    expected = torch.arange(3 * global_heads * 2 * content, dtype=torch.int16).reshape(
        3, global_heads, 2, content,
    ).to(torch.float16)

    def make(rank, tp_size, producer):
        worker = _worker(mooncake, blocks_first=False, use_mla=use_mla)
        worker.tp_rank, worker.tp_size = rank, tp_size
        worker.transfer_topo = mooncake.TransferTopology(
            tp_rank=rank, tp_size=tp_size, block_size=2,
            engine_id=f"{'p' if producer else 'd'}-{rank}",
            is_mla=use_mla, is_mamba=False, total_num_kv_heads=global_heads,
            attn_backends=[],
        )
        heads = 1 if use_mla else global_heads // tp_size
        if use_mla:
            spec = mooncake.MLAAttentionSpec(
                block_size=2, num_kv_heads=heads, head_size=content,
                dtype=torch.float16, alignment=32 if padded else None,
            )
        else:
            spec = _attention_spec(
                mooncake, heads=heads, head_size=2, head_size_v=3,
                page_size_padded=(24 * heads if padded else None),
            )
        # Use v0.28's allocator view builder, including padded MLA pages.
        raw = torch.zeros(3 * spec.page_size_bytes, dtype=torch.int8)
        placement = KVCacheTensor(
            size=raw.numel(), layers=[name],
            layer_stride=raw.numel(), block_stride=spec.page_size_bytes,
        )
        cache = create_kv_cache_views(
            raw, spec, 3, KVCacheLayout.LBHNC, placement,
        )[0]
        if producer:
            cache.copy_(expected if use_mla else expected[:, rank * heads:(rank + 1) * heads])
        worker._layer_specs[name] = spec
        worker._layer_group_indices[name] = 0
        worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)])
        worker.register_kv_caches({name: cache})
        regions = worker._get_transfer_regions(
            worker.kv_caches_base_addr, worker.block_len_per_layer,
            worker.kv_block_len_per_layer, worker.registered_layer_names,
            worker.registered_layer_indices, worker.registered_group_indices,
            num_blocks_per_layer=worker.num_blocks_per_layer,
        )
        assert regions[0].num_blocks == 3
        assert len(regions) == 1
        return worker, cache, regions

    producers = [make(rank, producer_tp, True) for rank in range(producer_tp)]
    consumers = [make(rank, consumer_tp, False) for rank in range(consumer_tp)]
    for producer, _, local_regions in producers:
        for remote_rank in producer.transfer_topo.handshake_target_ranks(consumer_tp):
            consumer, _, remote_regions = consumers[remote_rank]
            assert mooncake._validate_asymmetric_region_lengths(
                local_regions, remote_regions, producer.transfer_topo, consumer_tp, use_mla,
            ) is None
            metadata = _metadata(
                mooncake, remote_tp_rank=remote_rank, remote_tp_size=consumer_tp,
                req_blocks={"d": ("x", [[1, 2]])},
                num_blocks_per_layer=consumer.num_blocks_per_layer,
            )
            send = mooncake.SendBlockMeta(
                p_req_id="p", transfer_id="x", local_block_ids=[[2, 0]],
                ready=asyncio.Event(),
            )
            src, dst, lengths, errors, message = asyncio.run(
                producer._build_transfer_params(
                    [("d", send)], metadata, local_regions, remote_regions,
                )
            )
            assert errors == [] and message is None
            for src_ptr, dst_ptr, length in zip(src, dst, lengths):
                ctypes.memmove(dst_ptr, src_ptr, length)
    for rank, (_, cache, _) in enumerate(consumers):
        heads = 1 if use_mla else global_heads // consumer_tp
        wanted = expected[[2, 0]] if use_mla else expected[[2, 0], rank * heads:(rank + 1) * heads]
        torch.testing.assert_close(cache[[1, 2]], wanted)
        assert torch.count_nonzero(cache[0]) == 0


def test_registration_rejects_token_major_multi_head_pages(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake, heads=2)
    worker._layer_group_indices[name] = 0
    # Logical [B,H,N,C], physical [B,N,H,C]. Page is dense, heads aren't.
    cache = torch.zeros((2, 2, 2, 4), dtype=torch.float16).transpose(1, 2)
    with pytest.raises(ValueError, match="canonical contiguous"):
        worker.register_kv_caches({name: cache})
    assert worker.engine.calls == []


def test_worker_rejects_dcp_before_creating_transfer_engine(mooncake, monkeypatch):
    monkeypatch.setattr(mooncake, "TransferEngine", lambda: pytest.fail("engine was created"))
    config = SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=2))
    with pytest.raises(NotImplementedError, match="decode_context_parallel_size=1"):
        mooncake.MooncakeConnectorWorker(config, "engine", None)


def test_registration_rejects_dense_transposed_page_contents(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    name = "model.layers.0.self_attn"
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    cache = torch.zeros((2, 1, 4, 2), dtype=torch.float16).transpose(2, 3)
    with pytest.raises(ValueError, match="canonical contiguous"):
        worker.register_kv_caches({name: cache})
    assert worker.engine.calls == []


def test_successful_pull_still_completes_and_error_remains_fatal(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    meta = mooncake.PullReqMeta(
        d_req_id="d", transfer_id="x", local_block_ids=[[0]],
        remote_engine_id="engine", remote_bootstrap_addr="bootstrap",
        pull_tasks_count=1,
    )
    worker.process_pulling_result(
        mooncake.MooncakeXferResponse(
            status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["d"],
        ), {"d": meta},
    )
    assert asyncio.run(worker.fetch_finished_recving_reqs()) == {"d"}
    assert asyncio.run(worker.fetch_finished_recving_reqs()) == set()
    worker._fail_pull_metas({"d": meta}, "connection lost")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="connection lost"):
            asyncio.run(worker.fetch_finished_recving_reqs())


@pytest.mark.parametrize("side", ["producer", "consumer"])
@pytest.mark.parametrize("kernel_ratio,block_id", [(1, 2), (1, 99), (2, 1)])
def test_transfer_rejects_block_ids_at_or_above_capacity(
    mooncake, side, kernel_ratio, block_id,
):
    from dataclasses import replace
    worker = _worker(mooncake, blocks_first=False)
    worker._physical_blocks_per_logical_kv_block = kernel_ratio
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object.__new__(mooncake.MLAAttentionSpec))]
    )
    local, remote = _single_group_regions(mooncake)
    local = [replace(local[0], num_blocks=2)]
    remote = [replace(remote[0], num_blocks=2)]
    send = mooncake.SendBlockMeta(
        p_req_id="p", transfer_id="x",
        local_block_ids=[[block_id if side == "producer" else 0]],
        ready=asyncio.Event(),
    )
    metadata = _metadata(mooncake, req_blocks={
        "d": ("x", [[block_id if side == "consumer" else 0]]),
    })
    src, dst, lengths, errors, message = asyncio.run(worker._build_transfer_params(
        [("d", send)], metadata, local, remote,
    ))
    assert (src, dst, lengths) == ([], [], [])
    assert errors == ["d"] and side in message and "capacity" in message


@pytest.mark.parametrize("counts", [[], [0], [-1], [True], [2, 3]])
def test_region_capacities_reject_missing_or_invalid_counts(mooncake, counts):
    with pytest.raises(ValueError, match="positive block capacity"):
        mooncake._expand_transfer_regions(
            base_addrs=[100], block_lens=[16], kv_block_lens=[8],
            layer_names=["model.layers.0.self_attn"], layer_indices=[0],
            is_kv_layout_blocks_first=False, num_blocks_per_layer=counts,
        )


def test_capacity_error_does_not_emit_partial_request_descriptors(mooncake):
    from dataclasses import replace
    worker = _worker(mooncake, blocks_first=False)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
    )
    local, remote = _single_group_regions(mooncake)
    local = [replace(local[0], num_blocks=2), replace(local[0], num_blocks=1)]
    remote = [replace(remote[0], num_blocks=2)] * 2
    send = mooncake.SendBlockMeta(
        p_req_id="p", transfer_id="x", local_block_ids=[[1]],
        ready=asyncio.Event(),
    )
    metadata = _metadata(mooncake, req_blocks={"d": ("x", [[1]])})
    src, dst, lengths, errors, message = asyncio.run(worker._build_transfer_params(
        [("d", send)], metadata, local, remote,
    ))
    assert (src, dst, lengths) == ([], [], [])
    assert errors == ["d"] and "capacity" in message


@pytest.mark.parametrize("method", ["mtp", "dspark", None])
@pytest.mark.parametrize("pp_rank,layer_index,with_spec,without_spec", [
    (0, 40, True, True), (0, 41, False, False),
    (0, 78, False, False), (0, 79, False, False),
    (1, 40, False, False), (1, 41, True, True), (1, 77, True, True),
    (1, 78, True, False), (1, 79, True, False),
])
def test_pp_registration_checks_backbone_and_local_draft_ownership(
    mooncake, method, pp_rank, layer_index, with_spec, without_spec,
):
    worker = _worker(mooncake, blocks_first=False)
    worker.pp_rank = pp_rank
    worker._pp_layer_range = [(0, 41), (41, 78)][pp_rank]
    worker.vllm_config.speculative_config = (
        SimpleNamespace(method=method) if method is not None else None
    )
    name = f"model.layers.{layer_index}.self_attn"
    # Only caches declared in this worker's KVCacheConfig can be registered.
    worker._layer_specs[name] = _attention_spec(mooncake)
    worker._layer_group_indices[name] = 0
    cache = torch.zeros((2, 1, 2, 4), dtype=torch.float16)
    owned = with_spec if method is not None else without_spec
    if not owned:
        with pytest.raises(ValueError, match="outside PP stage"):
            worker.register_kv_caches({name: cache})
        assert worker.engine.calls == []
    else:
        worker.register_kv_caches({name: cache})
        assert worker.registered_layer_names == [name]
        assert worker.registered_layer_indices == [layer_index]
        assert len(worker.engine.calls) == 1


def test_final_pp_stage_registers_backbone_and_only_declared_draft_cache(mooncake):
    worker = _worker(mooncake, blocks_first=False)
    worker.pp_rank = 1
    worker._pp_layer_range = (41, 78)
    worker.vllm_config.speculative_config = SimpleNamespace(method="mtp")
    names = [f"model.layers.{i}.self_attn" for i in (77, 78)]
    for name in names:
        worker._layer_specs[name] = _attention_spec(mooncake)
        worker._layer_group_indices[name] = 0
    cache = torch.zeros((2, 1, 2, 4), dtype=torch.float16)
    caches = dict.fromkeys(names, cache)
    caches["model.layers.79.self_attn"] = cache  # No local spec: skip this cache.
    worker.register_kv_caches(caches)
    assert worker.registered_layer_names == names
    assert worker.registered_layer_indices == [77, 78]
    assert len(worker.engine.calls) == 1


def _mamba_spec(mooncake, *, padded=False):
    spec = mooncake.MambaSpec(
        block_size=16,
        shapes=((3, 4), (2, 5)),
        dtypes=(torch.float16, torch.float32),
    )
    if padded:
        spec = mooncake.MambaSpec(
            block_size=16, shapes=spec.shapes, dtypes=spec.dtypes,
            page_size_padded=spec.page_size_bytes + 40,
        )
    return spec


def _mamba_worker(
    mooncake, name, spec, *, tp_size=1, num_blocks=4, wrapped=False, kernel_ratio=1,
    tp_rank=0,
):
    from vllm.v1.kv_cache_interface import (
        KVCacheTensor,
        UniformTypeKVCacheSpecs,
        create_kv_cache_views,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    worker = _worker(mooncake, blocks_first=False, tp_size=tp_size, tp_rank=tp_rank)
    worker._has_mamba = True
    raw = torch.zeros(num_blocks * spec.page_size_bytes, dtype=torch.int8)
    placement = KVCacheTensor(
        size=raw.numel(), layers=[name],
        layer_stride=raw.numel(), block_stride=spec.page_size_bytes,
    )
    cache = create_kv_cache_views(
        raw, spec, num_blocks, KVCacheLayout.LBHNC, placement,
    )[0]
    # Hybrid/MTP groups wrap per-layer specs; the worker unwraps per layer.
    group_spec = (
        UniformTypeKVCacheSpecs(block_size=spec.block_size, kv_cache_specs={name: spec})
        if wrapped
        else spec
    )
    worker._layer_specs[name] = spec
    worker._layer_group_indices[name] = 0
    worker._physical_blocks_per_logical_kv_block = kernel_ratio
    worker.block_size = worker.transfer_topo.block_size
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=group_spec)]
    )
    worker.register_kv_caches({name: cache})
    return worker, cache


@pytest.mark.parametrize("padded", [False, True])
def test_mamba_registration_uses_state_page_as_one_region(mooncake, padded):
    name = "model.layers.0.linear_attn"
    spec = _mamba_spec(mooncake, padded=padded)
    worker, cache = _mamba_worker(mooncake, name, spec)
    assert worker.block_len_per_layer == [spec.page_size_bytes]
    assert worker.kv_block_len_per_layer == [spec.state_content_size_bytes]
    assert worker.kv_block_len_per_layer[0] <= worker.block_len_per_layer[0]
    regions = worker._get_transfer_regions(
        worker.kv_caches_base_addr, worker.block_len_per_layer,
        worker.kv_block_len_per_layer, worker.registered_layer_names,
        worker.registered_layer_indices, worker.registered_group_indices,
        num_blocks_per_layer=worker.num_blocks_per_layer,
    )
    assert len(regions) == 1 and regions[0].num_blocks == 4


@pytest.mark.parametrize("kernel_ratio", [1, 2])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_mamba_state_pages_transfer_exact_bytes(mooncake, padded, wrapped, kernel_ratio):
    """Copy GDN state pages through the real planner, skipping null blocks.

    Enough capacity is registered that a misclassified group (state ids
    expanded as attention kernel blocks) stays in bounds and would silently
    copy the wrong pages instead of being rejected.
    """
    import ctypes

    name = "model.layers.0.linear_attn"
    num_blocks = 16
    spec = _mamba_spec(mooncake, padded=padded)
    kwargs = dict(num_blocks=num_blocks, wrapped=wrapped, kernel_ratio=kernel_ratio)
    producer, p_cache = _mamba_worker(mooncake, name, spec, **kwargs)
    consumer, d_cache = _mamba_worker(mooncake, name, spec, **kwargs)
    payload = spec.state_content_size_bytes
    p_bytes = p_cache.view(torch.int8).reshape(num_blocks, -1)
    for page in range(num_blocks):
        p_bytes[page, :payload] = page + 1
    # Bytes past the payload are page padding and must not travel.
    p_bytes[:, payload:] = 99

    def regions_of(worker):
        return worker._get_transfer_regions(
            worker.kv_caches_base_addr, worker.block_len_per_layer,
            worker.kv_block_len_per_layer, worker.registered_layer_names,
            worker.registered_layer_indices, worker.registered_group_indices,
            num_blocks_per_layer=worker.num_blocks_per_layer,
        )

    null = mooncake.NULL_BLOCK_ID
    metadata = _metadata(
        mooncake, remote_tp_rank=0, remote_tp_size=1,
        req_blocks={"d": ("x", [[null, 3]])},
        num_blocks_per_layer=consumer.num_blocks_per_layer,
    )
    send = mooncake.SendBlockMeta(
        p_req_id="p", transfer_id="x", local_block_ids=[[null, 2]],
        ready=asyncio.Event(),
    )
    src, dst, lengths, errors, message = asyncio.run(
        producer._build_transfer_params(
            [("d", send)], metadata, regions_of(producer), regions_of(consumer),
        )
    )
    assert errors == [] and message is None
    assert lengths == [payload]
    for src_ptr, dst_ptr, length in zip(src, dst, lengths):
        ctypes.memmove(dst_ptr, src_ptr, length)
    d_bytes = d_cache.view(torch.int8).reshape(num_blocks, -1)
    torch.testing.assert_close(d_bytes[3, :payload], p_bytes[2, :payload])
    assert torch.count_nonzero(d_bytes[3, payload:]) == 0
    assert all(
        torch.count_nonzero(d_bytes[i]) == 0 for i in range(num_blocks) if i != 3
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_mamba_group_block_ids_stay_in_logical_space(mooncake, wrapped):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    attn = "model.layers.1.self_attn"
    gdn = "model.layers.0.linear_attn"
    attn_spec = mooncake.FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    mamba_spec = _mamba_spec(mooncake)
    if wrapped:
        attn_spec = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={attn: attn_spec})
        mamba_spec = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={gdn: mamba_spec})
    worker = _worker(mooncake, blocks_first=False)
    worker._physical_blocks_per_logical_kv_block = 2
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=attn_spec),
            SimpleNamespace(kv_cache_spec=mamba_spec),
        ]
    )
    assert worker._logical_to_kernel_block_ids([[1, 3], [2]]) == [[2, 3, 6, 7], [2]]


def test_mamba_group_classification_rejects_mixed_wrapper(mooncake):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    attn_spec = mooncake.FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    mixed = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"a": attn_spec, "m": _mamba_spec(mooncake)}
    )
    with pytest.raises(ValueError, match="mixes Mamba"):
        mooncake._is_mamba_group_spec(mixed)


def test_mamba_guard_premise_tp_ratio_detects_heterogeneous_tp(mooncake):
    name = "model.layers.0.linear_attn"
    spec = _mamba_spec(mooncake)
    worker, _ = _mamba_worker(mooncake, name, spec, tp_size=2)
    assert worker.transfer_topo.tp_ratio(1) != 1
    assert worker.transfer_topo.tp_ratio(2) == 1


@pytest.mark.parametrize("ratio", [1, 2, 8, 17])
@pytest.mark.parametrize("ids", [[], [0], [338], [1, 2, 3]])
def test_kpool_tail_pd_preserves_state_page_ids(mooncake, ratio, ids):
    def spec(cls):
        return object.__new__(cls)

    mla = spec(mooncake.MLAAttentionSpec)
    tail = spec(mooncake.KpoolTailSpec)
    mamba = spec(mooncake.MambaSpec)
    wrapped_tail = spec(mooncake.UniformTypeKVCacheSpecs)
    object.__setattr__(wrapped_tail, "kv_cache_specs", {"tail": tail})
    worker = object.__new__(mooncake.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker._physical_blocks_per_logical_kv_block = ratio
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[
        SimpleNamespace(kv_cache_spec=s) for s in [mla, tail, mamba, wrapped_tail]
    ])
    result = worker._logical_to_kernel_block_ids([list(ids) for _ in range(4)])
    expanded = [block * ratio + j for block in ids for j in range(ratio)]
    assert result == [expanded, ids, ids, ids]


def test_pd_rejects_mixed_kernel_and_state_page_ids(mooncake):
    mixed = object.__new__(mooncake.UniformTypeKVCacheSpecs)
    object.__setattr__(mixed, "kv_cache_specs", {
        "mla": object.__new__(mooncake.MLAAttentionSpec),
        "tail": object.__new__(mooncake.KpoolTailSpec),
    })
    with pytest.raises(ValueError, match="mixes"):
        mooncake._uses_kernel_block_ids(mixed)
