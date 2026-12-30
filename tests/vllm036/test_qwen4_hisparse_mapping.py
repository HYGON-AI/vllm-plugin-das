# SPDX-License-Identifier: Apache-2.0
"""Validate decode metadata before Core copies request IDs into its workspace."""

from concurrent.futures import ThreadPoolExecutor
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader


@pytest.mark.parametrize("owner", ["core", "private", "other", "missing", "disabled"])
def test_compact_gather_is_bound_once_with_the_selected_resolver(monkeypatch, owner):
    from hcu_adapter.kernels import hisparse
    from hcu_vllm_das.attention import qwen4_hisparse as provider

    core = SimpleNamespace(hisparse_resolve_residency=Mock(), hisparse_gather_compact=Mock())
    private = SimpleNamespace()
    if owner != "missing":
        private.hisparse_gather_compact = Mock()
    private_resolve = Mock()
    selected = {"core": core.hisparse_resolve_residency, "other": Mock()}.get(
        owner, private_resolve,
    )
    choose = Mock(return_value=selected)
    ensure = Mock()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if owner == "disabled" else "1")
    monkeypatch.setattr(hisparse, "select_hisparse_resolver", choose)
    monkeypatch.setattr(hisparse, "ensure_hisparse_ops", ensure)
    monkeypatch.setattr(hisparse, "_private_resolve", private_resolve, raising=False)
    monkeypatch.setattr(provider, "torch", SimpleNamespace(
        ops=SimpleNamespace(_C_cache_ops=core, hcu_hisparse=private),
    ))
    resolve, gather = provider.select_hisparse_ops("cuda", 8256, 2051, 4)
    if owner == "disabled":
        ensure.assert_called_once_with()
        choose.assert_not_called()
        assert resolve is core.hisparse_resolve_residency
    else:
        choose.assert_called_once_with("cuda", 8256, 2051, 4)
        assert resolve is selected
    assert gather is (private if owner == "private" else core).hisparse_gather_compact


@pytest.mark.parametrize("ids", [None, [0], [[0, 1]], [0, 1, 2], [0, 1]])
def test_two_request_mapping_must_cover_every_row(ids):
    view = SimpleNamespace(
        attention_cache=torch.empty(2, 64, 512, dtype=torch.uint8), block_size=64,
    )
    reader = QsaPhysicalReader(view, 2, 1, "fp8_e5m2")
    logical = torch.zeros(2, 1, dtype=torch.int32)
    handle = SimpleNamespace(
        decode_batch=True, runtime=SimpleNamespace(is_group_leader=True, hot=view),
        host_block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        resolve_residency=Mock(return_value=(logical,)),
    )
    metadata = SimpleNamespace(
        block_size=64, query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        req_id_per_token=None if ids is None else torch.tensor(ids, dtype=torch.int32),
    )
    reader.read = Mock()
    query = torch.empty(2, 8, 256, dtype=torch.bfloat16)
    args = (handle, query, logical, metadata, torch.empty_like(query), None, None)
    if ids == [0, 1]:
        reader.decode(*args)
        assert handle.resolve_residency.call_args.args[0] is metadata.req_id_per_token
        reader.read.assert_called_once()
    else:
        with pytest.raises(ValueError, match="req_id_per_token"):
            reader.decode(*args)
        handle.resolve_residency.assert_not_called()
        reader.read.assert_not_called()


def _config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, data_parallel_size=1, pipeline_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, prefix_match_unit=None,
            enable_mamba_shared_prefix_checkpoint=False,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        scheduler_config=SimpleNamespace(max_num_seqs=64),
    )


@pytest.mark.parametrize("capacity", [True, 2048, 8192, 8204, 8257, 16448])
def test_hisparse_capacity_accounts_for_mtp_union_and_page_alignment(capacity):
    from hcu_vllm_das.attention.qwen4_host_cache import geometry

    with pytest.raises(ValueError, match="device_buffer_size"):
        geometry(_config(), "fp8_e5m2", {"device_buffer_size": capacity})


def test_hisparse_config_is_local_and_requires_whole_page_reuse():
    from hcu_vllm_das.attention.qwen4_host_cache import geometry

    options = {"device_buffer_size": 8256}
    cfg = _config()
    assert geometry(cfg, "fp8_e5m2", options) == (64, 8256, 4)
    with pytest.raises(ValueError, match="E5M2"):
        geometry(cfg, "fp8_e4m3", options)
    cfg.cache_config.prefix_match_unit = 16
    with pytest.raises(ValueError, match="whole-block"):
        geometry(cfg, "fp8_e5m2", options)
    cfg.cache_config.prefix_match_unit = None
    cfg.kv_transfer_config = object()
    with pytest.raises(ValueError, match="local"):
        geometry(cfg, "fp8_e5m2", options)
    cfg.kv_transfer_config = None
    cfg.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="TP1"):
        geometry(cfg, "fp8_e5m2", options)


def test_host_offload_keeps_unselected_and_draft_layers_on_device():
    from hcu_vllm_das.attention.qwen4_host_cache import geometry, select_layer

    cfg = SimpleNamespace(layer_types=["linear_attention", "indexed_attention",
                                       "indexed_attention"])
    opts = {"device_buffer_size": 8256, "offload_layers": [1], "resident_size": 17920}
    assert geometry(_config(), "fp8_e5m2", opts) == (64, 8256, 4)
    assert select_layer(opts, cfg, 1)
    assert not select_layer(opts, cfg, 2)
    assert not select_layer(opts, cfg, 3)
    for layers in ([], [0], [-1], [3], [1, 1], [True], "1"):
        with pytest.raises(ValueError, match="offload_layers"):
            select_layer(dict(opts, offload_layers=layers), cfg, 1)
    for size in (0, -64, True, 17):
        with pytest.raises(ValueError, match="resident_size"):
            select_layer(dict(opts, resident_size=size), cfg, 1)
    with pytest.raises(ValueError):
        geometry(_config(), "fp8_e5m2", {"device_buffer_size": 8256, "resident_size": 64})


@pytest.mark.parametrize("failure", ["thread_start", "shutdown"])
def test_gather_report_failure_does_not_interrupt_prefill(monkeypatch, failure):
    from hcu_vllm_das.attention import qwen4_host_cache as cache

    host = object.__new__(cache.QsaHostCache)
    host.stats = torch.zeros(2, dtype=torch.int64)
    host.mapped = torch.zeros(1, dtype=torch.int32)
    host.begin_serving("qsa.39")
    snapshot = Mock()
    stream = Mock()
    warning = Mock()
    monkeypatch.setattr(cache.logger, "warning", warning)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch, "empty_like", lambda *a, **kw: snapshot)
    with ThreadPoolExecutor(max_workers=1) as reports:
        monkeypatch.setattr(cache, "_REPORTS", reports)
        if failure == "shutdown":
            reports.shutdown()
        else:
            start = Mock(side_effect=RuntimeError("can't start new thread"))
            monkeypatch.setattr(Thread, "start", start)
        shutdown = Mock(wraps=reports.shutdown)
        monkeypatch.setattr(reports, "shutdown", shutdown)
        host.report_once()
        shutdown.assert_called_once_with(wait=False, cancel_futures=True)
        host.begin_serving("qsa.40")
        host.report_once()

    warning.assert_called_once()
    snapshot.copy_.assert_called_once()
    stream.record_event.return_value.synchronize.assert_not_called()


_MOONCAKE = "hcu_vllm_das.attention.qwen4_mooncake"


def test_mirror_layers_preserve_full_pages_without_mirroring_the_draft():
    from hcu_vllm_das.attention.qwen4_host_cache import geometry, select_layer

    cfg = SimpleNamespace(layer_types=["linear_attention", "indexed_attention",
                                       "indexed_attention"])
    opts = {"device_buffer_size": 8256, "mirror_layers": [2]}
    assert geometry(_config(), "fp8_e5m2", opts) == (64, 8256, 4)
    assert [select_layer(opts, cfg, i) for i in (1, 2, 3)] == [False, True, False]
    for layers in ([], [0], [2, 2], [3], [True]):
        with pytest.raises(ValueError, match="mirror_layers"):
            select_layer(dict(opts, mirror_layers=layers), cfg, 1)
    with pytest.raises(ValueError):
        geometry(_config(), "fp8_e5m2", dict(opts, offload_layers=[1], resident_size=17920))


def test_mooncake_only_admits_explicit_consumer_mirror():
    from hcu_vllm_das.attention.qwen4_host_cache import geometry

    cfg = _config()
    options = {"device_buffer_size": 8256}
    transfer = {"kv_role": "kv_consumer", "kv_connector": "MooncakeConnector",
                    "kv_connector_module_path": _MOONCAKE}
    cfg.kv_transfer_config = SimpleNamespace(**transfer)
    assert geometry(cfg, "fp8_e5m2", options) == (64, 8256, 4)
    with pytest.raises(ValueError, match="mirror"):
        geometry(cfg, "fp8_e5m2", dict(options, resident_size=17920, offload_layers=[39]))
    for update in ({"kv_role": "kv_producer"}, {"kv_role": "kv_both"},
                   {"kv_connector_module_path": None}, {"kv_connector": "MultiConnector"}):
        cfg.kv_transfer_config = SimpleNamespace(**(transfer | update))
        with pytest.raises(ValueError, match="kv_consumer"):
            geometry(cfg, "fp8_e5m2", options)


@pytest.fixture
def mooncake_receiver(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    from hcu_vllm_das.attention import qwen4_host_cache as cache

    class Receiver:
        def register_kv_caches(self, kv_caches):
            self.registered = kv_caches

        def start_load_kv(self, *args, **kwargs):
            self._connector_metadata.reqs_to_recv.clear()

        def get_transfer_results(self, *args):
            return self.result

    monkeypatch.setitem(
        sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
        SimpleNamespace(MooncakeConnector=Receiver),
    )
    path = Path(cache.__file__).with_name("qwen4_mooncake.py")
    spec = importlib.util.spec_from_file_location(_MOONCAKE, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    groups = [None, SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=4))]
    connector = object.__new__(module.MooncakeConnector)
    connector._kv_cache_config = SimpleNamespace(
        transfer_groups=groups, num_blocks=2, kv_cache_groups=groups,
        transfer_group_index_by_layer={"qsa": 1},
    )
    connector._pending = {}
    connector._mirrors = {}
    connector._reported = False
    return connector


@pytest.mark.parametrize("replace_live", [False, True], ids=["cold", "reregister"])
def test_mooncake_receives_before_first_forward(mooncake_receiver, monkeypatch, replace_live):
    import sys

    from hcu_vllm_das.attention import qwen4_host_cache as cache

    # Model mapped host memory with CPU storage, retaining real bind/publish/invalidate.
    host = object.__new__(cache.QsaHostCache)
    host.host = host.receipt = None
    host.resident_size = 0
    host.capacity = 3
    host.stats = torch.zeros(2, dtype=torch.int64)
    host.mapped = torch.full((1, 3), -1, dtype=torch.int32)
    monkeypatch.setitem(sys.modules, "hcu_adapter.infra.mapped_host_dtk", SimpleNamespace(
        _engram_registered_device_ptr=lambda ptr: ptr,
        _wrap_mapped_host_as_cuda_tensor=lambda *args: (host.host, None),
    ))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **kw: empty(*a, **kw))
    connector = mooncake_receiver
    layer = SimpleNamespace(impl=SimpleNamespace(_hcu_hisparse=host))
    connector._vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(
        static_forward_context={"qsa": layer},
    ))
    gpu = torch.zeros((4, 2, 2, 512), dtype=torch.uint8)
    if replace_live:
        old = torch.full_like(gpu, 17)
        connector.register_kv_caches({"qsa": old})
        host.bind(old)  # Prior forward; keep the old Tensor alive across registration.
        host.mapped.fill_(1)
        with pytest.raises(RuntimeError, match="live cache"):
            host.bind(gpu)
    connector.register_kv_caches({"qsa": gpu})
    pull = SimpleNamespace(local_block_ids=[[], [1]])
    connector._connector_metadata = SimpleNamespace(reqs_to_recv={"p": {"ok": pull}})
    connector.start_load_kv(None)
    with pytest.raises(RuntimeError, match="during a Mooncake receive"):
        connector.register_kv_caches({"qsa": torch.zeros_like(gpu)})
    connector.registered["qsa"][2:].fill_(93)
    connector.result = SimpleNamespace(finished_recving={"ok"}, failed_recving=set())
    connector.get_transfer_results(set())
    assert host.host[4:8].eq(93).all()
    assert host.bound_cache() is gpu
    assert host.mapped.eq(-1).all()


def test_mooncake_replaces_hot_slots_only_for_successful_pulls(mooncake_receiver):
    from hcu_vllm_das.attention import qwen4_host_cache as cache

    host = object.__new__(cache.QsaHostCache)
    gpu = torch.arange(8, dtype=torch.uint8).view(4, 1, 2, 1).expand(-1, 2, -1, 512)
    host.host = host.alias = torch.full((9, 1024), 42, dtype=torch.uint8)
    host.dirty = torch.zeros(9, dtype=torch.bool)
    host.resident_size = 0
    host.page = 2
    host.bound_cache = lambda: gpu
    host.mapped = torch.tensor([[0, 4, 6], [7, 1, -1]])
    connector = mooncake_receiver
    connector._mirrors = {1: [host]}
    pulls = {"ok": SimpleNamespace(local_block_ids=[[0], [1]]),
             "bad": SimpleNamespace(local_block_ids=[[1], [0]]),
             "release": SimpleNamespace(local_block_ids=[])}
    connector._connector_metadata = SimpleNamespace(reqs_to_recv={"p": pulls})
    connector.start_load_kv(None)
    connector.result = SimpleNamespace(finished_recving=set(), failed_recving={"bad"})
    connector.get_transfer_results(set())
    connector.result = SimpleNamespace(finished_recving={"bad"}, failed_recving=set())
    connector.get_transfer_results(set())
    assert (host.host == 42).all()
    connector.result = SimpleNamespace(finished_recving={"ok"}, failed_recving=set())
    assert connector.get_transfer_results(set()) is connector.result
    assert not connector._pending
    assert (host.host[:4] == 42).all()
    assert (host.host[4:8] == torch.arange(4, 8)[:, None]).all()
    assert host.mapped.tolist() == [[0, -1, -1], [-1, 1, -1]]
    with pytest.raises(RuntimeError, match="Missing Qwen4"):
        connector.get_transfer_results(set())
