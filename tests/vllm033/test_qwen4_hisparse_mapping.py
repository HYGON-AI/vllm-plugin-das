# SPDX-License-Identifier: Apache-2.0
"""Validate decode metadata before Core copies request IDs into its workspace."""

from concurrent.futures import ThreadPoolExecutor
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader


def test_hisparse_weight_wake_restores_indices_in_place(monkeypatch):
    from hcu_adapter.kernels import hisparse
    from hcu_vllm_das.attention import qwen4_host_cache as cache
    from vllm.v1.worker.gpu_worker import Worker

    monkeypatch.setattr(hisparse, "ensure_hisparse_ops", lambda: None)
    host = cache.QsaHostCache(2, 2112, 1, torch.device("cpu"), resident_size=128)
    host.tags = torch.full((2, 2), 17)
    host.mapped.fill_(42)
    host.overflow = cache._PromptStage(torch.device("cpu"), 5, 64)
    tables = (host.table, host.state, host.lru, host.reader.table, host.reader.requests,
              host.overflow.table)
    expected = [t.clone() for t in tables]
    layer = SimpleNamespace(impl=SimpleNamespace(_hcu_hisparse=host))
    config = SimpleNamespace(static_forward_context={"qsa": layer, "other": object()})
    runner = SimpleNamespace(compilation_config=config)
    worker = SimpleNamespace(model_runner=runner, synchronize_device=Mock())
    calls = []

    def wake(self, tags=None):
        calls.append(tags)
        if tags is None or "weights" in tags:
            for t in tables:
                t.fill_(0)
            host.reader.requests.fill_(7)

    monkeypatch.setattr(Worker, "wake_up", wake)
    cache.install_sleep_restore()
    cache.install_sleep_restore()
    Worker.wake_up(worker, ["kv_cache"])
    assert host.mapped.eq(42).all()
    for tags in (["weights"], None):
        Worker.wake_up(worker, tags)
        assert all(torch.equal(t, e) for t, e in zip(tables, expected, strict=True))
        assert host.mapped.eq(-1).all() and host.tags.eq(-1).all()
    assert calls == [["kv_cache"], ["weights"], None]
    assert worker.synchronize_device.call_count == 2


@pytest.mark.parametrize("ids", [None, [0], [[0, 1]], [0, 1, 2], [0, 1]])
def test_two_request_mapping_must_cover_every_row(ids):
    view = SimpleNamespace(
        attention_cache=torch.empty(2, 64, 512, dtype=torch.uint8), block_size=64,
    )
    reader = QsaPhysicalReader(view, 2, 1, "fp8_e5m2")
    logical = torch.zeros(2, 1, dtype=torch.int32)
    handle = SimpleNamespace(
        decode_batch=True, runtime=SimpleNamespace(is_group_leader=True, hot=view),
        source_block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        swap_in=Mock(return_value=(logical,)),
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
        assert handle.swap_in.call_args.args[0] is metadata.req_id_per_token
        reader.read.assert_called_once()
    else:
        with pytest.raises(ValueError, match="req_id_per_token"):
            reader.decode(*args)
        handle.swap_in.assert_not_called()
        reader.read.assert_not_called()


def test_prompt_stage_is_bounded_and_reserved_once_before_lock(monkeypatch):
    from hcu_vllm_das.attention import qwen4_host_cache as cache
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm.v1.worker import workspace

    page = 2176
    spec = FullAttentionSpec(block_size=page, num_kv_heads=2, head_size=256,
                             dtype=torch.uint8)
    manager = workspace.WorkspaceManager(torch.device("cpu"))
    monkeypatch.setattr(workspace, "_manager", manager)
    factory = Mock()
    monkeypatch.setattr(cache, "_PromptStage", factory)

    def reserve(length):
        host = object.__new__(cache.QsaHostCache)
        host.state = torch.arange(7)
        host.hot = torch.empty(0, dtype=torch.uint8)
        host.resident_size = 19584
        host.offload_spec(spec, length)
        return host.overflow

    assert reserve(63 * page) is None
    factory.assert_not_called()
    assert reserve(262144) is reserve(1048576) is factory.return_value
    factory.assert_called_once_with(torch.device("cpu"), 121, page)
    manager.lock()
    assert reserve(65 * page) is None
    monkeypatch.setattr(workspace, "_manager", None)
    assert reserve(64 * page) is None
    factory.assert_called_once()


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


@pytest.mark.parametrize("key", ["mirror_layers", "offload_layers"])
def test_hisparse_accepts_both_core_qsa_layer_names(key):
    from hcu_vllm_das.attention.qwen4_host_cache import select_layer

    cfg = SimpleNamespace(layer_types=[
        "linear_attention", "qwen_sparse_attention", "indexed_attention",
    ])
    opts = {key: [1, 2], "device_buffer_size": 8256}
    if key == "offload_layers":
        opts["resident_size"] = 2176
    assert [select_layer(opts, cfg, i) for i in range(3)] == [False, True, True]
    with pytest.raises(ValueError, match=key):
        select_layer({**opts, key: [0, 1]}, cfg, 1)
    for invalid in (0, -1, True, "3"):
        cfg.num_hidden_layers = invalid
        with pytest.raises(ValueError, match="num_hidden_layers"):
            select_layer(opts, cfg, 1)


@pytest.mark.parametrize("key", ["mirror_layers", "offload_layers"])
@pytest.mark.parametrize("selected", [[39], [35, 39], [27, 31, 35, 39], [36]])
def test_hisparse_rejects_entire_selection_after_target_depth_reduction(key, selected):
    from hcu_vllm_das.attention.qwen4_host_cache import select_layer

    cfg = SimpleNamespace(num_hidden_layers=40, layer_types=["indexed_attention"] * 40)
    opts = {key: selected, "device_buffer_size": 8256}
    if key == "offload_layers":
        opts["resident_size"] = 4352
    assert [i for i in range(40) if select_layer(opts, cfg, i)] == selected

    # The original type list survives a model depth override. Validate the
    # entire selection even when constructing an earlier, valid QSA layer.
    cfg.num_hidden_layers = 36
    with pytest.raises(ValueError, match=key):
        select_layer(opts, cfg, 35)
    assert select_layer({**opts, key: [35]}, cfg, 35)
    cfg.layer_types = cfg.layer_types[:35]
    with pytest.raises(ValueError, match=key):
        select_layer({**opts, key: [35]}, cfg, 34)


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


@pytest.mark.parametrize("failure", ["pin", "copy", "event", None])
def test_receipts_are_bounded_and_optional(monkeypatch, failure):
    from hcu_vllm_das.attention import qwen4_host_cache as cache

    host = object.__new__(cache.QsaHostCache)
    host.stats = torch.zeros(2)
    host.mapped = torch.zeros(1)
    host.begin_serving("qsa.7")
    reports, stream, allocate = Mock(), Mock(), Mock()
    monkeypatch.setattr(cache, "_REPORTS", reports)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    monkeypatch.setattr(torch, "empty_like", allocate)
    if failure:
        {"pin": allocate, "copy": allocate.return_value.copy_,
         "event": stream.record_event}[failure].side_effect = RuntimeError(failure)
    for _ in range(32):
        host.report_once()
    if failure:
        assert allocate.call_count == 1
        reports.submit.assert_not_called()
    else:
        assert allocate.call_count == reports.submit.call_count == 2
        finish, event, snapshot = reports.submit.call_args.args
        snapshot.tolist.return_value = [0, 0]
        finish(event, snapshot)
        host.report_once()
        assert reports.submit.call_count == 3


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


@pytest.mark.parametrize("field", ["prefill_context_parallel_size", "decode_context_parallel_size"])
def test_reject_nonlocal_context_parallelism(field):
    from hcu_vllm_das.attention.qwen4_host_cache import geometry

    cfg = _config()
    setattr(cfg.parallel_config, field, 2)
    with pytest.raises(ValueError, match="local context"):
        geometry(cfg, "fp8_e5m2", {"device_buffer_size": 8256})


def test_hisparse_requires_v2_and_excludes_native_dsa():
    from hcu_vllm_das.attention.qwen4_host_cache import geometry

    cfg = _config()
    cfg.use_v2_model_runner = False
    with pytest.raises(ValueError, match="V2"):
        geometry(cfg, "fp8_e5m2", {"device_buffer_size": 8256})
    cfg.use_v2_model_runner = True
    cfg.attention_config = SimpleNamespace(hisparse_config=object())
    with pytest.raises(ValueError, match="native"):
        geometry(cfg, "fp8_e5m2", {"device_buffer_size": 8256})
