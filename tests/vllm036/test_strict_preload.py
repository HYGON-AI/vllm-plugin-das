# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading

import pytest
from vllm.config import KernelConfig

from hcu_vllm_das.strict_preload.protocol import GET_STATE, RELEASE


def test_weight_cache_identifies_backing_checkpoint_files(tmp_path):
    """Renaming a checkpoint directory retains identity; fresh shards do not."""
    import os

    import torch
    from safetensors.torch import save_file

    from hcu_vllm_das.strict_preload.protocol import hash_checkpoint

    original = tmp_path / "checkpoint"
    original.mkdir()
    save_file({"weight": torch.ones(2)}, original / "model.safetensors")
    identity = hash_checkpoint(str(original))
    assert identity is not None

    renamed = original.rename(tmp_path / "renamed")
    assert hash_checkpoint(str(renamed)) == identity
    shard = renamed / "model.safetensors"
    shard_stat = shard.stat()
    os.utime(shard, ns=(shard_stat.st_atime_ns, shard_stat.st_mtime_ns + 1_000_000_000))
    assert hash_checkpoint(str(renamed)) != identity
    republished = tmp_path / "republished"
    republished.mkdir()
    save_file({"weight": torch.ones(2)}, republished / "model.safetensors")
    assert hash_checkpoint(str(republished)) != identity


def test_weight_cache_key_distinguishes_effective_ple_layout():
    from types import SimpleNamespace

    import torch

    from vllm.config import CacheConfig
    from hcu_vllm_das.strict_preload.protocol import WeightCacheKey

    text_config = SimpleNamespace(ple_layer_ids=[1], ngram_vocab_size_base=1024)
    config = SimpleNamespace(
        model="checkpoint", multimodal_config=None,
        hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"]),
        hf_text_config=text_config,
        quantization="slimquant_w4a8",
        quantization_config=None,
        dtype=torch.bfloat16,
        revision=None,
    )
    kwargs = {"cache_config": CacheConfig()}
    producer = WeightCacheKey.from_model_config(config, 1, 0, **kwargs)
    text_config.ngram_vocab_size_base = 2048
    consumer = WeightCacheKey.from_model_config(config, 1, 0, **kwargs)
    assert producer.mismatched_fields(consumer) == ["ple_config_hash"]


def test_weight_cache_keeps_runtime_scratch_at_engine_capacity():
    """Writable non-persistent scratch is constructed per engine."""
    import torch

    from vllm.config import LoadConfig
    from hcu_vllm_das.strict_preload.daemon import export_entries
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader
    from vllm.model_executor.model_loader.utils import _materialize_remaining_meta_tensors
    from hcu_vllm_das.strict_preload.protocol import WeightCacheState

    class Layer(torch.nn.Module):
        _ipc_cache_excluded_buffers = ("scratch",)

        def __init__(self, capacity):
            super().__init__()
            self.register_buffer("scratch", torch.empty(capacity), persistent=False)
            self.register_buffer("table", torch.arange(2), persistent=False)

    producer = torch.nn.Sequential(Layer(2))
    entries, aliases = export_entries(producer)
    assert set(entries) == {"0.table"}
    with torch.device("meta"):
        engine = torch.nn.Sequential(Layer(8))
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._apply_entries(engine, WeightCacheState(entries, aliases, {}), 0)
    _materialize_remaining_meta_tensors(engine, torch.device("cpu"))
    assert engine[0].scratch.shape == (8,)
    assert engine[0].scratch.data_ptr() != producer[0].scratch.data_ptr()
    assert torch.equal(engine[0].table, producer[0].table)


def _serve_one(handler):
    """Fake ``IpcModelLoader._connect``: serve each request on a thread and
    close the accepted connection afterwards, like ``serve_forever``.

    Returns the fake and the list of server threads it started.
    """
    import socket

    server_threads: list[threading.Thread] = []

    def connect(timeout: float) -> socket.socket:
        client, connection = socket.socketpair()

        def serve() -> None:
            with connection:
                handler(connection)

        server_thread = threading.Thread(target=serve, daemon=True)
        server_thread.start()
        server_threads.append(server_thread)
        return client

    return connect, server_threads


def test_ipc_loader_reports_unsupported_mode_before_import(monkeypatch):
    """A host-cache mode error is permanent, including with fallback enabled."""
    from vllm.config import LoadConfig
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader
    from hcu_vllm_das.strict_preload.protocol import UnsupportedWeightCacheModeError
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg

    def reject(connection):
        request = recv_msg(connection)
        assert request["mode"] == "copy"
        send_msg(
            connection,
            {"status": "unsupported_mode", "message": "Requires zero_copy"},
        )

    loader = IpcModelLoader(
        LoadConfig(
            load_format="ipc_cache",
            model_loader_extra_config={"mode": "copy", "fallback": True},
        )
    )
    monkeypatch.setattr(loader, "_connect", _serve_one(reject)[0])
    with pytest.raises(UnsupportedWeightCacheModeError, match="Requires zero_copy"):
        loader._request_state(None)


@pytest.mark.parametrize("generation", [None, "", 123])
def test_ipc_loader_rejects_state_without_a_generation(monkeypatch, generation):
    from vllm.config import LoadConfig
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
    from vllm.preload.protocol import CacheConfigMismatchError

    def serve(connection):
        assert recv_msg(connection)["cmd"] == GET_STATE
        send_msg(connection, {"status": "ok", "daemon_generation": generation})

    loader = IpcModelLoader(
        LoadConfig(
            load_format="ipc_cache",
            model_loader_extra_config={"fallback": False},
        )
    )
    connect, threads = _serve_one(serve)
    monkeypatch.setattr(loader, "_connect", connect)
    with pytest.raises(CacheConfigMismatchError, match="exported generation"):
        loader._request_state_with_startup_wait(None)
    for thread in threads:
        thread.join(timeout=5)


@pytest.mark.parametrize("generation", [None, "previous"])
def test_daemon_rejects_release_without_the_current_generation(generation):
    import socket
    from concurrent.futures import ThreadPoolExecutor

    from hcu_vllm_das.strict_preload.daemon import WeightCacheDaemon
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg

    server = object.__new__(WeightCacheDaemon)
    server.generation = "current"
    server.model = object()
    client, connection = socket.socketpair()
    with client, connection, ThreadPoolExecutor(max_workers=1) as executor:
        client.settimeout(5)
        connection.settimeout(5)
        worker = executor.submit(server._handle_connection, connection)
        send_msg(client, {"cmd": RELEASE, "daemon_generation": generation})
        assert recv_msg(client) == {"status": "wrong_generation"}
        worker.result(timeout=5)
    assert server.model is not None


def test_watch_survives_build_and_never_reconnects_to_replacement(monkeypatch):
    import socket
    from types import SimpleNamespace

    import torch
    from vllm.config import CacheConfig, LoadConfig
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
    from hcu_vllm_das.strict_preload import daemon
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader
    from hcu_vllm_das.strict_preload.protocol import WeightCacheKey

    config = SimpleNamespace(
        model="test", multimodal_config=None, hf_config=SimpleNamespace(), hf_text_config=SimpleNamespace(),
        quantization=None, quantization_config=None, dtype=torch.bfloat16, revision=None,
    )
    key = WeightCacheKey.from_model_config(config, 1, 0, cache_config=CacheConfig())
    owner = object.__new__(daemon.WeightCacheDaemon)
    owner.cache_key = key
    owner.model_config = config
    owner.vllm_config = SimpleNamespace(kernel_config=KernelConfig())
    owner.generation = "original"
    owner.model = torch.nn.Linear(2, 2)
    owner._watchers = []
    owner.role = "target"
    owner.global_rank = 0
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    monkeypatch.setattr(ipc_weight_cache_loader, "get_current_device_uuid", lambda: "cpu-test")
    monkeypatch.setattr(daemon, "get_current_device_uuid", lambda: "cpu-test")
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    connect, threads = _serve_one(owner._handle_connection)
    monkeypatch.setattr(loader, "_connect", connect)
    monkeypatch.setattr(loader, "_resolve_socket_path", lambda: "/reused/socket")
    state = loader._request_state(key)
    threads[0].join(timeout=5)
    assert state.daemon_generation == "original" and state.watch_socket is not None
    assert not threads[0].is_alive()
    client, conn = socket.socketpair()
    with client, conn:
        send_msg(client, {"cmd": RELEASE, "daemon_generation": "original"})
        owner._handle_connection(conn)
        assert recv_msg(client)["status"] == "in_use"
    # Simulate a daemon exit before Core has finished building the model.
    owner._watchers.pop().close()
    loader._watch_socket = state.watch_socket
    watcher = loader._watch_daemon()
    assert loader.daemon_lost.wait(5)
    watcher.join(timeout=5)
    assert state.watch_socket.fileno() == -1
    assert len(threads) == 1


def test_private_tensors_are_local_to_the_engine():
    import torch
    from hcu_vllm_das.strict_preload.model import restore_private_state

    class Qwen3VLForConditionalGeneration(torch.nn.Module):
        __module__ = "vllm.model_executor.models.qwen3_vl"

    class Qwen4ExpModel(torch.nn.Module):
        __module__ = "vllm.models.qwen4_exp.amd.model"

    vl = Qwen3VLForConditionalGeneration()
    mtp = Qwen4ExpModel()
    vl.deepstack_input_embeds = [torch.empty(7, 3, device="meta") for _ in range(2)]
    mtp._mtp_hidden_buffer = torch.empty(9, 5, device="meta", dtype=torch.bfloat16)
    restore_private_state(torch.nn.Sequential(vl, mtp), torch.device("cpu"))
    first, second = vl.deepstack_input_embeds
    assert first.data_ptr() != second.data_ptr()
    assert first.shape == (7, 3) and not first.any()
    assert mtp._mtp_hidden_buffer.shape == (9, 5)
    assert mtp._mtp_hidden_buffer.device.type == "cpu"
    assert mtp._mtp_hidden_buffer.dtype == torch.bfloat16


def test_publication_is_explicit_and_detects_owner_drift():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", """
from types import SimpleNamespace
from hcu_vllm_das.strict_preload import activation as a
from hcu_vllm_das import ep4_activation
from hcu_adapter.bridges import vllm_preload as bridge
from vllm.model_executor import model_loader
from vllm.preload import daemon
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod as cached,
)
from vllm.config import LoadConfig
context = SimpleNamespace(requested_extensions=(), requested_capabilities=(),
                          vllm_version="0.36.0")
original = daemon._run_daemon
native_loader = model_loader._LOAD_FORMAT_TO_MODEL_LOADER["ipc_cache"]
ep4_activation.activate(context)
ep4_activation.activate(context)
ep4_activation.check_health()
assert type(cached.__new__(cached)) is not cached
assert model_loader._LOAD_FORMAT_TO_MODEL_LOADER["ipc_cache"] is native_loader
assert daemon._run_daemon is original
try:
    a.activate(context)
except RuntimeError as error:
    assert "explicit request" in str(error)
else:
    raise AssertionError("Unrequested loader")
assert daemon._run_daemon is original
context.requested_capabilities = (a.CAPABILITY,)
a.activate(context)
a.activate(context)
assert daemon._run_daemon is bridge.run_daemon
assert type(cached.__new__(cached)) is not cached
loader = model_loader.get_model_loader(LoadConfig(load_format="ipc_cache"))
assert type(loader).__module__ == "hcu_vllm_das.strict_preload.ipc_loader"
a.check_health()
# Resolve the real Qwen4 compatibility class before the first CPU-offload
# load. Registration and the pinned allocator have process-wide lifetimes.
from hcu_vllm_das import qwen4_moe_activation
from hcu_vllm_das.strict_preload import model as storage
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.platforms import current_platform
if current_platform.is_rocm():
    qwen4_moe_activation.activate(context)
    cls = ModelRegistry.models["Qwen4ExpForConditionalGeneration"].load_model_cls()
    assert cls.__module__.startswith("vllm.models.qwen4_exp")
    storage.prepare_ple(SimpleNamespace(engram_config=SimpleNamespace(cpu_offload=True)),
                        SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=[0])))
    assert ple_layer.Qwen4ExpPLEPinnedHostEmbedding is storage._PLE
    qwen4_moe_activation.check_health()
    a.check_health()
daemon._run_daemon = original
try:
    a.check_health()
except a.ExtensionCommitError:
    pass
else:
    raise AssertionError("Owner drift accepted")
"""], check=True)


def test_replacement_native_daemon_cannot_release_or_export(monkeypatch):
    from vllm.config import LoadConfig
    from vllm.preload.daemon import WeightCacheDaemon
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader

    native = object.__new__(WeightCacheDaemon)
    original = native.model = object()
    native._watchers = []
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader.state_timeout_s = 0.1
    loader._generation = "previous"
    connect, threads = _serve_one(native._handle_connection)
    monkeypatch.setattr(loader, "_connect", connect)
    monkeypatch.setattr(loader, "_resolve_socket_path", lambda: "/unused")
    loader._send_release()
    assert native.model is original
    from vllm.preload.protocol import CacheConfigMismatchError

    with pytest.raises(CacheConfigMismatchError, match="strict IPC"):
        loader._request_state_with_startup_wait(None)
    assert len(threads) == 2
    assert not native._watchers
    for thread in threads:
        thread.join(timeout=5)


def test_reload_refuses_new_owner_even_with_fresh_loader(monkeypatch):
    import torch
    from vllm.config import LoadConfig
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
    from vllm.preload.protocol import CacheConfigMismatchError
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader

    def reply(conn):
        req = recv_msg(conn)
        assert req["is_reload"] and req["daemon_generation"] == "attached"
        send_msg(conn, {"status": "ok", "daemon_generation": "replacement"})

    model = torch.nn.Linear(2, 3)
    model._hcu_ipc_generation = "attached"
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    from types import SimpleNamespace
    loader._cache_key = _test_key()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(loader, "_connect", _serve_one(reply)[0])
    with pytest.raises(CacheConfigMismatchError, match="generation"):
        loader.load_weights(model, SimpleNamespace(
            model="checkpoint", multimodal_config=None, hf_config=SimpleNamespace(),
            quantization=None, quantization_config=None,
        ))
    assert loader._generation is None


def test_failed_model_construction_closes_received_descriptors(monkeypatch):
    import os
    import socket
    import torch
    from vllm.config import LoadConfig
    from hcu_vllm_das.strict_preload import ipc_loader
    from hcu_vllm_das.strict_preload.host_weights import HostWeightHandle
    from hcu_vllm_das.strict_preload.protocol import TensorEntry, WeightCacheState

    def fail(*args):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(ipc_loader, "prepare_ple", fail)
    handle = HostWeightHandle((2,), torch.int8)
    a, b = socket.socketpair()
    with a, b:
        socket.send_fds(a, [b"H"], [a.fileno()])
        handle.receive(b)
        descriptor = handle._fd
        state = WeightCacheState({"a": TensorEntry("param", host_weight=handle)}, {}, {}, "a")
        loader = ipc_loader.IpcModelLoader(LoadConfig(load_format="ipc_cache"))
        loader._cache_key = _test_key()
        with pytest.raises(RuntimeError, match="model unavailable"):
            loader._build_model(None, None, "", state)
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_release_cannot_evict_a_watched_model():
    import socket
    from vllm.preload.ipc_backends.serial_utils import send_msg, recv_msg
    from hcu_vllm_das.strict_preload.daemon import WeightCacheDaemon

    server = object.__new__(WeightCacheDaemon)
    server.generation = "current"
    original = server.model = object()
    watcher, peer = socket.socketpair()
    client, conn = socket.socketpair()
    with watcher, peer, client, conn:
        server._watchers = [watcher]
        send_msg(client, {"cmd": RELEASE, "daemon_generation": "current"})
        server._handle_connection(conn)
        assert recv_msg(client)["status"] == "in_use"
        assert server.model is original


def test_partial_publication_stays_fatal_on_retry(monkeypatch):
    from types import SimpleNamespace
    from hcu_adapter.bridges import vllm_preload
    from hcu_vllm_das.strict_preload import activation as owner
    from vllm.model_executor import model_loader

    ctx = SimpleNamespace(requested_extensions=(owner.ENTRY,), requested_capabilities=(),
                          vllm_version="0.36.0")
    calls = []
    monkeypatch.setattr(owner, "_lifecycle", owner.ProcessLocalLifecycle(
        runtime_action=owner.ENTRY, error_type=owner.ExtensionCommitError))
    monkeypatch.setattr(vllm_preload, "register_provider", calls.append)

    def reject(*args):
        raise RuntimeError("failed loader publication")

    monkeypatch.setattr(model_loader, "register_model_loader", reject)
    for _ in range(2):
        with pytest.raises(owner.ExtensionCommitError):
            owner.activate(ctx)
    assert len(calls) == 1


def test_health_checks_late_ple_binding(monkeypatch):
    from hcu_vllm_das.strict_preload import model
    from vllm.models.qwen4_exp.amd import ple_layer

    monkeypatch.setattr(model, "_PLE", ple_layer.Qwen4ExpPLEPinnedHostEmbedding)
    model.check_ple_owner()
    monkeypatch.setattr(ple_layer, "Qwen4ExpPLEPinnedHostEmbedding", object())
    with pytest.raises(RuntimeError, match="PLE consumer changed owner"):
        model.check_ple_owner()


def test_reload_rechecks_checkpoint_before_request(tmp_path):
    from types import SimpleNamespace
    import torch
    from safetensors.torch import save_file
    from vllm.config import LoadConfig
    from vllm.preload.protocol import CacheConfigMismatchError
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader

    path = tmp_path / "model.safetensors"
    save_file({"a": torch.ones(2)}, path)
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._cache_key = _test_key(tmp_path)
    save_file({"a": torch.ones(3)}, path)
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint changed"):
        loader.load_weights(torch.nn.Module(), SimpleNamespace(model=str(tmp_path)))


def test_reload_error_closes_unconsumed_host_entries(monkeypatch):
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    monkeypatch.setattr(ipc_weight_cache_loader, "get_current_device_uuid", lambda: "cpu-test")
    import socket
    from types import SimpleNamespace

    import torch
    from vllm.config import LoadConfig
    from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
    from hcu_vllm_das.strict_preload.host_weights import HostWeightHandle
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader
    from hcu_vllm_das.strict_preload.protocol import TensorEntry

    def serve(conn):
        assert recv_msg(conn)["is_reload"]
        entries = {k: TensorEntry("param", host_weight=HostWeightHandle((1,), torch.int8))
                   for k in ("a", "b")}
        send_msg(conn, {"status": "ok", "entries": entries, "gpu_uuid": "cpu-test", "daemon_generation": "a",
                        "loaded_rope_hash": loader._cache_key.rope_parameters_hash})
        for _ in entries:
            socket.send_fds(conn, [b"H"], [conn.fileno()])

    seen = []

    def fail(entry, device):
        seen.extend(e.host_weight for e in loader._reload_entries.values())
        raise ValueError("rebuild failed")

    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._cache_key = _test_key()
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(loader, "_connect", _serve_one(serve)[0])
    monkeypatch.setattr(TensorEntry, "rebuild", fail)
    target = torch.nn.Module()
    for name in ("a", "b"):
        target.register_parameter(name, torch.nn.Parameter(torch.empty(1, dtype=torch.int8),
                                                           requires_grad=False))
    with pytest.raises(ValueError, match="rebuild failed"):
        loader.load_weights(target, SimpleNamespace(
            model="checkpoint", multimodal_config=None, hf_text_config=SimpleNamespace(), hf_config=SimpleNamespace(),
            quantization=None, quantization_config=None,
        ))
    assert len(seen) == 2 and all(handle._fd is None for handle in seen)
    assert loader._reload_entries is None


def test_ep4_rejects_foreign_owner_before_publication(monkeypatch):
    from types import SimpleNamespace
    from hcu_adapter.bridges import vllm_moe_aiter
    from hcu_vllm_das import ep4_activation as owner

    calls = []
    def reject():
        raise RuntimeError("foreign OOT")

    monkeypatch.setattr(vllm_moe_aiter, "check_ipc_slot", reject)
    monkeypatch.setattr(vllm_moe_aiter, "install_ipc_method", lambda: calls.append(True))
    with pytest.raises(RuntimeError, match="foreign OOT"):
        owner.activate(SimpleNamespace(vllm_version="0.36.0"))
    assert not calls


@pytest.mark.parametrize("source", ["top", "text", "compression"])
def test_effective_quantization_cache_key(source):
    from types import SimpleNamespace as NS

    import torch
    from vllm.config import CacheConfig
    from hcu_vllm_das.strict_preload.protocol import WeightCacheKey

    schemes = {name: {"ignore": [name]} for name in ("top", "text", "compression")}
    text = NS(quantization_config=schemes["text"] if source != "compression" else None)
    hf = NS(quantization_config=schemes["top"] if source == "top" else None,
            text_config=text, compression_config=schemes["compression"])
    config = NS(model="checkpoint", multimodal_config=None, hf_config=hf, hf_text_config=text,
                quantization="compressed-tensors", quantization_config=None,
                dtype=torch.bfloat16, revision=None)

    def key():
        return WeightCacheKey.from_model_config(config, 1, 0, cache_config=CacheConfig())

    producer = key()
    for name, value in schemes.items():
        if name != source:
            value["ignore"].append("inactive")
    assert key() == producer
    schemes[source]["ignore"].append("qkv_proj")
    assert producer.mismatched_fields(key()) == ["quant_config_hash"]
    altered = key()
    config.quantization_config = {"runtime": True}
    assert altered.mismatched_fields(key()) == ["quant_config_hash"]


def _test_key(path="checkpoint", mm=None):
    from types import SimpleNamespace as NS

    import torch
    from vllm.config import CacheConfig
    from hcu_vllm_das.strict_preload.protocol import WeightCacheKey

    config = NS(model=str(path), multimodal_config=mm, hf_config=NS(),
                hf_text_config=NS(), quantization=None, quantization_config=None,
                dtype=torch.bfloat16, revision=None)
    return WeightCacheKey.from_model_config(config, 1, 0, cache_config=CacheConfig())


@pytest.mark.parametrize("options", [
    {"language_model_only": True},
    {"limit_per_prompt": {"image": 0, "video": 0}},
    {"mm_encoder_only": True},
    {"mm_encoder_tp_mode": "data"},
])
def test_mm_layout_checked_before_export(monkeypatch, options):
    from types import SimpleNamespace as NS

    import torch
    from vllm.config.multimodal import MultiModalConfig
    from hcu_vllm_das.strict_preload import daemon

    full = _test_key(mm=MultiModalConfig(mm_device_do_normalize=False))
    partial = _test_key(mm=MultiModalConfig(mm_device_do_normalize=False, **options))
    server = object.__new__(daemon.WeightCacheDaemon)
    server.model = torch.nn.Module()
    server.vllm_config = NS(kernel_config=KernelConfig())
    server.model_config = NS(hf_config=NS(), hf_text_config=NS(), quantization=None,
                             quantization_config=None)
    server.generation, server.role, server.global_rank = "test", "target", 0
    replies, exports = [], []
    monkeypatch.setattr(daemon, "send_msg", lambda conn, msg: replies.append(msg))
    monkeypatch.setattr(daemon, "get_current_device_uuid", lambda: "uuid")
    monkeypatch.setattr(daemon, "export_entries", lambda m: (exports.append(m) or {}, {}))
    for producer, consumer in ((partial, full), (full, partial)):
        server.cache_key = producer
        for reload in (False, True):
            server._handle_get_state(None, dict(cache_key=consumer, mode="copy", is_reload=reload))
            assert replies[-1]["status"] == "mismatch"
            assert not exports
    server.cache_key = partial
    server.model_config.multimodal_config = MultiModalConfig(mm_device_do_normalize=False, **options)
    same = _test_key(mm=server.model_config.multimodal_config)
    server._handle_get_state(None, dict(cache_key=same, mode="copy"))
    assert replies[-1]["status"] == "ok"
    assert exports == [server.model]
    server.model_config.multimodal_config = None
    server._handle_get_state(None, dict(cache_key=same, mode="copy"))
    assert replies[-1] == {"status": "mismatch", "fields": ["multimodal_layout"]}
    assert exports == [server.model]


def test_mm_layout_rechecked_for_cached_reload():
    from types import SimpleNamespace as NS

    import torch
    from vllm.config import LoadConfig
    from vllm.config.multimodal import MultiModalConfig
    from vllm.preload.protocol import CacheConfigMismatchError
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader

    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._cache_key = _test_key(mm=MultiModalConfig(language_model_only=True))
    config = NS(model="checkpoint", multimodal_config=MultiModalConfig(mm_device_do_normalize=False))
    with pytest.raises(CacheConfigMismatchError, match="Multimodal layout"):
        loader.load_weights(torch.nn.Module(), config)


def test_local_auto_weights_ignore_lower_priority_formats(tmp_path):
    import torch
    from safetensors.torch import save_file

    weights = {"weight": torch.ones(3)}
    torch.save(weights, tmp_path / "model.bin")
    first = _test_key(tmp_path)
    torch.save(weights, tmp_path / "extra.pt")
    assert _test_key(tmp_path) == first
    save_file(weights, tmp_path / "model.safetensors")
    second = _test_key(tmp_path)
    assert first.mismatched_fields(second) == ["checkpoint"]
    torch.save({"weight": torch.zeros(3)}, tmp_path / "model.bin")
    assert _test_key(tmp_path) == second


@pytest.mark.parametrize("suffix", ["bin", "pt"])
def test_local_torch_checkpoint_replacement(tmp_path, monkeypatch, suffix):
    from types import SimpleNamespace as NS

    import torch
    from vllm.config import LoadConfig
    from vllm.preload.protocol import CacheConfigMismatchError
    from hcu_vllm_das.strict_preload import daemon
    from hcu_vllm_das.strict_preload.ipc_loader import IpcModelLoader

    path = tmp_path / f"weights.{suffix}"
    torch.save({"weight": torch.ones(3)}, path)
    original = _test_key(tmp_path)
    assert original == _test_key(tmp_path)
    server = object.__new__(daemon.WeightCacheDaemon)
    server._checkpoint_model = str(tmp_path)
    server.vllm_config = NS(kernel_config=KernelConfig())
    server.model_config = NS(model=str(tmp_path), multimodal_config=None, hf_config=NS(), quantization=None,
                             quantization_config=None)
    server.cache_key = original
    monkeypatch.setattr(daemon, "prepare_ple", lambda *args: None)

    def replace_during_load(self):
        new = tmp_path / "replacement"
        torch.save({"weight": torch.full((3,), 9.0)}, new)
        new.replace(path)
        return torch.nn.Module()

    monkeypatch.setattr(daemon.WeightCacheDaemon, "_load_model", replace_during_load)
    with pytest.raises(RuntimeError, match="Checkpoint changed"):
        server.get_model()
    assert original.mismatched_fields(_test_key(tmp_path)) == ["checkpoint"]
    loader = IpcModelLoader(LoadConfig(load_format="ipc_cache"))
    loader._cache_key = original
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint changed"):
        loader.load_weights(torch.nn.Module(), server.model_config)


def test_legacy_moec_rejected_after_postprocess(monkeypatch):
    from types import SimpleNamespace as NS

    import torch
    from vllm.preload.protocol import (
        UnsupportedQuantForIPCError, check_ipc_quant_support,
    )
    from hcu_vllm_das import slimquant_packed_aiter as packed
    from hcu_vllm_das.strict_preload import daemon

    monkeypatch.setattr(packed.lifecycle, "check_health", lambda: None)
    legacy = NS(weights=(torch.ones(1), torch.ones(1)))
    monkeypatch.setattr(packed, "prepare_legacy_moec", lambda moe, layer: legacy)
    monkeypatch.setattr(packed.runtime_utils, "replace_parameter", setattr)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(daemon, "prepare_ple", lambda *args: None)

    def load(self):
        layer = torch.nn.Module()
        layer.quant_method = method = object.__new__(packed.SlimQuantPackedAiterExperts)
        method.moe = NS()
        layer._slimquant_ready = False
        layer._slimquant_geometry = (32, 7168, 2048)
        layer._slimquant_loaded = {"w2_weight": {(i, "w2") for i in range(32)}}
        check_ipc_quant_support(layer)
        method.process_weights_after_loading(layer)
        assert layer._slimquant_ready and method._legacy_moec is legacy
        return layer

    monkeypatch.setattr(daemon.WeightCacheDaemon, "_load_model", load)
    server = object.__new__(daemon.WeightCacheDaemon)
    server.vllm_config = NS(kernel_config=KernelConfig())
    server.model_config = NS(hf_config=NS(), quantization=None, quantization_config=None)
    server.cache_key, server._checkpoint_model = _test_key(), "checkpoint"
    server.model = None
    with pytest.raises(UnsupportedQuantForIPCError):
        server.model = server.get_model()
    assert server.model is None


@pytest.mark.parametrize("binary", ["model.bin", "optimizer.bin"])
def test_ipc_negotiates_pt_and_rechecks_on_reload(tmp_path, monkeypatch, binary):
    from types import SimpleNamespace as NS

    import torch
    from vllm.config import CacheConfig, KernelConfig, LoadConfig
    from vllm.preload.protocol import CacheConfigMismatchError
    from hcu_vllm_das.strict_preload import daemon, ipc_loader
    from hcu_vllm_das.strict_preload.protocol import WeightCacheKey

    cfg = NS(model=str(tmp_path), multimodal_config=None, hf_config=NS(), hf_text_config=NS(), dtype=torch.bfloat16,
             revision=None, quantization=None, quantization_config=None)
    for filename in ("model.pt", binary):
        torch.save({"w": torch.ones(3)}, tmp_path / filename)
    cache, kernel = CacheConfig(), KernelConfig()
    owner = object.__new__(daemon.WeightCacheDaemon)
    owner.model_config = cfg
    owner.vllm_config = NS(kernel_config=kernel)
    owner.cache_key = WeightCacheKey.from_model_config(
        cfg, 1, 0, cache_config=cache, kernel_config=kernel, load_format="pt"
    )
    owner.generation, owner.role, owner.global_rank = "generation", "target", 0
    owner.model = torch.nn.Module()
    from vllm.model_executor.model_loader import ipc_weight_cache_loader
    monkeypatch.setattr(ipc_weight_cache_loader, "get_current_device_uuid", lambda: "cpu-test")
    monkeypatch.setattr(daemon, "get_current_device_uuid", lambda: "cpu-test")
    exports = []
    monkeypatch.setattr(daemon, "export_entries", lambda m: (exports.append(m) or {}, {}))
    group = NS(world_size=1, rank_in_group=0)
    for fn in ("get_dp_group", "get_pp_group"):
        monkeypatch.setattr(ipc_loader, fn, lambda: group)
    monkeypatch.setattr(ipc_loader, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ipc_loader, "get_tensor_model_parallel_rank", lambda: 0)
    parallel = NS(enable_expert_parallel=False, expert_placement_strategy="linear")
    loader = ipc_loader.IpcModelLoader(LoadConfig(
        load_format="ipc_cache", model_loader_extra_config={"mode": "copy", "fallback": False}
    ))
    loader._config = NS(engram_config=None, use_v2_model_runner=False, attention_config=NS(indexer_kv_dtype="auto"))
    connect, threads = _serve_one(owner._handle_connection)
    monkeypatch.setattr(loader, "_connect", connect)
    state = loader._fetch_entries(cfg, cache, parallel, kernel)
    assert state.daemon_generation == owner.generation
    assert len(threads) == 2 and exports == [owner.model]
    assert loader._cache_key == owner.cache_key
    torch.save({"w": torch.zeros(3)}, tmp_path / "next")
    (tmp_path / "next").replace(tmp_path / "model.pt")
    with pytest.raises(CacheConfigMismatchError, match="Checkpoint changed"):
        loader.load_weights(owner.model, cfg)
    assert len(threads) == 2
    for reload in (False, True):
        with pytest.raises(CacheConfigMismatchError, match="checkpoint"):
            loader._fetch_entries(cfg, cache, parallel, kernel, is_reload=reload)
    assert exports == [owner.model]
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
