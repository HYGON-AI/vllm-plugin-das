# SPDX-License-Identifier: Apache-2.0
"""Explicit PCP8/EP8 strict IPC transport on top of guarded vLLM primitives.

The PCP command cannot be served by an ordinary native daemon: both the
supplemental rank identity and the unchanged native WeightCacheKey must
match before the native exporter is invoked.
"""
from dataclasses import asdict
import gc
import hashlib
import inspect
import json

from vllm.config import set_current_vllm_config
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized, get_ep_group, get_pcp_group,
    get_world_group, init_distributed_environment,
)
from vllm.model_executor.model_loader import register_model_loader
from vllm.preload.daemon import WeightCacheDaemon
from vllm.preload.utils import collect_tensors, exported_weight_bytes, export_model_attrs
from vllm.preload.ipc_backends.base import StorageRecord
from vllm.preload.weight_seed.utils import build_manifest
from .minimax31_ipc_common import request_partition
from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader as IpcModelLoader
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import (
    WeightCacheState, get_current_device_uuid, hash_rope_parameters,
)
from vllm.platforms import current_platform
import torch

from .minimax31_preload import (
    mismatched_partition_fields, partition_identity, validate_parallel_config, require_extensions,
)

LOAD_FORMAT = "minimax31_pcp_ep_ipc"
COMMAND = "get_minimax31_pcp_ep_state"
_GUARDS = {
    (IpcModelLoader, "_request_state_once"): "08634ee7653a07ca93c209e958220ba60dee8d434ef72ac8af62e8d81e625c75",
    (WeightCacheDaemon, "_export_state"): "6e6ed5edf4d13e2da6ca7f273aeefd962884fd651439f35f59551967b0f67784",
    (WeightCacheDaemon, "__init__"): "056e037b3c1a75a60cab305e2fb4c552ea7b51a36fda230e2e2a1dcac6612e26",
    (WeightCacheDaemon, "load_model"): "4f66ea1594581696737a512771527fa97d57ca972e571f471971bd0da31e4164",
    (WeightCacheDaemon, "_handle_get_state"): "cc551ae1c41cde5dd89f9857483abf74ec02078aa0f31bf622574e550e5d170d",
    (WeightCacheDaemon, "serve_forever"): "5fdd52ff6bf92ff190d4f68046a214b8da3e942f144d28edbc62a3caee289d99",
    (IpcModelLoader, "__init__"): "087870e9b2218fe7dea66ad547a23456f0a98a04a1a9e2a7258b9344e9d0e44e",
    (IpcModelLoader, "load_model"): "fb5f89fbe3b6be98e64b6b44081d933e319a06cd5b6660a0f9124a35cf1cae70",
    (IpcModelLoader, "_fetch_state"): "29e35bada6ae8d630fb66d397f13d5abd85e65cd714a1d5c33c1bd5e2b86ebcc",
    (IpcModelLoader, "_request_state"): "bf1a85206d8eabdd7d9e367c483fa34759828d1de74aa848220e6fe403e6baa3",
    (IpcModelLoader, "_build_model"): "71743f20938cf9744cd23b16382804053515dae558bb99bc5d5dad04eb5b1db5",
}


def require_core_contract():
    for (cls, name), expected in _GUARDS.items():
        try:
            actual = hashlib.sha256(inspect.getsource(getattr(cls, name)).encode()).hexdigest()
        except (OSError, TypeError) as exc:
            raise RuntimeError("cannot inspect guarded core IPC seam") from exc
        if actual != expected:
            raise RuntimeError("unsupported core IPC seam: %s.%s" % (cls.__name__, name))


def model_weight_contract_sha256(model_config):
    quant = getattr(model_config.hf_config, "quantization_config", None)
    if not isinstance(quant, dict):
        raise ValueError("explicit MiniMax quantization identity required")
    identity = quant.get("hcu_weight_cache_identity")
    if not isinstance(identity, dict):
        raise ValueError("PCP/EP requires an audited weight identity")
    if identity.get("schema") == "minimax31-wheel-weight-contract-v3":
        # Task-provided verifier checks the live installed wheel, source,
        # producer config and sidecar before a PCP/EP request is made.
        from wheel_runtime_guard import verify_wheel_producer_identity
        verify_wheel_producer_identity(model_config, identity)
    elif identity.get("schema") != "minimax31-weight-contract-v2":
        raise ValueError("PCP/EP requires an audited v2 or wheel-v3 identity")
    data = json.dumps(identity, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def live_partition(config, model_config):
    validate_parallel_config(config)
    world, pcp, ep = get_world_group(), get_pcp_group(), get_ep_group()
    if (world.world_size != 8 or pcp.world_size != 8 or ep.world_size != 8
            or pcp.rank_in_group != ep.rank_in_group
            or world.rank != pcp.rank_in_group
            or list(pcp.ranks) != list(range(8))
            or list(ep.ranks) != list(range(8))):
        raise ValueError("actual world/PCP/EP group members or rank differ")
    from .minimax31_static_contract import from_model_config
    return partition_identity(pcp.rank_in_group, get_current_device_uuid(),
                              model_weight_contract_sha256(model_config), from_model_config(model_config))


class MiniMax31PcpEpIpcLoader(IpcModelLoader):
    """Strict no-fallback loader using both PCP partition and native keys."""
    def __init__(self, load_config):
        require_core_contract()
        from vllm.config import replace
        extra = dict(load_config.model_loader_extra_config or {})
        self.mode = extra.pop("mode", "zero_copy")
        super().__init__(replace(load_config, model_loader_extra_config=extra))
        if self.fallback or self.mode != "zero_copy" or self.is_draft or self.socket_path:
            raise ValueError("PCP/EP IPC requires target zero_copy, fallback=false and per-device sockets")
        self._partition = None

    def load_model(self, vllm_config, model_config, prefix=""):
        from .minimax31_pcp import validate_scope
        require_extensions()
        validate_scope(vllm_config)
        from .minimax31_config import artifacts
        self._runtime_artifacts = artifacts(vllm_config)
        model = super().load_model(vllm_config, model_config, prefix=prefix)
        if hasattr(self, "_static_manifest"):
            from .minimax31_static_ipc import verify_mapped_model
            verify_mapped_model(model, self._static_manifest, self._runtime_artifacts.require("consumer_receipts"))
        return model

    def _fetch_state(self, vllm_config, model_config):
        self._partition = live_partition(vllm_config.parallel_config, model_config)
        return super()._fetch_state(vllm_config, model_config)

    def _request_state(self, cache_key, *, is_reload=False):
        if is_reload or self._partition is None:
            raise ValueError("PCP/EP identity must be established before IPC")
        partition = asdict(self._partition)
        if not hasattr(self._partition, "map_sha256"):
            return request_partition(self, cache_key, COMMAND, partition)

        from .minimax31_static_ipc import COMMAND as STATIC_COMMAND, expected_publication, verify_response
        expected = expected_publication(self._partition, self._runtime_artifacts.require("ready_manifest"))

        def verify(response):
            self._static_manifest = verify_response(response, expected, self._partition)

        return request_partition(self, cache_key, STATIC_COMMAND, partition,
                                 publication=expected, verify=verify)

    def load_weights(self, model, model_config):
        raise ValueError("PCP/EP in-place weight reload is unsupported")


class MiniMax31PcpEpDaemon(WeightCacheDaemon):
    """Single-rank producer; native export follows strict PCP partition check."""
    def __init__(self, vllm_config, global_rank, local_rank, distributed_init_method, socket_dir):
        require_core_contract()
        validate_parallel_config(vllm_config.parallel_config)
        if type(global_rank) is not int or not 0 <= global_rank < 8 or local_rank != global_rank:
            raise ValueError("single-node PCP global/local rank must match in [0, 8)")
        super().__init__(vllm_config, 0, local_rank, distributed_init_method, socket_dir)
        self.global_rank = global_rank
        self.world_size = 8
        self.vllm_config.parallel_config.rank = global_rank
        self._partition = None

    def load_model(self):
        torch.accelerator.set_device_index(self.device_index)
        init_distributed_environment(world_size=8, rank=self.global_rank,
             distributed_init_method=self.distributed_init_method, local_rank=self.device_index,
             backend=current_platform.dist_backend)
        with set_current_vllm_config(self.vllm_config):
            ensure_model_parallel_initialized(1, 1, 8, 1)
            self._partition = live_partition(self.vllm_config.parallel_config, self.model_config)
            if self._partition.pcp_rank != self.global_rank:
                raise ValueError("producer global rank disagrees with PCP group")
            self.model = self.get_model()
        self.loaded_rope_parameters_hash = hash_rope_parameters(self.model_config)
        gc.collect()
        torch.accelerator.empty_cache()

    def capture_state(self):
        # Static publication rechecks the live tensors after READY. Keep them
        # alive, with a single native storage record for all views of a tensor.
        if not hasattr(self._partition, "map_sha256"):
            return super().capture_state()
        if self.backend_name != "torch_ipc":
            raise ValueError("Static PCP weights require the torch_ipc backend")
        tensors, kinds, aliases = collect_tensors(self.model)
        manifest, stores = build_manifest(tensors, kinds)
        records = [StorageRecord(owner=storage, storage=storage) for storage in stores]
        self.state = WeightCacheState(manifest=manifest, storages=records,
                                     aliases=aliases, attrs=export_model_attrs(self.model))

    def _handle_connection(self, conn):
        request = recv_msg(conn)
        cmd = request.get("cmd") if isinstance(request, dict) else None
        from .minimax31_static_ipc import COMMAND as STATIC_COMMAND
        if cmd in (COMMAND, STATIC_COMMAND):
            if self._partition is None or request.get("is_reload") is not False:
                send_msg(conn, {"status": "error", "message": "PCP/EP partition not ready or reload unsupported"})
                return
            try:
                mismatch = mismatched_partition_fields(self._partition, request.get("partition"))
            except ValueError as exc:
                send_msg(conn, {"status": "error", "message": str(exc)})
                return
            if mismatch:
                send_msg(conn, {"status": "mismatch", "fields": list(mismatch)})
                return
            static=hasattr(self._partition,"map_sha256")
            if static != (cmd == STATIC_COMMAND):
                send_msg(conn,{"status":"mismatch","fields":["static_protocol"]})
                return
            if static:
                from .minimax31_static_ipc import serve_static
                serve_static(self,conn,request)
                return
            # The unchanged native method checks every native WeightCacheKey
            # field before it constructs or sends any IPC entries.
            self._handle_get_state(conn, request)
        elif cmd == "get_memory":
            send_msg(conn, {"status": "ok", "memory_bytes": exported_weight_bytes(self.state.storages)})
        elif cmd == "watch":
            self._handle_watch(conn)
        else:
            send_msg(conn, {"status": "error", "message": "unsupported strict PCP/EP command"})


_installed = False

def install_pcp_ep_ipc_loader():
    """Called by the explicit required minimax31_pcp_ep extension."""
    global _installed
    require_core_contract()
    if _installed:
        check_pcp_ep_ipc_health()
        return False
    from vllm.model_executor import model_loader
    if LOAD_FORMAT in model_loader._LOAD_FORMAT_TO_MODEL_LOADER:
        raise RuntimeError("PCP/EP loader name already owned")
    register_model_loader(LOAD_FORMAT)(MiniMax31PcpEpIpcLoader)
    _installed = True
    return True


def check_pcp_ep_ipc_health():
    """Fail closed if the registered loader is no longer ours."""
    from vllm.model_executor import model_loader
    require_core_contract()
    if not _installed or model_loader._LOAD_FORMAT_TO_MODEL_LOADER.get(LOAD_FORMAT) is not MiniMax31PcpEpIpcLoader:
        raise RuntimeError("PCP/EP IPC loader ownership changed")
