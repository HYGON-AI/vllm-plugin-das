# SPDX-License-Identifier: Apache-2.0
"""Keep native 0.36 IPC transport and tensor reconstruction for partitioned models."""
from vllm.model_executor.model_loader.ipc_weight_cache_loader import IpcWeightCacheLoader
from vllm.preload.ipc_backends.serial_utils import recv_msg, send_msg
from vllm.preload.protocol import CacheConfigMismatchError
from hcu_adapter.infra.native_namespace import bind_native


def request_partition(loader, key, command, partition, *, verify=None, **fields):
    """Add placement checks without replacing Core's handle validation or import."""
    def send(conn, request):
        if request.get("cmd") != "get_state":
            raise RuntimeError("Unexpected vLLM weight cache request")
        send_msg(conn, dict(request, cmd=command, partition=partition, is_reload=False, **fields))

    def receive(conn):
        response = recv_msg(conn)
        if response.get("status") == "ok":
            if not response.get("gpu_uuid"):
                raise CacheConfigMismatchError("Partition daemon omitted the device UUID")
            if verify is not None:
                verify(response)
        return response

    fetch = bind_native(IpcWeightCacheLoader._request_state_once,
                        {"send_msg": send, "recv_msg": receive})
    return fetch(loader, key)
