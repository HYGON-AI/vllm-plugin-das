# SPDX-License-Identifier: Apache-2.0
"""Publish the paired HCU producer and loader on explicit request only."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from hcu_adapter.infra.runtime_lifecycle import ProcessLocalLifecycle

ENTRY = "das_hcu_strict_preload"
CAPABILITY = "hcu-strict-preload"
_lifecycle = ProcessLocalLifecycle(runtime_action=ENTRY, error_type=ExtensionCommitError)
_publication = None


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("Strict preload is inactive")
    registry, loader, factory, bridge, moe = _publication
    try:
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not loader:
            raise RuntimeError("ipc_cache changed owner")
        bridge.check_provider(factory)
        moe.check_ipc_method()
        from .model import check_ple_owner

        check_ple_owner()
    except Exception as error:
        raise ExtensionCommitError("Inconsistent strict preload registration") from error


def activate(context):
    if (ENTRY not in context.requested_extensions
            and CAPABILITY not in context.requested_capabilities):
        raise RuntimeError("Strict preload requires an explicit request")

    from ..extension import _require_vllm_033_release_line

    _lifecycle.require_runtime_healthy()
    _require_vllm_033_release_line(context.vllm_version)
    from hcu_adapter.bridges import vllm_moe_aiter as moe, vllm_preload as bridge
    from vllm.model_executor import model_loader as registry
    from vllm.model_executor.model_loader.weight_cache import ipc_loader, protocol

    from .daemon import WeightCacheDaemon
    from .ipc_loader import IpcModelLoader

    if _publication is None:
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not ipc_loader.IpcModelLoader:
            raise RuntimeError("Foreign ipc_cache loader")
        if "daemon_generation" in protocol.WeightCacheState._fields:
            raise RuntimeError("HCU strict preload requires the stock 0.33 IPC protocol")
        moe.check_ipc_slot()

    def publish():
        global _publication
        if _publication is not None:
            check_health()
            return
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not ipc_loader.IpcModelLoader:
            raise RuntimeError("ipc_cache changed during activation")
        try:
            bridge.register_provider(WeightCacheDaemon)
            moe.install_ipc_method()
            # Core's draft routing and external-memory accounting use this
            # exact format, so the explicitly selected pair retains its name.
            registry.register_model_loader("ipc_cache")(IpcModelLoader)
            _publication = registry, IpcModelLoader, WeightCacheDaemon, bridge, moe
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("Strict preload publication failed") from error

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY, api_version=1, priority=55,
        capabilities=frozenset({CAPABILITY}), activate=activate, check_health=check_health,
    )
