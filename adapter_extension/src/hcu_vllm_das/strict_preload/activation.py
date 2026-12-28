# SPDX-License-Identifier: Apache-2.0
"""Publish the paired HCU producer and loader on explicit request only."""
from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec
from hcu_adapter.infra.runtime_lifecycle import ProcessLocalLifecycle

ENTRY = "das_hcu_strict_preload"
CAPABILITY = "hcu-strict-preload"
_lifecycle = ProcessLocalLifecycle(runtime_action=ENTRY, error_type=ExtensionCommitError)
_publication = None


def _shared(model):
    return getattr(model, "_hcu_ipc_generation", None) is not None


def _overlaps_shared_weights(model, other):
    # A private speculative draft can borrow the target embedding or head.
    if model is None or not _shared(other):
        return False
    from itertools import chain

    def storages(module):
        for tensor in chain(module.parameters(), module.buffers()):
            if not tensor.is_meta and tensor.numel():
                yield tensor.untyped_storage()

    shared = set(storages(other))
    return any(storage in shared for storage in storages(model))


def _guard_shared_weights(context):
    """Protect the loaded model even after load config overrides."""
    worker = context.worker
    runner = getattr(worker, "model_runner", worker)
    get_target = getattr(runner, "get_model", None)
    get_draft = getattr(runner, "get_draft_model", None)
    target = get_target() if get_target else getattr(runner, "model", None)
    draft = get_draft() if get_draft else None
    # Core can temporarily swap a quantized draft head for its source head
    # during transfer. That source may live on the shared target.
    speculative = getattr(worker, "speculative_config", None)
    if context.role == "draft":
        model = draft
        if _shared(target) and getattr(speculative, "draft_lm_head_quantization", None):
            raise RuntimeError("Cannot update draft heads backed by a zero_copy IPC target")
    else:
        model = target
        if context.operation == "start_weight_update":
            engine = getattr(worker, "weight_transfer_engine", None)
            engine_model = getattr(engine, "model", None)
            if engine_model is not None:
                model = engine_model
    if _shared(model) or any(
        _overlaps_shared_weights(model, other) for other in (target, draft)
        if other is not model
    ):
        raise RuntimeError(
            "Cannot update shared zero_copy IPC weights in place. "
            "Use copy mode or load a private model from disk."
        )
    if hasattr(model, "_hcu_ipc_layout") or hasattr(model, "_hcu_ipc_quant_layout"):
        from .ipc_loader import check_worker_layout

        # Match Core's _set_draft_weight_update_target. The transfer engine
        # still points at the target when the Adapter invokes this guard.
        runtime = worker.vllm_config
        if context.role == "draft":
            config = getattr(speculative, "draft_model_config", None)
            if config is None:
                raise RuntimeError("Missing draft model config before IPC weight update")
            # Match the kernel configuration Core used to build the draft.
            runtime = speculative.apply_draft_overrides(runtime)
        else:
            config = runtime.model_config
        check_worker_layout(model, runtime, config)


def check_health():
    _lifecycle.require_runtime_healthy()
    if _publication is None:
        raise RuntimeError("Strict preload is inactive")
    registry, loader, factory, bridge = _publication
    try:
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not loader:
            raise RuntimeError("ipc_cache changed owner")
        bridge.check_provider(factory)
        from .model import check_ple_owner

        check_ple_owner()
    except Exception as error:
        raise ExtensionCommitError("Inconsistent strict preload registration") from error


def activate(context):
    if (ENTRY not in context.requested_extensions
            and CAPABILITY not in context.requested_capabilities):
        raise RuntimeError("Strict preload requires an explicit request")

    from ..extension import _require_vllm_release_line

    _lifecycle.require_runtime_healthy()
    _require_vllm_release_line(context.vllm_version)
    from hcu_adapter.bridges import vllm_preload as bridge
    from hcu_adapter.bridges.vllm_model_load import register_model_mutation_guard
    from vllm.model_executor import model_loader as registry
    from vllm.model_executor.model_loader import ipc_weight_cache_loader as ipc_loader
    from vllm.preload import protocol

    from .daemon import WeightCacheDaemon
    from .ipc_loader import IpcModelLoader

    if _publication is None:
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not ipc_loader.IpcWeightCacheLoader:
            raise RuntimeError("Foreign ipc_cache loader")
        if "daemon_generation" in protocol.WeightCacheState._fields:
            raise RuntimeError("HCU strict preload requires the stock 0.36 IPC protocol")

    def publish():
        global _publication
        if _publication is not None:
            check_health()
            return
        if registry._LOAD_FORMAT_TO_MODEL_LOADER.get("ipc_cache") is not ipc_loader.IpcWeightCacheLoader:
            raise RuntimeError("ipc_cache changed during activation")
        try:
            register_model_mutation_guard(ENTRY, _guard_shared_weights)
            bridge.register_provider(WeightCacheDaemon)
            # Core's draft routing and external-memory accounting use this
            # exact format, so the explicitly selected pair retains its name.
            registry.register_model_loader("ipc_cache")(IpcModelLoader)
            _publication = registry, IpcModelLoader, WeightCacheDaemon, bridge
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
