# SPDX-License-Identifier: Apache-2.0
"""Register the installed gfx936 providers once, including combined builds."""

from importlib import import_module
from importlib.util import find_spec
import logging
import os
from types import ModuleType

from vllm_hcu.platforms import envs as henvs


def _require_custom_ops() -> None:
    # A target module may first be imported long after registration.
    if not henvs.optional_custom_op_enabled():
        from vllm_hcu.patch.import_coordinator import OptionalPatchUnavailable

        raise OptionalPatchUnavailable("HCU custom ops disabled before gfx936 installation")


def _available(name: str) -> bool:
    # Each feature can ship independently. Only probe immediate children,
    # without importing device code or accepting a broken provider as absent.
    # A branch switch may leave an empty namespace directory with bytecode.
    spec = find_spec(f"{__name__}.{name}")
    return spec is not None and spec.origin is not None


def _install_flash_geometry(module: ModuleType) -> None:
    _require_custom_ops()
    import_module(".attention.dispatch", __name__).install_hcu_metadata(module)


def _install_marlin_bridge(module: ModuleType) -> None:
    _require_custom_ops()
    import_module(".moe.dispatch", __name__).install(module)


def _install_model_fusions(module: ModuleType) -> None:
    _require_custom_ops()
    from .model import install

    installers = []
    for provider in ("gdn", "moe.reduction", "vision"):
        if _available(provider.partition(".")[0]):
            installers.append(import_module(f".{provider}", __name__).install)
    install(module, installers)


def _register_callbacks() -> None:
    from vllm_hcu.patch.import_coordinator import IMPORT_COORDINATOR

    callbacks = []
    if _available("attention"):
        callbacks.append(("vllm_hcu.v1.attention.backends.flash_attn", _install_flash_geometry))
    if _available("moe"):
        callbacks.append(("aiter.fused_moe_c", _install_marlin_bridge))
    callbacks.append(("vllm.model_executor.models.qwen3_5", _install_model_fusions))

    with IMPORT_COORDINATOR.registration_batch():
        IMPORT_COORDINATOR.install()
        for target, callback in callbacks:
            IMPORT_COORDINATOR.register_callback(
                f"gfx936_fusions.{callback.__name__}", target, callback
            )


def activate() -> None:
    if not henvs.optional_custom_op_enabled():
        return
    from vllm_hcu.patch.runtime_state import PATCH_REGISTRY

    from . import aot

    patch_id = "gfx936_fusions.bootstrap"
    PATCH_REGISTRY.declare(patch_id, ("vllm_hcu.gfx936_fusions",))
    if not PATCH_REGISTRY.begin(patch_id):
        return
    previous = os.environ.get("TRITON_CACHE_DIR")
    published = None
    try:
        # Only skip before any import callback can modify a live module.
        try:
            published = aot.install()
        except (aot.BinaryUnavailable, OSError) as error:
            reason = f"Skipping gfx936 fusions: {error}"
            PATCH_REGISTRY.mark_skipped(patch_id, reason)
            logging.getLogger(__name__).warning(reason)
            return
        _register_callbacks()
    except BaseException as error:
        if published is not None and os.environ.get("TRITON_CACHE_DIR") == published:
            if previous is None:
                del os.environ["TRITON_CACHE_DIR"]
            else:
                os.environ["TRITON_CACHE_DIR"] = previous
        PATCH_REGISTRY.mark_failed(patch_id, error)
        raise
    PATCH_REGISTRY.mark_applied(patch_id)
