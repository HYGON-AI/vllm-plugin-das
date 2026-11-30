# SPDX-License-Identifier: Apache-2.0
"""Optional GLM-5.3 preload-only quantization and loader registration."""

from threading import RLock
import os

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .extension import _require_vllm_033_release_line

CAPABILITY = "glm53-slimquant-preload"
_lock = RLock()
_publication = None
_native_cli_active = False
_failed = False


def _after_fork():
    global _lock
    _lock = RLock()


os.register_at_fork(after_in_child=_after_fork)


def check_health():
    with _lock:
        if _failed:
            raise ExtensionCommitError("GLM-5.3 preload provider is not healthy")
        if _native_cli_active:
            from .glm53_preload_cli import native_preload_cli_is_healthy

            if not native_preload_cli_is_healthy():
                raise ExtensionCommitError("GLM-5.3 native preload command changed owner")
            if _publication is None:
                # The parser hook is live; loader registration follows model selection.
                return
        if _publication is None:
            raise ExtensionCommitError("GLM-5.3 preload provider is not healthy")
        pid, quant_registry, loader_registry, config, loader, formats = _publication
        if (pid != os.getpid()
                or quant_registry.get_quantization_config(config.get_name()) is not config
                or any(loader_registry._LOAD_FORMAT_TO_MODEL_LOADER.get(fmt) is not loader
                       for fmt in formats)):
            raise ExtensionCommitError("GLM-5.3 preload registration changed owner")


def activate(context):
    global _native_cli_active
    _require_vllm_033_release_line(context.vllm_version)

    from .glm53_preload_cli import install_native_preload_cli, is_native_preload_parent

    native_cli = is_native_preload_parent()
    if not native_cli and CAPABILITY not in context.requested_capabilities:
        raise RuntimeError("GLM-5.3 preload is inactive outside the preload command")

    from .glm53_int8_reference_activation import (
        CAPABILITY as REFERENCE_CAPABILITY,
        PACKED_CAPABILITY,
    )

    if context.requested_capabilities & {REFERENCE_CAPABILITY, PACKED_CAPABILITY}:
        raise RuntimeError("GLM-5.3 preload and serving expert providers require separate processes")

    if native_cli:
        with _lock:
            install_native_preload_cli()
            _native_cli_active = True
        return
    register_preload_provider()


def register_preload_provider():
    global _publication, _failed
    from vllm.model_executor import model_loader
    from vllm.model_executor.layers import quantization

    from .quantization.glm53_preload import (
        PRELOAD_FORMATS,
        METHOD,
        Glm53PreloadConfig,
        Glm53PreloadLoader,
    )

    with _lock:
        if _failed:
            raise ExtensionCommitError("GLM-5.3 preload registration failed; restart the process")
        if _publication is not None:
            check_health()
            return
        if (METHOD in quantization.QUANTIZATION_METHODS
                or any(fmt in model_loader._LOAD_FORMAT_TO_MODEL_LOADER
                       for fmt in PRELOAD_FORMATS)):
            raise RuntimeError("foreign GLM-5.3 preload registry owner")
        try:
            quantization.register_quantization_config(METHOD)(Glm53PreloadConfig)
            for fmt in PRELOAD_FORMATS:
                model_loader.register_model_loader(fmt)(Glm53PreloadLoader)
            _publication = (os.getpid(), quantization, model_loader,
                            Glm53PreloadConfig, Glm53PreloadLoader, PRELOAD_FORMATS)
            check_health()
        except BaseException as error:
            _failed = True
            raise ExtensionCommitError("GLM-5.3 preload registry publication failed") from error


def extension_spec():
    return ExtensionSpec(
        name="glm53_slimquant_preload",
        api_version=1,
        priority=60,
        capabilities=frozenset({CAPABILITY}),
        activate=activate,
        check_health=check_health,
    )
