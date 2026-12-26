# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in for MiniMax DP8 decode and strict dual-role preload."""
import os
from threading import RLock
from packaging.version import Version
from hcu_adapter.extensions import ExtensionSpec,ExtensionCommitError

ENTRY="minimax31_decode"
_lock=RLock()
_pid=os.getpid()
_published=False
_failed=False
_draft_record=None


def _native_draft(registry):
    entry = registry.models.get("DSparkMiniMaxDraftModel")
    if (getattr(entry, "module_name", None), getattr(entry, "class_name", None)) != (
        "vllm.models.minimax_m3.common.dspark", "MiniMaxM3DSparkForCausalLM",
    ):
        raise RuntimeError("missing or foreign MiniMax DSpark registration")
    return entry


def check_health():
    if os.getpid()!=_pid or _failed or not _published:
        raise ExtensionCommitError("MiniMax decode owner is not healthy in this process")
    from .minimax31_decode import check_health as model_health
    model_health()
    from .minimax31_decode_ipc import LOAD_FORMAT,DecodeIpcLoader
    from vllm.model_executor.model_loader import _LOAD_FORMAT_TO_MODEL_LOADER
    if _LOAD_FORMAT_TO_MODEL_LOADER.get(LOAD_FORMAT) is not DecodeIpcLoader:
        raise ExtensionCommitError("MiniMax decode loader ownership drift")
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.model_executor.layers import quantization
    from ..quantization.minimax31_draft import MiniMax31DraftInt8Config
    if (ModelRegistry.models.get('DSparkMiniMaxDraftModel') is not _draft_record or
            quantization._CUSTOMIZED_METHOD_TO_QUANT_CONFIG.get('minimax31_dspark_int8') is not MiniMax31DraftInt8Config):
        raise ExtensionCommitError('MiniMax draft model/quantization ownership drift')


def activate(context):
    global _published,_failed,_draft_record
    if os.getpid()!=_pid:
        raise ExtensionCommitError("MiniMax decode owner inherited across fork; use spawn")
    with _lock:
        if _failed:
            raise ExtensionCommitError("MiniMax decode activation previously failed")
        if _published:
            check_health();return
        if ENTRY not in context.requested_extensions and "minimax31-decode" not in context.requested_capabilities:
            raise RuntimeError("MiniMax decode requires explicit selection")
        version = Version(context.vllm_version or "0")
        if version.epoch or version.release[:2] != (0, 36):
            raise RuntimeError("MiniMax decode requires vLLM 0.36")
        from ..quantization.minimax31_activation import check_health as quant_health
        quant_health()
        from .minimax31_decode_ipc import register_loader
        from .minimax31_decode import install
        from vllm.model_executor.models.registry import ModelRegistry
        from vllm.model_executor.layers import quantization
        from ..quantization.minimax31_draft import MiniMax31DraftInt8Config
        # Core owns the model, config conversion and speculative method.
        # Register only the HCU checkpoint format.
        _draft_record = _native_draft(ModelRegistry)
        if 'minimax31_dspark_int8' in quantization.QUANTIZATION_METHODS:
            raise RuntimeError('foreign MiniMax DSpark quantization registration')
        try:
            quantization.register_quantization_config('minimax31_dspark_int8')(MiniMax31DraftInt8Config)
            register_loader()
            install()
            _published=True
            check_health()
        except BaseException as exc:
            _failed=True
            raise ExtensionCommitError("MiniMax decode failed after publication began") from exc


def extension_spec():
    return ExtensionSpec(name=ENTRY,api_version=1,priority=50,
        capabilities=frozenset({"minimax31-decode"}),activate=activate,check_health=check_health)
