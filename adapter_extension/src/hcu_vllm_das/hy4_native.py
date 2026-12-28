# SPDX-License-Identifier: Apache-2.0
"""Validate upstream HY4 ownership without installing the 0.33 wrappers."""
import os
from threading import RLock

from packaging.version import InvalidVersion, Version

_lock = RLock()
_owners = None


def _after_fork():
    global _lock
    _lock = RLock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)


def supported(context):
    try:
        version = Version(getattr(context, "vllm_version", None) or "0")
    except InvalidVersion:
        return False
    return (version.epoch == 0 and version.release == (0, 36, 0)
            and not version.is_prerelease and version.post is None)


def _bindings():
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.models.hy_v4.dfly_config import HYV4DFlySpeculatorConfig
    from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig
    from vllm.v1.worker.gpu import spec_decode
    from vllm.v1.hisparse import runtime

    entries = []
    for name in ('HYV4FlashForCausalLM', 'HYV4FlashVLForConditionalGeneration'):
        entry = ModelRegistry.models.get(name)
        if (getattr(entry, 'module_name', None) != 'vllm.models.hy_v4_flash'
                or getattr(entry, 'class_name', None) != name):
            raise RuntimeError('HY4 Core model owner changed: ' + name)
        entries.append((name, entry))
    if not issubclass(HYV4FlashDFlySpeculatorConfig, HYV4DFlySpeculatorConfig):
        raise RuntimeError('Invalid HYV4 Flash DFly configuration')
    return entries + [
        ('DFly', HYV4DFlySpeculatorConfig),
        ('Flash DFly', HYV4FlashDFlySpeculatorConfig),
        ('init_speculator', spec_decode.init_speculator),
        ('resolve_residency', runtime.HiSparseCacheHandle.resolve_residency),
        ('gather_prefill_cache', runtime.HiSparseRuntime.gather_prefill_cache),
    ]


def activate():
    global _owners
    with _lock:
        if _owners is None:
            _owners = os.getpid(), _bindings()
        check_health()


def check_health():
    with _lock:
        if not _owners or _owners[0] != os.getpid():
            raise RuntimeError('HY4 Core requires current-process activation')
        for (name, expected), (_, actual) in zip(_owners[1], _bindings(), strict=True):
            if actual is not expected:
                raise RuntimeError('HY4 Core owner changed: ' + name)
