# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the LightOp indexer clean-logits injection.

Contract (from the 2026-11-21 128k trace: 648 x ~1.097 ms clamps between
``deepgemm::paged_mqa_logits_fp8`` and ``topKPerRowDecode``):

* a DECODE call that omits ``clean_logits`` gets ``False`` injected (skip the
  clamp) -- this is the wheel's ``rocm_aiter_mla_sparse`` decode call site;
* an explicit ``clean_logits=...`` is never overwritten;
* prefill calls (``is_prefill=True``) keep the stock default;
* ``VLLM_HCU_INDEXER_DECODE_CLEAN_LOGITS=1`` restores the legacy ``True``;
* the wrapper is idempotent and signature-preserving.
"""

from __future__ import annotations

import inspect
import sys
import types

import pytest

from vllm_hcu.patch.platform.core_fix import (
    patch_lightop_indexer_clean_logits as patch,
)


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(
        self,
        q,
        fused_kv_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        clean_logits=True,
        is_prefill=False,
    ):
        self.calls.append(dict(clean_logits=clean_logits, is_prefill=is_prefill))
        return "logits"


def _install(monkeypatch):
    recorder = _Recorder()
    fake = types.ModuleType(patch.TARGET_MODULE)
    fake.paged_mqa_logits = recorder
    monkeypatch.setitem(sys.modules, patch.TARGET_MODULE, fake)
    monkeypatch.delenv(patch._ENV, raising=False)
    assert patch.apply_to_module(fake) is True
    return fake, recorder


def _decode_call_args():
    return (object(), object(), object(), object(), object(), object(), 4096)


def test_decode_call_without_flag_injects_false(monkeypatch):
    fake, recorder = _install(monkeypatch)
    out = fake.paged_mqa_logits(*_decode_call_args())
    assert out == "logits"
    assert recorder.calls[-1]["clean_logits"] is False
    assert recorder.calls[-1]["is_prefill"] is False


def test_platform_dispatch_registers_and_applies_decode_cleaning_patch(monkeypatch):
    """A patch file alone is insufficient: the startup dispatcher must arm it."""
    from vllm_hcu.patch.platform import core_fix

    recorder = _Recorder()
    fake = types.ModuleType(patch.TARGET_MODULE)
    fake.paged_mqa_logits = recorder
    monkeypatch.setitem(sys.modules, patch.TARGET_MODULE, fake)
    monkeypatch.delenv(patch._ENV, raising=False)
    monkeypatch.setattr(core_fix.patch_layer_name, "arm_partial_import_bridge", lambda: None)
    monkeypatch.setattr(core_fix.patch_engine_args, "arm_partial_import_bridge", lambda: None)
    monkeypatch.setattr(
        core_fix.patch_hisparse_wheel_bridge, "arm_factory_callback", lambda _: None
    )
    callbacks = {}

    class Coordinator:
        def register_callback(self, patch_id, module_name, callback, *, targets):
            callbacks[patch_id] = (module_name, callback)

    core_fix.register_platform_core_callbacks(Coordinator())
    module_name, callback = callbacks[patch.PATCH_ID]
    assert module_name == patch.TARGET_MODULE
    assert callback(fake) is True
    assert getattr(fake.paged_mqa_logits, patch._WRAPPER, False)
    fake.paged_mqa_logits(*_decode_call_args())
    assert recorder.calls[-1]["clean_logits"] is False


def test_explicit_flag_is_never_overwritten(monkeypatch):
    fake, recorder = _install(monkeypatch)
    fake.paged_mqa_logits(*_decode_call_args(), clean_logits=True)
    assert recorder.calls[-1]["clean_logits"] is True
    fake.paged_mqa_logits(*(_decode_call_args() + (False,)))
    assert recorder.calls[-1]["clean_logits"] is False


def test_prefill_call_keeps_stock_default(monkeypatch):
    fake, recorder = _install(monkeypatch)
    fake.paged_mqa_logits(*_decode_call_args(), is_prefill=True)
    assert recorder.calls[-1]["clean_logits"] is True  # untouched stock default
    fake.paged_mqa_logits(*(_decode_call_args() + (True, True)))
    assert recorder.calls[-1]["clean_logits"] is True


def test_env_restores_legacy_cleaning(monkeypatch):
    fake, recorder = _install(monkeypatch)
    monkeypatch.setenv(patch._ENV, "1")
    fake.paged_mqa_logits(*_decode_call_args())
    assert recorder.calls[-1]["clean_logits"] is True


def test_apply_is_idempotent_and_signature_preserved(monkeypatch):
    fake, _ = _install(monkeypatch)
    assert patch.apply_to_module(fake) is False
    wrapper = fake.paged_mqa_logits
    assert getattr(wrapper, patch._WRAPPER, False)
    params = list(inspect.signature(wrapper.__wrapped__).parameters)
    assert params == [
        "q",
        "fused_kv_cache",
        "weights",
        "context_lens",
        "block_table",
        "schedule_meta",
        "max_context_len",
        "clean_logits",
        "is_prefill",
    ]
