# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the metadata adapter's default and upstream fallbacks."""
from types import ModuleType, SimpleNamespace as NS

import pytest

from vllm_hcu.patch.worker.op_opt import (
    _kimi_k3_decode_metadata as fused,
    patch_kimi_k3_cpu_metadata as patch,
)


@pytest.mark.parametrize("case", [
    "default", "positional", "keyword", "disabled", "master_off", "prefix", "rejected", "unknown_keyword",
])
def test_metadata_adapter_preserves_native_fallback(monkeypatch, case):
    calls = []
    native_result = NS(num_prefills=0, spec_sequence_masks=None)
    fused_result = object()

    class Builder:
        def build(self, *args, **kwargs):
            calls.append(("native", args, kwargs))
            return native_result

        def _build_chunk_metadata(self, *args):
            return "native_chunk"

    def try_build(builder, common, accepted, drafts):
        calls.append(("fused", common, accepted, drafts))
        return None if case == "rejected" else fused_result

    target = ModuleType(patch.TARGET_MODULE)
    target.KimiK3ROCmKDAMetadataBuilder = Builder
    if case == "master_off":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        monkeypatch.setattr(fused, "decode_shape", lambda *a: pytest.fail("fused path entered"))
    else:
        monkeypatch.setattr(fused, "try_build", try_build)
    if case in ("default", "master_off"):
        monkeypatch.delenv("VLLM_HCU_K3_FUSED_DECODE_METADATA", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_K3_FUSED_DECODE_METADATA",
                           "0" if case == "disabled" else "1")
    assert patch.apply_to_module(target)
    assert not patch.apply_to_module(target)
    common, accepted, drafts = object(), object(), object()
    prefix = 64 if case == "prefix" else 0
    if case == "keyword":
        result = Builder().build(prefix, common, num_accepted_tokens=accepted,
                                 num_decode_draft_tokens_cpu=drafts, fast_build=True)
    else:
        kwargs = {"future_argument": True} if case == "unknown_keyword" else {}
        result = Builder().build(prefix, common, accepted, drafts, **kwargs)
    if case in ("default", "positional", "keyword"):
        assert result is fused_result
        assert calls == [("fused", common, accepted, drafts)]
    else:
        assert result is native_result
        assert calls[-1][0] == "native"
        assert calls[-1][1] == (prefix, common, accepted, drafts)
        assert len(calls) == (2 if case == "rejected" else 1)
