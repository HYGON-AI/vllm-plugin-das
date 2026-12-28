# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_hcu.gfx936_fusions.attention import prompt_pack as adapter


class Missing(RuntimeError):
    pass


def test_optional_pack_only_wraps_known_abi(monkeypatch):
    other = SimpleNamespace(hash="other")
    assert adapter.with_prompt_fallback(other) is other
    aot = SimpleNamespace(BinaryUnavailable=Missing)
    monkeypatch.setitem(sys.modules, "vllm_hcu.gfx936_fusions.aot", aot)
    wrapped = adapter.with_prompt_fallback(SimpleNamespace(hash=adapter._PACK_ABI))
    assert isinstance(wrapped, adapter._PromptPack)
    assert adapter.with_prompt_fallback(wrapped) is wrapped


def test_pack_keeps_binary_first_and_only_handles_pure_misses(monkeypatch):
    binary, fallback = Mock(return_value="binary"), Mock(return_value="source")
    source = SimpleNamespace(pack_prompt={1: fallback})
    monkeypatch.setitem(sys.modules, "vllm_hcu.ops.qwen_prompt_pack", source)
    launch = adapter._PromptPack({1: binary}, Missing)[1]
    args = [0] * 20
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert launch(*args) == "binary"
    binary.side_effect = ValueError("bad launch")
    with pytest.raises(ValueError, match="bad launch"):
        launch(*args)
    binary.side_effect = Missing()
    with pytest.raises(Missing):
        launch(*args[:10])
    args[9] = 1
    with pytest.raises(Missing):
        launch(*args)
    args[9] = 0
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(Missing):
        launch(*args)
    fallback.assert_not_called()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert launch(*args, num_warps=4) == "source"
    fallback.assert_called_once_with(*args, num_warps=4)
