# SPDX-License-Identifier: Apache-2.0
"""Exercise reader admission without a device, native code or a live service."""

from unittest.mock import Mock

import pytest
import torch


def test_reader_load_requires_verified_binary(tmp_path, monkeypatch):
    from hcu_vllm_das.attention import qwen4_g8_reader as g8

    path = tmp_path / "reader.so"
    path.write_bytes(b"untested")
    monkeypatch.delenv("QSA_PAGED_DECODE_SPLITS", raising=False)
    with pytest.raises(ValueError, match="SPLITS"):
        g8.load(str(path))
    monkeypatch.setenv("QSA_PAGED_DECODE_SPLITS", "1")
    with pytest.raises(ValueError, match="absolute path"):
        g8.load("reader.so")
    with pytest.raises(ValueError, match="SHA256"):
        g8.load(str(path))


def test_reader_policy_and_fallback(monkeypatch):
    from hcu_vllm_das.attention import qwen4_g8_reader as g8

    monkeypatch.delenv("DAS_QWEN4_PLAN2_RECEIPTS", raising=False)
    reader = Mock()
    packed = torch.empty((2, 2, 2144, 512), device="meta", dtype=torch.uint8)
    key, value = packed.transpose(1, 2).split(256, -1)

    def run(rows, length=4, heads=16, width=2051, v=value):
        query = torch.empty((rows, heads, 256), device="meta", dtype=torch.bfloat16)
        indices = torch.empty((rows, width), device="meta", dtype=torch.int32)
        return g8.dispatch(reader, query, key, v, indices, None, None, query, None, None, length)

    for rows in (0, 20, 40, 44, 92, 132, 256):
        assert not run(rows)
    assert not run(124, length=5)
    assert not run(124, length=None)
    assert not run(124, heads=8)
    assert not run(124, width=1024)
    assert not run(124, v=key)
    reader.forward.assert_not_called()
    reader.policy.return_value = (4, 1)
    assert run(124)
    assert run(128)
    reader.policy.return_value = (2, 4)
    assert run(120)
    with pytest.raises(RuntimeError, match="dispatch mismatch"):
        run(124)
    assert reader.forward.call_count == 4
