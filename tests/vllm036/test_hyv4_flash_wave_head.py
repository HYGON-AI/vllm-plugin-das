# SPDX-License-Identifier: Apache-2.0
"""Portable contracts for the gfx936 iHC, MoE and vocabulary projection providers."""

from unittest.mock import Mock
import pytest
import torch


@pytest.mark.parametrize(
    "rows,bm",
    [(0, 0), (1, 16), (16, 16), (17, 32), (32, 32), (33, 64), (768, 64), (769, 0)],
)
def test_vocabulary_tiles(rows, bm):
    from hcu_vllm_das.models.hy_v4_flash.head30 import tile

    shape = tile(rows)
    assert (shape[0] if shape else 0) == bm


def test_no_cpu_projection():
    from hcu_vllm_das.models.hy_v4_flash.head30 import _eligible

    assert not _eligible(
        object(), torch.empty(96, 3072, dtype=torch.bfloat16), torch.float32, None
    )


def test_pair():
    from hcu_vllm_das.models.hy_v4_flash.ep_prefill import _known_pair

    up = dict(MODE=11001104, selected_m_key=128, BLOCK_SIZE_M=16)
    down = dict(up, MODE=21201101)
    assert _known_pair(up, down, 128, 11001104)
    assert not _known_pair(dict(up, MODE=43), down, 128, 11001104)
    assert not _known_pair(up, dict(down, BLOCK_SIZE_M=8), 128, 11001104)
    assert not _known_pair(up, dict(down, selected_m_key=64), 128, 11001104)
    assert not _known_pair({}, down, 128, 11001104)


def test_no_cpu_wave(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import wave30

    monkeypatch.setattr(wave30, "operator", Mock())
    assert not wave30.supported(torch.empty(4), torch.empty(1))


def test_disabled_provider_uses_core(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import head30 as op

    constructor = Mock()
    monkeypatch.setattr(op, "LogitsProcessor", constructor)
    monkeypatch.setattr(op, "is_hcu_platform", lambda: True)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert op.make_processor(120832) is constructor.return_value
    constructor.assert_called_once_with(120832)


def test_window_layers_preserve_core_flash_cache_policy():
    from vllm.model_executor.layers.attention import MLAAttention
    from vllm.models.hy_v4_flash.amd.attention import HYV4FlashMLAAttention
    from hcu_vllm_das.models.hy_v4_flash import attention
    from hcu_vllm_das.models.hy_v4_flash.direct32 import DirectSWA

    non_window_cls = attention._mla_class(False, 16)
    assert issubclass(non_window_cls, HYV4FlashMLAAttention)
    assert issubclass(non_window_cls, attention._EncodedPcpMlaMixin)
    for heads, expected in ((32, HYV4FlashMLAAttention), (16, DirectSWA)):
        cls = attention._mla_class(True, heads)
        assert issubclass(cls, expected)
        assert issubclass(cls, HYV4FlashMLAAttention)
        assert issubclass(cls, attention._EncodedPcpMlaMixin)
        layer = cls.__new__(cls)
        layer.sliding_window = 128
        layer._check_sliding_window_kv_cache_dtype("fp8_ds_mla", "fp8_ds_mla")
        with pytest.raises(ValueError, match="Sliding-window MLA"):
            layer._check_sliding_window_kv_cache_dtype("nvfp4_ds_mla", "nvfp4_ds_mla")
    assert not MLAAttention.supports_fp8_ds_mla_sliding_window


@pytest.mark.parametrize("rows", [0, 1023, 8193])
def test_swa_rejects_ineligible_length_before_backend_lookup(rows):
    from types import SimpleNamespace
    from hcu_vllm_das.models.hy_v4_flash.direct32 import eligible

    q = SimpleNamespace(
        is_cuda=True, dtype=torch.bfloat16, ndim=3, shape=(rows, 16, 256)
    )
    assert not eligible(None, q, object(), None)


@pytest.mark.parametrize("actual,prefills", [(8191, 1), (8192, 0)])
def test_swa_rejects_padding_and_decode(actual, prefills):
    from types import SimpleNamespace
    from hcu_vllm_das.models.hy_v4_flash.direct32 import eligible

    q = SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        ndim=3,
        shape=(8192, 16, 256),
        is_contiguous=lambda: True,
    )
    meta = SimpleNamespace(num_actual_tokens=actual, num_prefills=prefills)
    assert not eligible(None, q, meta, None)
