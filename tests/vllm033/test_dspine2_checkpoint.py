# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from hcu_vllm_das.dspine2 import ARCH, checkpoint


def config(size=2240, arch=ARCH):
    return NS(
        cache_config=NS(
            block_size=size, mamba_cache_mode="align", prefix_match_unit=32
        ),
        speculative_config=NS(
            method="dflash",
            num_speculative_tokens=7,
            draft_model_config=NS(hf_config=NS(architectures=[arch])),
        ),
        model_config=NS(hf_text_config=NS(indexer_compress_ratio=4)),
    )


@pytest.mark.parametrize(
    "size,alignment,expected", [(2240, 64, 2304), (2304, 64, 2304), (2208, None, 2208)]
)
def test_checkpoint_grid(size, alignment, expected):
    assert checkpoint._page_size(config(size), alignment) == expected


def test_only_dspine2_align():
    cfg = config()
    cfg.cache_config.mamba_cache_mode = "none"
    assert checkpoint._page_size(cfg, 64) == 2240
    assert checkpoint._page_size(config(arch="OtherDraft"), 64) == 2240


def test_native_padding_is_recomputed(monkeypatch):
    from vllm.model_executor.layers.mamba import abstract

    monkeypatch.setattr(
        abstract, "get_mamba_prefill_checkpoint_alignment", lambda cfg: 64
    )

    class Platform:
        calls = []

        @classmethod
        def _align_hybrid_block_size(cls, vllm_config, backend_cls):
            cache = vllm_config.cache_config
            cls.calls.append(cache.block_size)
            cache.mamba_block_size = cache.block_size
            cache.mamba_page_size_padded = cache.block_size * 512

    checkpoint.install(Platform)
    checkpoint.install(Platform)
    cfg = config()
    Platform._align_hybrid_block_size(cfg, None)
    assert Platform.calls == [2240, 2304]
    assert cfg.cache_config.mamba_page_size_padded == 2304 * 512
    assert cfg.cache_config.mamba_block_size == 2304
    Platform._align_hybrid_block_size(config(arch="OtherDraft"), None)
    assert Platform.calls == [2240, 2304, 2240]
