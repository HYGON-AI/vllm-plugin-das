# SPDX-License-Identifier: Apache-2.0
"""Test interleaved row order and the TP collective contract without a device."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


@pytest.fixture(scope="module")
def tp():
    path = (Path(__file__).resolve().parents[2] /
            "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/indexpool_tp.py")
    spec = importlib.util.spec_from_file_location("tp_indexpool_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_include_short_prefix_and_restore_every_row(tp):
    rows = torch.arange(8192, dtype=torch.int32)
    ids = rows[:, None].expand(-1, 511)
    pieces = [tp.shard_rows(ids, rank) for rank in range(4)]
    gathered = torch.cat(pieces)
    for rank, local in enumerate(pieces):
        assert local.shape == (2048, 511)
        assert torch.equal(local[:, 0], rows[(rows // 128) % 4 == rank])
        assert local.is_contiguous()
        seen = []

        def gather(x, dim):
            assert x.is_contiguous() and x.dtype == torch.int32
            assert torch.equal(x, local)
            seen.append(dim)
            return gathered

        for scores in (local, ids.long()):
            assert torch.equal(tp.share_selection(scores, rank, gather), ids)
        assert seen == [0, 0]


@pytest.mark.parametrize("n", [1, 6, 768, 8191, 8192, 8193])
@pytest.mark.parametrize("width", [1984, 2048, 2112, 2176, 2240, 2304, 2320, 2368, 16896])
def test_geometry(tp, n, width):
    assert not tp.use_shared_rows(False, n, width)
    expected = n == 8192 and width in (2048, 2112, 2176, 2240, 2304)
    assert tp.use_shared_rows(True, n, width) == expected


def test_eligibility(tp):
    cfg = NS(additional_config=dict(hyv4_flash_share_indexpool=True,
                                    _hcu_hyv4_sp_prefill_v3=True))
    idx = [NS(_deepgemm_scorer=object(), use_mx_scales=False, num_heads=16,
              ratio=4, group_budget=511, logits_budget=8192*2304) for _ in range(12)]
    assert tp.eligible(idx, cfg)
    assert not tp.eligible(idx, NS(additional_config=NS(compute_hash=lambda: "custom")))
    stale = NS(additional_config=dict(hyv4_flash_share_indexpool=True,
                                      _hcu_hyv4_sp_prefill_v2=True))
    assert not tp.eligible(idx, stale)
    assert not tp.eligible(idx[1:], cfg)
    for key in cfg.additional_config:
        opts = {**cfg.additional_config, key: False}
        assert not tp.eligible(idx, NS(additional_config=opts))
    for key, v in dict(_deepgemm_scorer=None, num_heads=8, use_mx_scales=True,
                       ratio=8, group_budget=127, logits_budget=8192*2304-1).items():
        bad = NS(**{**vars(idx[-1]), key: v})
        assert not tp.eligible(idx[:-1] + [bad], cfg)
