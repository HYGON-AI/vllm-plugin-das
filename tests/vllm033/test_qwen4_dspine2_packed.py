# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das.dspine2 import packed


@pytest.mark.parametrize("width", [4, 2048])
def test_packed_compaction_keeps_row_and_window(width):
    x = torch.arange(3 * width * 2 * 512).view(3, width, 2, 512)
    mask = torch.zeros(3, width, dtype=torch.bool)
    mask[0, 1] = True
    mask[2, [0, width - 1]] = True
    k, v, ids, counts = packed.compact(x, mask)
    assert counts.tolist() == [1, 0, 2]
    assert ids.dtype == counts.dtype == torch.int32
    assert ids.shape == (3, 2048)
    for i, count in enumerate(counts):
        ix = ids[i, :count].long()
        assert torch.equal(torch.cat((k[ix], v[ix]), -1), x[i, mask[i]])
        assert not ids[i, count:].any()


def test_packed_gdn_valid_and_output_lifetime():
    buf = torch.ones(2, 7, dtype=torch.long)
    x = torch.empty(2, 4, 2, 512)
    valid = torch.ones(2, 4, dtype=torch.bool)
    state, boundary = object(), object()

    def forward(**kwargs):
        assert kwargs["valid_prev"].tolist() == [True, True]
        assert kwargs["gdn_bnd_valid"].tolist() == [
            [False, False, True],
            [True, True, True],
        ]
        assert kwargs["gdn_ssm_pools"][34] is state
        assert kwargs["gdn_bnd_x"][34] is boundary
        assert kwargs["gdn_mamba_slots"] is None
        assert kwargs["qsa_sel_slots"][23][1, :4].tolist() == [4, 5, 6, 7]
        return buf, None, None

    draft = NS(forward_draft_step=forward, _ws=NS(max_bs=8))
    out = packed.propose(
        draft,
        [23],
        torch.ones(2),
        torch.tensor([1, 3]),
        None,
        None,
        lambda i: (x, valid),
        {34: (state, boundary)},
    )
    buf.zero_()
    assert out.eq(1).all()


@pytest.mark.parametrize("n,capacity", [(0, 8), (9, 16), (15, 16), (16, 8), (17, 16)])
def test_packed_workspace_must_not_resize(n, capacity):
    draft = NS(_ws=NS(max_bs=capacity))
    with pytest.raises(ValueError, match="batch"):
        packed.propose(draft, [], torch.ones(n), None, None, None, None, None)


def test_packed_wide_batch_keeps_seven_proposals():
    buf = torch.arange(16 * 7).view(16, 7)
    draft = NS(_ws=NS(max_bs=16), forward_draft_step=lambda **kw: (buf, None, None))
    ids = torch.arange(16)
    out = packed.propose(draft, [], ids, ids, None, None, None, {})
    assert torch.equal(out, buf)
    assert out.data_ptr() != buf.data_ptr()


def test_plain_wheel(monkeypatch):
    monkeypatch.setattr(packed, "find_spec", lambda name: None)
    assert packed.pack(None, None, None, None) is None
