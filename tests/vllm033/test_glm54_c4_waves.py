# SPDX-License-Identifier: Apache-2.0
"""C4 rank-local wave partitions and absorbed value projection contracts."""
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from hcu_vllm_das.parallel import glm54_c4 as c4
from hcu_vllm_das.parallel import glm54_c4_bmm as bmm
from hcu_vllm_das.parallel.glm54_hipc import NormalEP


@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("tuned", [False, True])
@pytest.mark.parametrize("rows", [2048, 4096, 6144])
def test_paired_config_and_coverage(scheduled, tuned, rows):
    ep = NormalEP.__new__(NormalEP)
    ep.c4_schedule = scheduled
    ep.tuned_08 = tuned
    ep.wave_send, ep.wave_recv, ep.small_recv = (16, 6), (16, 4), (16, 2)
    ep.large_send, ep.large_recv = (12, 6), (12, 4)
    send, recv, sizes, sms = ep._wave_plan(rows)
    assert send[0] == recv[0] == sms
    assert recv[1] == (2 if scheduled and tuned and rows == 2048 else 4)
    if rows == 6144 and scheduled and tuned:
        assert sizes == (1536, 2560, 2048) and sms == 16
    elif rows == 2048:
        assert sizes == (1024, 1024) and sms == 16
    else:
        assert sizes == (2048,) * (rows // 2048) and sms == 12


@pytest.mark.parametrize("sizes", [(), 0, (1, 0, 4), (3, 3), (2, 2)])
def test_bad_partition_precedes_communication(sizes):
    with pytest.raises(ValueError, match="partition"):
        c4.waves(None, None, None, None, range(5), None, None, None, 264, None, sizes)


def test_unequal_receipts_live_until_combine(monkeypatch):
    # Saturate all eight senders. Each reply must remain intact until
    # combine, including when the second wave is larger than the first.
    stream, buf = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    buf.get_dispatch_layout.return_value = (None,) * 5
    buf.dispatch.side_effect = lambda pair, **kw: (
        pair[0], range(8 * len(pair[0])), None, None, pair[0].clone(), None
    )

    def experts(x, idx, weights, counts, packed, scratch, target):
        target.copy_(x.repeat_interleave(8))
        return target

    def combine(local, handle, **kw):
        assert torch.equal(local, handle.repeat_interleave(8))
        return local[::8], None, None

    monkeypatch.setattr(c4, "experts", experts)
    buf.combine.side_effect = combine
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    q = torch.arange(6144)
    out = c4.waves(stream, buf, None, None, q, q, q, q, 264, None,
                   (1536, 2560, 2048), replies=torch.empty(8 * len(q), dtype=q.dtype))
    assert torch.equal(out, q)
    assert buf.combine.call_count == buf.dispatch.call_count == 3


def test_legacy_banks_use_torch_projection(monkeypatch):
    # Older Adapter checks only pass layers, without a BMM preparation flag.
    suffix = c4.Suffix.__new__(c4.Suffix)
    suffix.events = suffix.scratch = None
    suffix.parts = [(slice(0, 1), None, None)]
    suffix.main = [0]
    banks = SimpleNamespace(layers=[SimpleNamespace(prepare=lambda _: torch.zeros(1))])
    result = torch.tensor([[[2.0, 3.0]]])
    native = SimpleNamespace(sparse_prefill_fwd=lambda *args: (result, None, None))
    monkeypatch.setitem(sys.modules, "flash_mla", SimpleNamespace(cuda=native))
    monkeypatch.setattr(c4, "query", lambda *args: result)
    project = Mock(wraps=bmm.project_value)
    monkeypatch.setattr(bmm, "project_value", project)
    y = suffix.attention(result, banks, 0, {0: torch.zeros(1, 1)}, (None, torch.eye(2)[None]), None)
    assert project.call_args.kwargs == {"enabled": False}
    assert torch.equal(y, result.view(1, 2))


def test_strided_value_fallback():
    x = torch.randn(5, 3, 12)[..., ::2]
    w = torch.randn(3, 6, 4)
    y = torch.zeros(5, 3, 8)
    assert not bmm.prepare_value_bmm(x.device)
    bmm.project_value(x, w, y[..., ::2], enabled=True)
    torch.testing.assert_close(y[..., ::2], torch.einsum("mhk,hkn->mhn", x, w))
    assert torch.count_nonzero(y[..., 1::2]) == 0


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("rows", [2048, 4096, 6144])
def test_value_matches_bmm(rows):
    device = torch.device("cuda", torch.cuda.current_device())
    if not bmm.prepare_value_bmm(device):
        pytest.skip("requires gfx938")
    x = torch.randn(rows, 64, 512, device=device, dtype=torch.bfloat16)
    w = torch.randn(64, 512, 256, device=device, dtype=torch.bfloat16)
    y = torch.empty(rows, 64, 256, device=device, dtype=torch.bfloat16)
    ref = torch.empty_like(y)
    bmm.project_value(x, w, ref, enabled=False)
    bmm.project_value(x, w, y, enabled=True)
    assert torch.equal(y, ref)
