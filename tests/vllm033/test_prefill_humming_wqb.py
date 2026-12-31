# SPDX-License-Identifier: Apache-2.0
"""CPU tests of WQ-B admission, CT layout conversion and fail-closed verification."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.dsv41 import prefill_wqb as wqb


@pytest.mark.parametrize('rows', [0, 511, 512, 513, 4095, 4096, 4097, 16384])
def test_wqb_row_threshold(rows):
    pages = NS(complete_prompts=True, transport_only=False, has_cached_prefix=False)
    x = torch.empty(rows, 1280, device='meta', dtype=torch.bfloat16)
    assert wqb._eligible_input(x, None, x.device, pages) == (rows >= 512)
    assert not wqb._eligible_input(x.unsqueeze(0), None, x.device, pages)
    assert not wqb._eligible_input(x[:, :64].contiguous(), None, x.device, pages)


@pytest.mark.parametrize('rows', [512, 2047, 2048, 3071, 4095, 4096, 4097])
@pytest.mark.parametrize('complete,transport,cached', [
    (True, False, True), (False, False, False), (False, True, False),
])
def test_chunked_wqb_selection(rows, complete, transport, cached):
    pages = NS(complete_prompts=complete, transport_only=transport, has_cached_prefix=cached)
    x = torch.empty(rows, 1280, device='meta', dtype=torch.bfloat16)
    assert wqb._eligible_input(x, None, x.device, pages) == (2048 <= rows <= 4096)
    assert not wqb._eligible_input(x, object(), x.device, pages)
    assert not wqb._eligible_input(x, None, x.device, None)
    assert not wqb._eligible_input(x.float(), None, x.device, pages)


def _fixture(monkeypatch, check=False):
    monkeypatch.setattr(wqb, '_MIN_ROWS', 4)
    monkeypatch.setattr(wqb, '_K', 64)
    monkeypatch.setattr(wqb, '_N', 32)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    # CT exposes the original row-major checkpoint transposed.
    w = (torch.arange(32 * 64) % 251 - 125).to(torch.int8).view(32, 64)
    scale = torch.linspace(0.01, 0.3, 32).view(-1, 1)
    layer = NS(weight=w.t(), weight_scale=scale, _hcu_int8_empty_witness=object())
    x = (torch.arange(4 * 64) % 31 - 15).view(4, 64).bfloat16()
    sx = torch.tensor([[.25], [.5], [1.], [2.]])
    ref = ((x.float() @ w.float().t()) * (sx * scale.t())).bfloat16()
    owner = NS(wq_b=layer, _wq_b_proj=Mock(return_value=ref))
    pages = NS(complete_prompts=True, transport_only=False, has_cached_prefix=False)
    quant = Mock(return_value=(x.to(torch.int8), sx, None))
    pack = Mock(side_effect=lambda weight: weight.clone().view(torch.int32).view(1, 1, 2, 64, 4))

    def fake_mm(a, packed, sa, sb, **kwargs):
        assert a.dtype == torch.int8 and packed.dtype == torch.int32
        raw = packed.view(torch.int8).view_as(w)
        assert packed.is_contiguous() and torch.equal(w, raw)
        assert kwargs == dict(gemm_type='dense', weight_format='mmac_n32',
                              output_dtype=torch.bfloat16)
        return ((a.float() @ raw.float().t()) * (sa * sb.t())).bfloat16()

    candidate = wqb._Projection(owner, pack, Mock(side_effect=fake_mm),
                                quant, Mock(return_value=True), lambda: pages, check)
    return candidate, pack, pages, x, ref


def test_projection_keeps_ct_weight_and_packs_once(monkeypatch):
    candidate, pack, _, x, ref = _fixture(monkeypatch)
    for _ in range(2):
        assert torch.equal(candidate(x), ref)
    assert candidate.layer.weight.stride() == (1, 64)
    pack.assert_called_once()
    assert candidate.gemm.call_count == 2
    candidate.original.assert_not_called()


@pytest.mark.parametrize('change', ['tail', 'dtype', 'prefix', 'transport', 'incomplete',
                                    'decode', 'owner', 'witness', 'mutation', 'capture',
                                    'shared', 'consumer'])
def test_fallback_before_quantization(monkeypatch, change):
    op, _, pages, x, ref = _fixture(monkeypatch)
    sx = None
    if change == 'tail':
        x = x[:-1]
    elif change == 'dtype':
        x = x.half()
    elif change == 'prefix':
        pages.has_cached_prefix = True
    elif change == 'transport':
        pages.transport_only = True
    elif change == 'incomplete':
        pages.complete_prompts = False
    elif change == 'decode':
        op.pages = lambda: None
    elif change == 'owner':
        op.attn.wq_b = object()
    elif change == 'witness':
        op.layer._hcu_int8_empty_witness = object()
    elif change == 'mutation':
        op.layer.weight.add_(1)
    elif change == 'capture':
        monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    elif change == 'shared':
        sx = torch.ones(4, 1)
    elif change == 'consumer':
        op.matches.return_value = False
    assert op(x, sx) is ref
    op.quantize.assert_not_called()
    op.gemm.assert_not_called()


def test_verify_rejects_bit_difference(monkeypatch):
    op, _, _, x, ref = _fixture(monkeypatch, check=True)
    assert op(x) is ref
    ref.view(torch.int16)[0, 0] ^= 1
    with pytest.raises(RuntimeError, match='BF16 mismatch'):
        op(x)


def test_no_use_of_bad_quantizer_output(monkeypatch):
    op, _, _, x, _ = _fixture(monkeypatch)
    op.quantize.return_value = (x.to(torch.int8), torch.ones(4), None)
    with pytest.raises(RuntimeError, match='dynamic INT8'):
        op(x)
    op.gemm.assert_not_called()
