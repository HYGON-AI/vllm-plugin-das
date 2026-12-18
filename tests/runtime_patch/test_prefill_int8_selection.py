# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.model_executor.layers.quantization import int8_runtime as rt


@pytest.fixture(autouse=True)
def default_env(monkeypatch):
    monkeypatch.delenv("AITER_PTQ_I8_BACKEND", raising=False)
    monkeypatch.delenv("AITER_PTQ_I8_HIP_MAX_ELEMS", raising=False)


@pytest.mark.parametrize("shape,allowed", [
    ((32, 2048), False), ((16383, 2048), False), ((16384, 2048), True),
    ((30000, 2048), True), ((30001, 2048), False), ((17408, 4096), True),
    ((1, 17408, 2048), False), ((17408, 512), False),
])
def test_shape(monkeypatch, shape, allowed):
    x = NS(ndim=len(shape), shape=shape, dtype=torch.bfloat16, device=NS(index=0),
           is_cuda=True, is_contiguous=lambda: True, requires_grad=False)
    monkeypatch.setattr(rt, '_USE_LONG_AITER', True)
    monkeypatch.setattr(rt, '_prefill_device', lambda i: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    assert rt._can_use_long_quant(x) is allowed


@pytest.mark.parametrize("case", ["disabled", "dtype", "cpu", "strided", "grad",
                                  "device", "arch", "capture", "threshold", "hip"])
def test_reject(monkeypatch, case):
    if case == "threshold":
        monkeypatch.setenv("AITER_PTQ_I8_HIP_MAX_ELEMS", "70000000")
    if case == "hip":
        monkeypatch.setenv("AITER_PTQ_I8_BACKEND", "hip")
    x = NS(ndim=2, shape=(32768, 2048),
           dtype=torch.float16 if case == 'dtype' else torch.bfloat16,
           device=NS(index=0), is_cuda=case != 'cpu',
           is_contiguous=lambda: case != 'strided', requires_grad=case == 'grad')
    monkeypatch.setattr(rt, '_USE_LONG_AITER', case != 'disabled')
    monkeypatch.setattr(rt, '_prefill_device', lambda i: case != 'arch')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: int(case == 'device'))
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: case == 'capture')
    assert not rt._can_use_long_quant(x)


def test_aiter_call(monkeypatch):
    x = torch.arange(32, dtype=torch.bfloat16).view(4, 8)

    def quant(y):
        return y.to(torch.int8), y.float().sum(-1, keepdim=True)

    monkeypatch.setattr(rt, "_can_use_long_quant", lambda x: True)
    monkeypatch.setattr(rt, "_long_quantizer", lambda: quant)
    q, scales = rt._per_token_quant_int8(x)
    torch.testing.assert_close(q, x.to(torch.int8))
    torch.testing.assert_close(scales, x.float().sum(-1, keepdim=True))
