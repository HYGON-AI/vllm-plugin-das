from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.qwen4.model import _project_hc_rows


@pytest.mark.parametrize("tokens", [0, 1, 7, 64])
def test_mtp_project_preserves_branch_order(tokens):
    from vllm.model_executor.kernels.linear.scaled_mm.triton import _int8_scaled_mm_fake

    def gathered(rows):
        weight = torch.empty(2560, 640, device="meta")
        local = _int8_scaled_mm_fake(rows, weight, None, None, torch.bfloat16)
        return torch.cat([local] * 4, dim=-1)

    states = torch.empty(tokens, 4, 2560, dtype=torch.int8, device="meta")
    assert _project_hc_rows(gathered, states).shape == states.shape
    values = torch.arange(tokens * 32 * 4).reshape(tokens, 32, 4).transpose(1, 2)
    matrix = torch.arange(32 * 32).reshape(32, 32)
    assert torch.equal(_project_hc_rows(lambda rows: rows.mm(matrix), values), values @ matrix)
    assert torch.equal(_project_hc_rows(lambda rows: rows.mm(matrix), values[:, 0]),
                       values[:, 0] @ matrix)


@pytest.mark.parametrize("rocm,int8", [(True, True), (True, False), (False, True)])
def test_mtp_wraps_only_rocm_triton_int8_projection(monkeypatch, rocm, int8):
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from hcu_vllm_das.qwen4 import model

    shapes = []

    def project(x):
        shapes.append(tuple(x.shape))
        return x + 1

    kernel = object.__new__(TritonInt8ScaledMMLinearKernel) if int8 else None
    projection = SimpleNamespace(scheme=SimpleNamespace(kernel=kernel), gather_output=True,
                                 return_bias=False, forward=project)

    def initialize(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.model = SimpleNamespace(fc_hidden=projection)

    monkeypatch.setattr(model.CoreQwen4ExpMTP, "__init__", initialize)
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(is_rocm=lambda: rocm))
    mtp = model.Qwen4ExpMTP(vllm_config=None)
    states = torch.arange(3 * 4 * 8).view(3, 4, 8)
    assert torch.equal(mtp.model.fc_hidden.forward(states), states + 1)
    assert shapes == ([(12, 8)] if rocm and int8 else [(3, 4, 8)])
