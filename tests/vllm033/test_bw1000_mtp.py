import pytest
import torch

from hcu_vllm_das.qwen4.model import _project_hc_rows


@pytest.mark.parametrize("tokens", [1, 7, 64])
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
