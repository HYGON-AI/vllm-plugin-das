"""The compile path must preserve native rounding and both in-place updates."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")


@pytest.mark.parametrize("rows", [1, 32, 129, 8192])
@pytest.mark.parametrize("fused", [False, True])
def test_native_gemma_fullgraph_rounding_and_mutation(rows, fused):
    from lightop.norm import gemma_fused_add_rmsnorm, gemma_rmsnorm
    from vllm_hcu.ops.gemma_rms_norm import (
        _compiled_gemma_add_rms_norm, _compiled_gemma_rms_norm,
    )

    torch.manual_seed(20261212)
    x = torch.randn(rows, 2048, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(2048, dtype=x.dtype, device=x.device)
    residual = torch.randn_like(x)
    if fused:
        reference_x, reference_r = x.clone(), residual.clone()
        gemma_fused_add_rmsnorm(reference_x, reference_r, weight, 1e-6)

        def call(a, r, w):
            _compiled_gemma_add_rms_norm(a, r, w, 1e-6)
            return a, r

        compiled = torch.compile(call, fullgraph=True)
        actual_x, actual_r = compiled(x, residual, weight)
        assert actual_x.data_ptr() == x.data_ptr()
        assert actual_r.data_ptr() == residual.data_ptr()
        assert torch.equal(x, reference_x)
        assert torch.equal(residual, reference_r)
    else:
        original = x.clone()
        reference = x.clone()
        gemma_rmsnorm(x, weight, 1e-6, out=reference)
        compiled = torch.compile(_compiled_gemma_rms_norm, fullgraph=True)
        actual = compiled(x, weight, 1e-6)
        assert actual.data_ptr() != x.data_ptr()
        assert torch.equal(actual, reference)
        assert torch.equal(x, original)
