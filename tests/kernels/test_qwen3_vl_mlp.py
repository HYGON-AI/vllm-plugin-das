# SPDX-License-Identifier: Apache-2.0
"""BF16 reference error and fallback coverage for single-device projections."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("k,n", [(4096, 24576), (12288, 4096)])
@torch.inference_mode()
def test_qwen3_vl_mlp(k, n):
    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")
    pytest.importorskip("boltops.gemm")
    from vllm_hcu.model_executor.layers import qwen3_vl_mlp as mlp

    generator = torch.Generator(device="cuda").manual_seed(42)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(k, n, **options)
    for rows in [1, 16, 17, 64, 256]:
        x = torch.randn(rows, k, **options)
        assert mlp.eligible(x, weight)
        assert not mlp.eligible(x.float(), weight)
        assert not mlp.eligible(x, weight.t())
        assert not mlp.eligible(x[:, ::2], weight)

        actual = mlp.project(x, weight)
        assert actual.shape == (rows, n)
        assert actual.dtype == x.dtype
        ref = x.float() @ weight.float()
        assert (actual.float() - ref).norm() < 0.003 * ref.norm()
