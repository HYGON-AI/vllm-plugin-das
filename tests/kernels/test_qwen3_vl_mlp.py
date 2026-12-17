# SPDX-License-Identifier: Apache-2.0
"""BF16 reference error and fallback coverage for single-device projections."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("k,n", [(4096, 24576), (12288, 4096)])
@torch.inference_mode()
def test_qwen3_vl_mlp(k, n):
    # Initialize vLLM before platform discovery when this test runs alone.
    import vllm  # noqa: F401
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


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_incompatible_boltops(monkeypatch, caplog, missing):
    import sys
    from types import SimpleNamespace

    from vllm_hcu.model_executor.layers import qwen3_vl_mlp as mlp

    module = None if missing else SimpleNamespace(gemm_a16w16=lambda x, w: None)
    monkeypatch.setitem(sys.modules, "boltops.gemm", module)
    monkeypatch.setattr(mlp, "_TILES", {(8, 4): {16: (16, 64, 64, 1, 4)}})
    monkeypatch.setattr(mlp, "on_gfx946", lambda: True)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(mlp, "get_current_vllm_config_or_none", lambda: cfg)
    mlp._bolt_gemm.cache_clear()
    try:
        assert mlp.enabled()
        assert caplog.text.count("using torch.matmul") == 1
        w = torch.randn(8, 4)
        for rows in (17, 16, 16):
            x = torch.randn(rows, 8)
            torch.testing.assert_close(mlp.project(x, w), x @ w)
        assert caplog.text.count("using torch.matmul") == 1
    finally:
        mlp._bolt_gemm.cache_clear()


def test_original_boltops_config(monkeypatch):
    import sys
    from types import SimpleNamespace

    from vllm_hcu.model_executor.layers import qwen3_vl_mlp as mlp

    def gemm(x, w, *, backend, config):
        return backend, config

    monkeypatch.setitem(sys.modules, "boltops.gemm", SimpleNamespace(gemm_a16w16=gemm))
    mlp._bolt_gemm.cache_clear()
    try:
        call = mlp._bolt_gemm()
        assert call(None, None, config={"tile": 16}) == ("triton", {"tile": 16})
    finally:
        mlp._bolt_gemm.cache_clear()
