# SPDX-License-Identifier: Apache-2.0
"""BF16 reference error and fallback coverage for single-device projections."""

import sys
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


# Expected dispatch is independent of the production tile table.
# (M, K, N) -> (block M, block N, block K, K partitions, warps)
_EXPECTED_TILES = {
    (16, 4096, 24576): (16, 256, 64, 1, 4),
    (16, 12288, 4096): (16, 64, 64, 4, 4),
    (64, 12288, 4096): (64, 64, 64, 4, 4),
    (256, 12288, 4096): (128, 256, 32, 6, 8),
}


def _expected_config(m, k, n):
    bm, bn, bk, split, warps = _EXPECTED_TILES[m, k, n]
    return dict(
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        NUM_KSPLIT=split,
        SPLITK_BLOCK_SIZE=k // split,
        GROUP_SIZE_M=1,
        num_warps=warps,
        num_stages=2,
        cache_modifier=".ca",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires HCU")
@pytest.mark.parametrize("k,n", [(4096, 24576), (12288, 4096)])
@torch.inference_mode()
def test_qwen3_vl_mlp(k, n, monkeypatch):
    # Initialize vLLM before platform discovery when this test runs alone.
    import vllm  # noqa: F401
    from vllm_hcu.platforms.hcu import on_gfx946

    if not on_gfx946():
        pytest.skip("requires gfx946")
    if find_spec("boltops") is None:
        pytest.skip("BoltOps is not installed")
    from vllm_hcu.model_executor.layers import qwen3_vl_mlp as mlp

    gemm = mlp._bolt_gemm()
    assert gemm is not None, "Installed BoltOps has no compatible GEMM interface"
    calls = []

    def tracked_gemm(x, w, *, config):
        # Snapshot before passing the config to the actual installed backend.
        calls.append(dict(config))
        return gemm(x, w, config=config)

    monkeypatch.setattr(mlp, "_bolt_gemm", lambda: tracked_gemm)
    generator = torch.Generator(device="cuda").manual_seed(42)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = torch.randn(k, n, **options)
    for rows in [1, 16, 17, 64, 256]:
        x = torch.randn(rows, k, **options)
        assert mlp.eligible(x, weight)
        assert not mlp.eligible(x.float(), weight)
        assert not mlp.eligible(x, weight.t())
        assert not mlp.eligible(x[:, ::2], weight)

        calls.clear()
        actual = mlp.project(x, weight)
        if (rows, k, n) in _EXPECTED_TILES:
            assert calls == [_expected_config(rows, k, n)]
        else:
            assert not calls
        assert actual.shape == (rows, n)
        assert actual.dtype == x.dtype
        ref = x.float() @ weight.float()
        assert (actual.float() - ref).norm() < 0.003 * ref.norm()


@pytest.fixture
def mlp():
    from vllm_hcu.model_executor.layers import qwen3_vl_mlp

    qwen3_vl_mlp._bolt_gemm.cache_clear()
    yield qwen3_vl_mlp
    qwen3_vl_mlp._bolt_gemm.cache_clear()


def _install_backend(monkeypatch, triton_gemm, get_device_info):
    def public(x, w, *, backend):
        pytest.fail("expected the configurable Triton backend")

    for name, attrs in (
        ("boltops.gemm", dict(gemm_a16w16=public)),
        ("boltops.gemm.triton.gemm_a16w16", dict(gemm_a16w16=triton_gemm)),
        ("boltops.utility.arch_info", dict(get_device_info=get_device_info)),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))


@pytest.mark.parametrize("failure", ["missing", "public", "triton", "device"])
def test_missing_or_incompatible_boltops(mlp, monkeypatch, caplog, failure):
    if failure in ("missing", "public"):
        module = None if failure == "missing" else SimpleNamespace(
            gemm_a16w16=lambda x, w: None
        )
        monkeypatch.setitem(sys.modules, "boltops.gemm", module)
    elif failure == "device":
        _install_backend(monkeypatch, Mock(), lambda: None)
    else:
        _install_backend(monkeypatch, lambda x, w: None, lambda index: None)
    monkeypatch.setattr(mlp, "_TILES", {(8, 4): {16: (16, 64, 64, 1, 4)}})
    monkeypatch.setattr(mlp, "on_gfx946", lambda: True)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl")),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    monkeypatch.setattr(mlp, "get_current_vllm_config_or_none", lambda: cfg)
    assert mlp.enabled()
    assert caplog.text.count("using torch.matmul") == 1
    w = torch.randn(8, 4)
    for rows in (17, 16, 16):
        x = torch.randn(rows, 8)
        torch.testing.assert_close(mlp.project(x, w), x @ w)
    assert caplog.text.count("using torch.matmul") == 1


@torch.no_grad()
def test_projection_reduction_dimension(mlp, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    backend = Mock(side_effect=AssertionError("invalid K reached BoltOps"))
    monkeypatch.setattr(mlp, "_bolt_gemm", backend)
    with FakeTensorMode():
        opts = dict(device="cuda:0", dtype=torch.bfloat16)
        for (k, n), tiles in mlp._TILES.items():
            w = torch.empty(k, n, **opts)
            for rows in tiles:
                for bad_k in (0, k - 1, k // 2, k * 2):
                    x = torch.empty(rows, bad_k, **opts)
                    assert not mlp.eligible(x, w)
                    with pytest.raises(RuntimeError):
                        mlp.project(x, w)
                x = torch.empty(rows, k, **opts)
                assert mlp.eligible(x, w)
                assert mlp.project(x, w).shape == (rows, n)

    monkeypatch.setattr(mlp, "_TILES", {(8, 4): {16: (16, 64, 64, 1, 4)}})
    for k in (7, 0):
        with pytest.raises(RuntimeError, match="cannot be multiplied"):
            mlp.project(torch.empty(16, k), torch.empty(8, 4))
    x, w = torch.empty(16, 0), torch.empty(0, 4)
    torch.testing.assert_close(mlp.project(x, w), x @ w)
    with FakeTensorMode():
        assert mlp.project(torch.empty(16, 0), torch.empty(0, 4)).shape == (16, 4)
    backend.assert_not_called()


@pytest.mark.parametrize("legacy", [True, False])
def test_projection_dispatch(mlp, monkeypatch, legacy):
    calls = []
    active = []

    @contextmanager
    def device_scope(device):
        active.append(device)
        try:
            yield
        finally:
            active.pop()

    def info(index):
        assert index == active[-1].index
        return ("device", index)

    def triton(x, w, out, *, bias, activation, device, config):
        assert active == [x.device]
        assert device == ("device", x.device.index)
        assert bias is activation is None
        assert out.device == x.device and out.dtype == x.dtype
        assert out.shape == (x.shape[0], w.shape[0])
        calls.append((x, w, config))
        out.fill_(7)

    def public(x, w, *, backend, config):
        assert backend == "triton"
        calls.append((x, w, config))
        return x.new_full((x.shape[0], w.shape[0]), 7)

    monkeypatch.setattr(torch.cuda, "device", device_scope)
    if legacy:
        monkeypatch.setitem(
            sys.modules, "boltops.gemm", SimpleNamespace(gemm_a16w16=public)
        )
    else:
        _install_backend(monkeypatch, triton, info)

    # Exercise the registered op on CPU. The spies never read the large weights.
    for m, k, n in _EXPECTED_TILES:
        x = torch.empty(m, k, dtype=torch.bfloat16)
        weight = torch.empty(k, n, dtype=x.dtype)
        # Eager dispatch must reject mismatches before either BoltOps API.
        for bad_k in (k // 2, 2 * k):
            with pytest.raises(RuntimeError, match="cannot be multiplied"):
                mlp.project(torch.empty(m, bad_k, dtype=x.dtype), weight)
        assert not calls
        out = mlp.project(x, weight)
        assert out.shape == (m, n) and torch.all(out == 7)
        assert len(calls) == 1 and not active
        arg, w, config = calls.pop()
        assert arg is x and w.data_ptr() == weight.data_ptr()
        assert w.shape == (n, k) and w.stride() == (1, n)
        assert config == _expected_config(m, k, n)

    # Avoid computing a large reference GEMM for the non-target row count.
    fallback = Mock(return_value=torch.empty(17, n, dtype=x.dtype))
    monkeypatch.setattr(torch, "matmul", fallback)
    x = torch.empty(17, k, dtype=weight.dtype)
    mlp.project(x, weight)
    fallback.assert_called_once_with(x, weight)
    assert not calls


def test_triton_device_and_kernel_error(mlp, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cuda:3")
    scope = Mock(return_value=nullcontext())
    info = Mock(return_value="gfx946")
    kernel = Mock(side_effect=TypeError("kernel failure"))
    _install_backend(monkeypatch, kernel, info)
    launch = mlp._bolt_gemm()
    with FakeTensorMode():
        x = torch.empty(16, 8, device=device)
        w = torch.empty(4, 8, device=device)
        monkeypatch.setattr(torch.cuda, "device", scope)
        with pytest.raises(TypeError, match="kernel failure"):
            launch(x, w, config={})
    scope.assert_called_once_with(device)
    info.assert_called_once_with(3)
    assert kernel.call_args.kwargs["device"] == "gfx946"
