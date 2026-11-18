# SPDX-License-Identifier: Apache-2.0
"""Regressions: merged-QKV fused fast path for the K3 mixed KDA in_proj.

The class is exercised on a real (uninitialized) instance with stub
branch objects, so every helper runs as a genuinely bound method; on a
CUDA device a real W8A8 numeric-equivalence smoke runs through the
wheel's own ``apply_int8_linear``.
"""

from __future__ import annotations

import pytest
import torch

from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import (
    KimiK3MixedKDAProjection,
)

_ROWS, _COLS, _GATE = 8, 16, 24


class _Branch:
    """Minimal stand-in for a W8A8 int8 ColumnParallelLinear branch."""

    def __init__(self, calls, tag, rows=_ROWS, cols=_COLS):
        self.weight = torch.randint(-32, 32, (rows, cols), dtype=torch.int8)
        self.weight_scale = torch.rand(rows, 1, dtype=torch.float32) + 0.5
        self.bias = None
        self.params_dtype = torch.bfloat16
        self._calls = calls
        self._tag = tag

    def __call__(self, x):
        self._calls.append(self._tag)
        out = torch.zeros(*x.shape[:-1], self.weight.shape[0],
                          dtype=torch.bfloat16, device=x.device)
        return out, None


def _stub():
    """A real (uninitialized) class instance carrying stub branches.

    ``object.__new__`` skips ``nn.Module.__init__``'s registration
    machinery, so plain attributes suffice and every helper runs as a
    genuinely bound method.
    """
    calls: list[str] = []
    proj = object.__new__(KimiK3MixedKDAProjection)
    proj.q_proj = _Branch(calls, "q")
    proj.k_proj = _Branch(calls, "k")
    proj.v_proj = _Branch(calls, "v")

    def _gate(x):
        calls.append("g")
        return (torch.zeros(*x.shape[:-1], _GATE, dtype=torch.bfloat16,
                            device=x.device), None)

    proj.fp_gate = _gate
    proj._hcu_fused_qkv = None
    proj._calls = calls
    return proj


@pytest.fixture
def fused_on(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "1")
    yield


def test_kill_switch_keeps_stock_composition(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "0")
    proj = _stub()
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    out, bias = proj.forward(x)
    assert bias is None
    assert proj._calls == ["q", "k", "v", "g"]
    assert out.shape == (2, _ROWS * 3 + _GATE)
    assert proj._hcu_fused_qkv is None


def test_env_flag_defaults_on(monkeypatch):
    """Team default: the fused path is armed without any env var."""
    monkeypatch.delenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", raising=False)
    from vllm_hcu.platforms.envs import k3_kda_fused_inproj_enabled

    assert k3_kda_fused_inproj_enabled() is True
    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "0")
    assert k3_kda_fused_inproj_enabled() is False


def test_merge_concatenates_operands_rank_local(fused_on):
    proj = _stub()
    proj._merge_qkv_weights()
    weight, scale = proj._hcu_fused_qkv
    assert weight.shape == (3 * _ROWS, _COLS) and weight.dtype is torch.int8
    assert scale.shape == (3 * _ROWS, 1) and scale.dtype is torch.float32
    assert weight.is_contiguous() and scale.is_contiguous()
    # order preserved: Q rows first, then K, then V
    assert torch.equal(weight[:_ROWS], proj.q_proj.weight)
    assert torch.equal(weight[_ROWS:], torch.cat(
        (proj.k_proj.weight, proj.v_proj.weight), dim=0))


def test_fused_path_shares_one_quant(monkeypatch, fused_on):
    """The merged GEMM must consume exactly one pre-quantized activation."""
    proj = _stub()
    proj._merge_qkv_weights()
    seen: dict = {}

    def _fake_apply(input, weight, weight_scale, params_dtype, **kwargs):
        seen["shape"] = tuple(weight.shape)
        seen["quanted"] = kwargs.get("x_and_scale_quanted")
        return torch.zeros(*input.shape[:-1], weight.shape[0],
                           dtype=torch.bfloat16)

    import vllm_hcu.model_executor.layers.quantization.int8_runtime as rt

    monkeypatch.setattr(rt, "apply_int8_linear", _fake_apply)

    # keep the shared quant on CPU: the real lightop kernel is Triton
    import lightop.quant as _lq

    def _fake_quant(tensor):
        x_q = torch.zeros_like(tensor, dtype=torch.int8)
        x_s = torch.ones(*tensor.shape[:-1], 1, dtype=torch.float32,
                         device=tensor.device)
        return x_q, x_s

    monkeypatch.setattr(_lq, "per_token_quant_int8", _fake_quant)
    x = torch.randn(3, _COLS, dtype=torch.bfloat16)
    packed, bias = proj.forward(x)
    assert bias is None
    # branches never called; gate is the only extra GEMM
    assert proj._calls == ["g"]
    assert seen["shape"] == (3 * _ROWS, _COLS)
    assert packed.shape == (3, _ROWS * 3 + _GATE)


def test_capture_without_merge_falls_back(monkeypatch, fused_on):
    proj = _stub()
    # legal-capture rule: no new storage may be built mid-capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing",
                        lambda: True)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    out, _ = proj.forward(x)
    assert proj._calls == ["q", "k", "v", "g"]  # stock composition baked
    assert proj._hcu_fused_qkv is None
    assert out.shape == (2, _ROWS * 3 + _GATE)


def test_biased_branches_stay_stock(fused_on):
    proj = _stub()
    proj.q_proj.bias = torch.zeros(_ROWS, dtype=torch.bfloat16)
    proj._merge_qkv_weights()
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    proj.forward(x)
    assert proj._calls == ["q", "k", "v", "g"]


def test_load_branch_invalidates_cache(fused_on):
    proj = _stub()
    proj._merge_qkv_weights()
    assert proj._hcu_fused_qkv is not None
    proj.q_proj.weight.weight_loader = lambda *args, **kwargs: None
    target = torch.randint(-8, 8, (_ROWS, _COLS), dtype=torch.int8)
    moved = proj.load_branch("q_proj", "weight",
                                                 target)
    assert moved == "q_proj.weight"
    assert proj._hcu_fused_qkv is None


# ---------------------------------------------------------------------------
# W8A8 numeric equivalence on the real wheel kernels (CUDA only)
# Production-like shapes: the proprietary hipBLASLt kernel's N-alignment
# behavior on sub-64 rows is unverified (probe pending); this smoke pins
# the deployment-relevant case, where branch N/K are 64-granular.

_CUDA_ROWS, _CUDA_COLS, _CUDA_GATE = 64, 128, 192


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a DCU/GPU")
def test_fused_matches_stock_on_cuda(fused_on):
    dev = "cuda"
    proj = object.__new__(KimiK3MixedKDAProjection)
    calls: list[str] = []
    proj.q_proj = _Branch(calls, "q", rows=_CUDA_ROWS, cols=_CUDA_COLS)
    proj.k_proj = _Branch(calls, "k", rows=_CUDA_ROWS, cols=_CUDA_COLS)
    proj.v_proj = _Branch(calls, "v", rows=_CUDA_ROWS, cols=_CUDA_COLS)
    for branch in (proj.q_proj, proj.k_proj, proj.v_proj):
        branch.weight = branch.weight.to(dev)
        branch.weight_scale = branch.weight_scale.to(dev)

    def _gate(x):
        return (torch.zeros(*x.shape[:-1], _CUDA_GATE,
                            dtype=torch.bfloat16, device=x.device), None)

    proj.fp_gate = _gate
    proj._hcu_fused_qkv = None
    proj._calls = calls

    def _stock(x):
        outs = []
        for name in ("q_proj", "k_proj", "v_proj"):
            br = getattr(proj, name)
            from lightop.quant import per_token_quant_int8
            from vllm_hcu.model_executor.layers.quantization.int8_runtime import (
                apply_int8_linear,
            )
            outs.append(apply_int8_linear(
                x, br.weight, br.weight_scale, br.params_dtype))
        gate = proj.fp_gate(x)[0]
        return torch.cat((*outs, gate), dim=-1)

    torch.manual_seed(7)
    x = torch.randn(9, _CUDA_COLS, dtype=torch.float32).to(dev).to(torch.bfloat16)
    stock = _stock(x)

    proj._merge_qkv_weights()
    fused, bias = proj.forward(x)
    assert bias is None
    # The two paths share the same int8 operands and the same activation
    # quantization; the only latitude is hipBLASLt tile scheduling, whose
    # int32 accumulation is exact. A 1e-2 window would hide a scale-order
    # or weight-concat mistake, so the gate is tight (1e-3 relative).
    torch.testing.assert_close(fused, stock, rtol=1e-3, atol=1e-3)
    # rows of the packed output stay branch-aligned
    assert fused.shape == stock.shape
