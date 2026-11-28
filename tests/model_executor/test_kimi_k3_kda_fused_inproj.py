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
    from vllm_hcu.platforms.envs import (
        k3_kda_fused_inproj_enabled,
        k3_kda_pack_view_enabled,
        k3_moe_tighten_expected_m_enabled,
        k3_moe_tighten_telemetry_enabled,
    )

    assert k3_kda_fused_inproj_enabled() is True
    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "0")
    assert k3_kda_fused_inproj_enabled() is False
    # The probe-driven pack-view elimination is default-on as well.
    monkeypatch.delenv("VLLM_HCU_K3_KDA_PACK_VIEW", raising=False)
    assert k3_kda_pack_view_enabled() is True
    monkeypatch.setenv("VLLM_HCU_K3_KDA_PACK_VIEW", "0")
    assert k3_kda_pack_view_enabled() is False
    # Tighten policy is default-OFF after the nmz22 controlled A/B (enabling
    # it made the vendor dispatch pick the slower MT64x128 masked GEMM), its
    # telemetry digest stays default-on for diagnosis.
    monkeypatch.delenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", raising=False)
    monkeypatch.delenv("VLLM_HCU_K3_MOE_TIGHTEN_TELEMETRY", raising=False)
    assert k3_moe_tighten_expected_m_enabled() is False
    monkeypatch.setenv("VLLM_HCU_K3_MOE_TIGHTEN_EXPECTED_M", "1")
    assert k3_moe_tighten_expected_m_enabled() is True
    assert k3_moe_tighten_telemetry_enabled() is True


def test_engagement_log_lines_are_once_per_optimization(monkeypatch, caplog):
    """Each default-on optimization prints one bounded serve-visible INFO."""

    import logging

    from vllm_hcu.model_executor.layers import kimi_k3_mixed_precision as mod

    monkeypatch.setenv("VLLM_HCU_K3_KDA_FUSED_INPROJ", "1")
    monkeypatch.delenv("VLLM_HCU_K3_KDA_PACK_VIEW", raising=False)
    monkeypatch.setattr(mod, "_ENGAGED_LOGGED", set())
    assert mod._logger.name.startswith("vllm."), (
        "evidence must use a serve-visible vllm.* logger (a plain "
        "logging.getLogger(__name__) record is dropped by vLLM's dictConfig)"
    )
    proj = _stub()

    def _fake_fused(x):
        # The real fused branch issues a device quant/GEMM; this test only
        # covers the bounded engagement reporting around its success.
        return (
            torch.zeros(*x.shape[:-1], 3 * _ROWS, dtype=torch.bfloat16),
            torch.zeros(*x.shape[:-1], _GATE, dtype=torch.bfloat16),
        )

    monkeypatch.setattr(proj, "_forward_fused_inproj", _fake_fused)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    with caplog.at_level(logging.INFO, logger=mod._logger.name):
        proj._merge_qkv_weights()
        proj.forward(x)
        proj.forward(x)
        # a second merge must not repeat the evidence line
        proj._merge_qkv_weights()
    messages = [record.getMessage() for record in caplog.records]
    fused = [m for m in messages if "fused KDA in_proj engaged" in m]
    pack_view = [m for m in messages if "in_proj pack-view engaged" in m]
    assert len(fused) == 1
    assert len(pack_view) == 1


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


def test_merge_reuses_storage_and_preserves_loader_parameters(fused_on):
    proj = _stub()
    branches = (proj.q_proj, proj.k_proj, proj.v_proj)
    originals = {}
    identities = {}
    for index, branch in enumerate(branches):
        for name in ("weight", "weight_scale"):
            parameter = torch.nn.Parameter(getattr(branch, name), requires_grad=False)
            parameter.weight_loader = lambda target, source: target.data.copy_(source)
            parameter.loader_tag = (index, name)
            setattr(branch, name, parameter)
            originals[index, name] = parameter.detach().clone()
            identities[index, name] = id(parameter)

    proj._merge_qkv_weights()
    weight, scale = proj._hcu_fused_qkv
    for name, merged in (("weight", weight), ("weight_scale", scale)):
        for index, branch in enumerate(branches):
            parameter = getattr(branch, name)
            assert id(parameter) == identities[index, name]
            assert parameter.loader_tag == (index, name)
            assert callable(parameter.weight_loader)
            assert parameter.is_contiguous()
            assert parameter.untyped_storage().data_ptr() == merged.untyped_storage().data_ptr()
            torch.testing.assert_close(parameter, originals[index, name], rtol=0, atol=0)
        # Parameter views and the fast-path operand have one physical owner.
        storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                    for tensor in [merged, *(getattr(b, name) for b in branches)]}
        assert sum(storages.values()) == merged.numel() * merged.element_size()

    # A loader update before capture must survive invalidation and a re-merge.
    replacement = torch.full_like(proj.k_proj.weight, 7)
    proj.load_branch("k_proj", "weight", replacement)
    assert proj._hcu_fused_qkv is None
    proj._merge_qkv_weights()
    rebuilt, _ = proj._hcu_fused_qkv
    torch.testing.assert_close(rebuilt[_ROWS:2 * _ROWS], replacement, rtol=0, atol=0)
    for index in (0, 2):
        torch.testing.assert_close(branches[index].weight, originals[index, "weight"],
                                   rtol=0, atol=0)

    # Disabling the fused path still sees the same branch operands.
    x = torch.randint(-4, 5, (2, _COLS)).float()
    expected = torch.cat([x @ branches[i].weight.float().T * branches[i].weight_scale.T
                          for i in range(3)], dim=-1)
    actual = x @ rebuilt.float().T * proj._hcu_fused_qkv[1].T
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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
    # default-on pack view: the shape came from the lazy stock cat fallback,
    # while the layer's own split is served by views.
    parts = packed.split((3 * _ROWS, _GATE), dim=-1)
    assert [tuple(part.shape) for part in parts] == [(3, 3 * _ROWS), (3, _GATE)]


# ---------------------------------------------------------------------------
# Probe-driven pack-view elimination: the capture probe attributed a hot
# (M, 9216)+(M, 3232) cat to the fused pack; the only consumer splits it
# straight back, so the fused path returns views instead.
# ---------------------------------------------------------------------------


def _fixed_fused_kernels(monkeypatch, *, qkv_fill=1.0, gate_fill=2.0):
    import vllm_hcu.model_executor.layers.quantization.int8_runtime as rt
    import lightop.quant as _lq

    def _fake_apply(input, weight, weight_scale, params_dtype, **kwargs):
        return torch.full((*input.shape[:-1], weight.shape[0]), qkv_fill,
                          dtype=torch.bfloat16)

    def _fake_quant(tensor):
        x_q = torch.zeros_like(tensor, dtype=torch.int8)
        x_s = torch.ones(*tensor.shape[:-1], 1, dtype=torch.float32,
                         device=tensor.device)
        return x_q, x_s

    monkeypatch.setattr(rt, "apply_int8_linear", _fake_apply)
    monkeypatch.setattr(_lq, "per_token_quant_int8", _fake_quant)


def _count_cats(monkeypatch) -> list[int]:
    calls: list[int] = []
    real_cat = torch.cat

    def _cat(*args, **kwargs):
        calls.append(1)
        return real_cat(*args, **kwargs)

    monkeypatch.setattr(torch, "cat", _cat)
    return calls


def _fused_proj(monkeypatch, *, gate_fill=2.0):
    proj = _stub()
    proj._merge_qkv_weights()
    calls = proj._calls

    def _gate(x):
        calls.append("g")
        return (
            torch.full((*x.shape[:-1], _GATE), gate_fill, dtype=torch.bfloat16),
            None,
        )

    proj.fp_gate = _gate
    _fixed_fused_kernels(monkeypatch)
    return proj


def test_pack_view_skips_the_packed_cat(monkeypatch, fused_on):
    from vllm_hcu.model_executor.layers.kimi_k3_mixed_precision import (
        _PackedQKVGateSplit,
    )

    proj = _fused_proj(monkeypatch)
    qkv = torch.ones(2, 3 * _ROWS, dtype=torch.bfloat16)
    gate = torch.full((2, _GATE), 2.0, dtype=torch.bfloat16)
    expected = torch.cat((qkv, gate), dim=-1)  # reference, before counting
    cats = _count_cats(monkeypatch)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    packed, bias = proj.forward(x)
    assert bias is None
    assert cats == []  # eager fused forward builds no packed cat
    assert isinstance(packed, _PackedQKVGateSplit)
    parts = packed.split([3 * _ROWS, _GATE], dim=-1)
    assert torch.equal(parts[0], qkv) and torch.equal(parts[1], gate)
    # an unrelated tensor-like use still materializes the exact stock cat
    assert bool(torch.equal(packed, expected))
    assert cats == [1]
    assert proj._calls == ["g"]


def test_pack_view_kill_switch_restores_cat(monkeypatch, fused_on):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_PACK_VIEW", "0")
    proj = _fused_proj(monkeypatch)
    cats = _count_cats(monkeypatch)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    packed, _ = proj.forward(x)
    assert isinstance(packed, torch.Tensor)
    assert tuple(packed.shape) == (2, 3 * _ROWS + _GATE)
    assert cats == [1]


def test_pack_view_keeps_cat_when_compiling(monkeypatch, fused_on):
    proj = _fused_proj(monkeypatch)
    cats = _count_cats(monkeypatch)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True,
                        raising=False)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    packed, _ = proj.forward(x)
    assert isinstance(packed, torch.Tensor)
    assert cats == [1]


def test_pack_view_drops_unused_padding_tail(monkeypatch, fused_on):
    proj = _fused_proj(monkeypatch)
    x = torch.randn(2, _COLS, dtype=torch.bfloat16)
    packed, _ = proj.forward(x)
    # in_proj padding is the trailing split size; the layer reads [:4] only.
    parts = packed.split([3 * _ROWS, _GATE, 5], dim=-1)
    assert len(parts) == 2
    assert tuple(parts[0].shape) == (2, 3 * _ROWS)
    assert tuple(parts[1].shape) == (2, _GATE)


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
    fused_tensor = fused if isinstance(fused, torch.Tensor) else fused._materialize()
    # The two paths share the same int8 operands and the same activation
    # quantization; the only latitude is hipBLASLt tile scheduling, whose
    # int32 accumulation is exact. A 1e-2 window would hide a scale-order
    # or weight-concat mistake, so the gate is tight (1e-3 relative).
    torch.testing.assert_close(fused_tensor, stock, rtol=1e-3, atol=1e-3)
    # rows of the packed output stay branch-aligned
    assert fused_tensor.shape == stock.shape
