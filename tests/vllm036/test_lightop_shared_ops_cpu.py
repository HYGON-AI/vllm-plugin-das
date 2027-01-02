# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU unit tests for shared LightOp operators and post-grad fusion pass."""

from __future__ import annotations

import operator
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PLUGIN_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
if os.fspath(PLUGIN_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))


# ---------------------------------------------------------------------------
# 1. grouped_topk_lightop contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("experts", "groups", "topk_group", "topk", "expected"),
    [
        (256, 8, 4, 8, True),   # DeepSeek-V3 / R1 / V3.2
        (384, 8, 4, 8, True),   # 384E 8G
        (384, 16, 4, 8, True),  # 384E 16G
        (128, 4, 2, 8, True),   # 128E 4G
        (128, 1, 1, 8, True),   # Non-grouped 128E
        (256, 1, 1, 8, True),   # Non-grouped 256E
        (384, 1, 1, 8, True),   # Non-grouped 384E
        (512, 1, 1, 8, True),   # Non-grouped 512E
        (896, 1, 1, 16, True),  # Special 896E
        # Unsupported shapes (must fall back to Core)
        (128, 8, 4, 8, False),  # GLM-5 128E/8G rejected by LightOp C++
        (64, 1, 1, 6, False),   # Unsupported expert count / topk
        (256, 8, 9, 8, False),  # topk_group > num_expert_group
        (384, 8, 4, 1, False),  # 384E requires topk >= 2
        (384, 16, 1, 32, False),  # topk > topk_group * (num_experts // num_expert_group)
        (256, 8, 4, 33, False), # topk > 4 * groups
        (256, 0, 0, 8, False),  # Zero groups
    ],
)
def test_grouped_topk_supported_shape_matrix(
    experts: int, groups: int, topk_group: int, topk: int, expected: bool
) -> None:
    from hcu_vllm_das import grouped_topk_lightop as mod

    assert mod._is_supported_shape(experts, groups, topk_group, topk) is expected


def test_grouped_topk_gates_respect_master_switch_and_batch_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from hcu_vllm_das import grouped_topk_lightop as mod

    monkeypatch.setattr(mod, "_get_lightop_moe_fused_gate", lambda: (lambda *a: a))
    monkeypatch.setattr(mod, "_custom_op_disabled", lambda name="grouped_topk": False)

    import vllm
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)

    # Real CPU tensor must be rejected because is_cuda is False
    cpu_l = torch.randn(4, 256, dtype=torch.float32)
    cpu_b = torch.randn(256, dtype=torch.float32)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is False

    # Mock is_cuda=True so every negative guard is actually exercised (non-vacuous!)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is True

    # Master switch OFF / batch invariant / aiter fused moe must reject
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", True)
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is False
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: True)
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is False
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)

    # Unsupported scoring / renormalize / bias=None / NaN scale / non-contiguous
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, False, 8, 4, "sigmoid", 2.5) is False
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "softmax", 2.5) is False
    assert mod._can_use_lightop_gate(cpu_l, None, 8, True, 8, 4, "sigmoid", 2.5) is False
    assert mod._can_use_lightop_gate(cpu_l, cpu_b, 8, True, 8, 4, "sigmoid", float("nan")) is False
    assert mod._can_use_lightop_gate(cpu_l.t().contiguous().t(), cpu_b, 8, True, 8, 4, "sigmoid", 2.5) is False


def test_grouped_topk_wrapper_dispatch_and_padding_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from hcu_vllm_das import grouped_topk_lightop as mod

    fallback_calls = []

    def fake_orig(h, logits, topk, renorm, ng, tg, sf, rsf, bias, is_pad):
        fallback_calls.append((logits.shape, sf))
        return torch.zeros((logits.shape[0], topk)), torch.zeros((logits.shape[0], topk), dtype=torch.int32)

    fake_mod = SimpleNamespace(grouped_topk=fake_orig)
    mod._bind_grouped_topk_router(fake_mod)

    h = torch.randn(3, 16)
    logits = torch.randn(3, 256)
    bias = torch.randn(256)
    pad = torch.tensor([False, True, False])

    # Route to mocked LightOp path
    monkeypatch.setattr(mod, "_can_use_lightop_gate", lambda **kw: True)
    monkeypatch.setattr(
        mod,
        "_run_lightop_gate",
        lambda gating_output, e_score_correction_bias, num_expert_group, topk_group, topk, routed_scaling_factor, is_padding=None: (
            torch.ones((gating_output.shape[0], topk)).masked_fill(is_padding.unsqueeze(1), 0)
            if is_padding is not None
            else torch.ones((gating_output.shape[0], topk)),
            torch.full((gating_output.shape[0], topk), 7, dtype=torch.int32).masked_fill(is_padding.unsqueeze(1), -1)
            if is_padding is not None
            else torch.full((gating_output.shape[0], topk), 7, dtype=torch.int32),
        ),
    )

    w, idx = fake_mod.grouped_topk(h, logits, 8, True, 8, 4, "sigmoid", 2.5, bias, pad)
    assert not fallback_calls
    assert torch.all(w[0] == 1.0) and torch.all(w[1] == 0.0) and torch.all(w[2] == 1.0)
    assert torch.all(idx[0] == 7) and torch.all(idx[1] == -1) and torch.all(idx[2] == 7)

    # Ineligible falls back cleanly
    monkeypatch.setattr(mod, "_can_use_lightop_gate", lambda **kw: False)
    fake_mod.grouped_topk(h, logits, 8, True, 8, 4, "softmax", 2.5, bias, pad)
    assert len(fallback_calls) == 1


# ---------------------------------------------------------------------------
# 2. layer_norm contract tests
# ---------------------------------------------------------------------------


def test_layer_norm_impl_does_not_mutate_input(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from hcu_vllm_das import layer_norm as mod

    def fake_lo(x, w, b, eps, *, out=None):
        assert out is not None and out.data_ptr() != x.data_ptr()
        out.copy_(torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps))
        return out

    monkeypatch.setattr(mod, "_get_lightop_layer_norm", lambda: fake_lo)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    before = x.clone()
    w = torch.randn(128, dtype=torch.bfloat16)
    b = torch.randn(128, dtype=torch.bfloat16)
    y = mod._layer_norm_impl(x, w, b, 1e-5)
    assert y.data_ptr() != x.data_ptr()
    torch.testing.assert_close(x, before)
    torch.testing.assert_close(y, torch.nn.functional.layer_norm(before, (128,), w, b, 1e-5))


def test_layer_norm_oot_honors_master_switch_and_widened_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import layernorm as ln_mod
    from hcu_vllm_das import layer_norm as mod

    mod._bind_layernorm(ln_mod)

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        layer = ln_mod.LayerNorm(128)
        assert layer._can_use_lightop(torch.randn(2, 128, dtype=torch.bfloat16)) is False

    # Non-vacuous CUDA-mocked guards: valid 1D LayerNorm passes, widened FP32 & 2D normalized_shape reject
    monkeypatch.setattr(mod, "_get_lightop_layer_norm", lambda: (lambda *a, **k: None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        layer_ok = ln_mod.LayerNorm(128, dtype=torch.bfloat16)
        assert layer_ok._can_use_lightop(torch.randn(2, 128, dtype=torch.bfloat16)) is True
        layer_fp32 = ln_mod.LayerNorm(128, dtype=torch.float32)
        assert layer_fp32._can_use_lightop(torch.randn(2, 128, dtype=torch.bfloat16)) is False
        layer_2d = ln_mod.LayerNorm((4, 128), dtype=torch.bfloat16)
        assert layer_2d._can_use_lightop(torch.randn(2, 4, 128, dtype=torch.bfloat16)) is False


# ---------------------------------------------------------------------------
# 3. fp8_group_quant_lightop contract tests
# ---------------------------------------------------------------------------


def test_fp8_group_quant_guards_and_fallback_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import vllm
    from hcu_vllm_das import fp8_group_quant_lightop as mod

    monkeypatch.setattr(mod, "_is_gfx938", lambda idx: True)
    monkeypatch.setattr(mod, "_get_lightop_group_quant", lambda: (lambda *a, **k: a))
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)

    x = torch.randn(4, 256, dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    # CPU tensor rejected
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, None, None) is False

    # Non-vacuous CUDA-mocked guard checks
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, None, None) is True
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, True, False, None, None) is False
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, True, None, None) is False
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, x, None) is False
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, None, True) is False
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, None, None, is_e8m0_default=True) is False
    assert mod._can_use_lightop_group_quant(x, 64, torch.float8_e4m3fn, False, False, None, None) is False
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e5m2, False, False, None, None) is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._can_use_lightop_group_quant(x, 128, torch.float8_e4m3fn, False, False, None, None) is False

    # Fallback wrapper MUST forward exact Core signature (out_q before use_ue8m0, preserving None)!
    recorded = []

    def fake_core_group_quant(
        x,
        group_size,
        eps=1e-10,
        dtype=None,
        column_major_scales=False,
        tma_aligned_scales=False,
        out_q=None,
        use_ue8m0=None,
    ):
        assert out_q is None or out_q.shape == x.shape
        recorded.append((group_size, column_major_scales, tma_aligned_scales, out_q, use_ue8m0))
        return x, torch.ones((x.shape[0], x.shape[-1] // group_size))

    fake_mod = SimpleNamespace(
        per_token_group_quant_fp8=fake_core_group_quant,
        is_deep_gemm_e8m0_used=lambda: False,
    )
    mod._bind_fp8_utils(fake_mod)

    # Master switch OFF fallback (positional + default)
    fake_mod.per_token_group_quant_fp8(x, 128)
    assert recorded[-1] == (128, False, False, None, None)

    # Pre-allocated out_q passed positionally (7th arg) + use_ue8m0=True (8th arg)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    out_q_buf = torch.empty_like(x)
    fake_mod.per_token_group_quant_fp8(x, 128, 1e-10, torch.float8_e4m3fn, False, False, out_q_buf, True)
    assert recorded[-1][3] is out_q_buf and recorded[-1][4] is True

    # column_major_scales=True, group_size=64, gfx936 fallbacks all pass out_q=None & use_ue8m0=None
    fake_mod.per_token_group_quant_fp8(x, 128, column_major_scales=True)
    assert recorded[-1] == (128, True, False, None, None)
    fake_mod.per_token_group_quant_fp8(x, 64)
    assert recorded[-1] == (64, False, False, None, None)
    monkeypatch.setattr(mod, "_is_gfx938", lambda idx: False)
    fake_mod.per_token_group_quant_fp8(x, 128)
    assert recorded[-1] == (128, False, False, None, None)


# ---------------------------------------------------------------------------
# 4. lightop_fusion_pass FX graph pattern & safety tests (pure CPU synthetic FX)
# ---------------------------------------------------------------------------


def _fake_meta(shape, dtype, device="cuda:0"):
    import torch

    return SimpleNamespace(
        shape=shape,
        dtype=dtype,
        device=torch.device(device),
        ndim=len(shape),
        is_contiguous=lambda: True,
    )


def test_fusion_pass_silu_int8_and_standalone_silu_and_master_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    from torch._higher_order_ops.auto_functionalize import auto_functionalized
    import vllm._custom_ops  # noqa: F401
    from hcu_vllm_das import lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()

    # Build a synthetic post-grad FX graph: SiluAndMul(x) -> dynamic_scaled_int8_quant
    def build_silu_int8_graph():
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        s1 = g.call_function(torch.ops.aten.slice.Tensor, (x, 1, 0, 2048))
        s1.meta["val"] = _fake_meta((16, 2048), torch.bfloat16)
        c0 = g.call_function(torch.ops.prims.convert_element_type.default, (s1, torch.float32))
        neg = g.call_function(torch.ops.aten.neg.default, (c0,))
        exp = g.call_function(torch.ops.aten.exp.default, (neg,))
        add = g.call_function(torch.ops.aten.add.Tensor, (exp, 1))
        div = g.call_function(torch.ops.aten.div.Tensor, (c0, add))
        c1 = g.call_function(torch.ops.prims.convert_element_type.default, (div, torch.bfloat16))
        s2 = g.call_function(torch.ops.aten.slice.Tensor, (x, 1, 2048, 9223372036854775807))
        mul = g.call_function(torch.ops.aten.mul.Tensor, (c1, s2))
        mul.meta["val"] = _fake_meta((16, 2048), torch.bfloat16)
        res = g.call_function(torch.ops.aten.empty.memory_format, ([16, 2048],), {"dtype": torch.int8})
        res.meta["val"] = _fake_meta((16, 2048), torch.int8)
        sc = g.call_function(torch.ops.aten.empty.memory_format, ([16, 1],), {"dtype": torch.float32})
        sc.meta["val"] = _fake_meta((16, 1), torch.float32)
        af = g.call_function(
            auto_functionalized,
            (torch.ops._C.dynamic_scaled_int8_quant.default,),
            {"result": res, "input": mul, "scale": sc, "azp": None},
        )
        g1 = g.call_function(operator.getitem, (af, 1))
        g1.meta["val"] = _fake_meta((16, 2048), torch.int8)
        g2 = g.call_function(operator.getitem, (af, 2))
        g2.meta["val"] = _fake_meta((16, 1), torch.float32)
        g.output((g1, g2))
        return g

    # Patch tensor meta check so SimpleNamespace passes _node_val on CPU
    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)
    monkeypatch.setattr(mod, "_has_lightop", lambda m, a: True)
    monkeypatch.setattr(mod, "_device_arch", lambda idx=0: "gfx938")

    pass_cls = mod._build_pass_class()
    fake_cfg = SimpleNamespace(
        model_config=None,
        device_config=None,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(
                fuse_act_quant=True,
                fuse_norm_quant=True,
                uuid=lambda: "pc",
            ),
            custom_ops=[],
            debug_dump_path=None,
            splitting_ops=[],
            use_inductor_graph_partition=False,
        ),
    )

    # 1. Master ON -> fuses into hcu_silu_mul_int8_quant_lightop
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    g_on = build_silu_int8_graph()
    pass_cls(fake_cfg)(g_on)
    targets_on = [n.target for n in g_on.nodes]
    assert torch.ops.vllm.hcu_silu_mul_int8_quant_lightop.default in targets_on
    assert auto_functionalized not in targets_on

    # 2. Master OFF -> graph untouched
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    g_off = build_silu_int8_graph()
    pass_cls(fake_cfg)(g_off)
    targets_off = [n.target for n in g_off.nodes]
    assert torch.ops.vllm.hcu_silu_mul_int8_quant_lightop.default not in targets_off
    assert auto_functionalized in targets_off

    # 3. fuse_act_quant=False -> Silu+INT8 NOT fused, standalone SiluAndMul lowered
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    fake_cfg_no_act = SimpleNamespace(
        model_config=None,
        device_config=None,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(
                fuse_act_quant=False,
                fuse_norm_quant=True,
                uuid=lambda: "pc2",
            ),
            custom_ops=[],
            debug_dump_path=None,
            splitting_ops=[],
            use_inductor_graph_partition=False,
        ),
    )
    g_no_act = build_silu_int8_graph()
    pass_cls(fake_cfg_no_act)(g_no_act)
    targets_no_act = [n.target for n in g_no_act.nodes]
    assert torch.ops.vllm.hcu_silu_mul_int8_quant_lightop.default not in targets_no_act
    assert torch.ops.vllm.hcu_silu_and_mul_lightop.default in targets_no_act


def test_defunctionalize_safe_hcu_ops_preserves_placeholders() -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    from torch._higher_order_ops.auto_functionalize import auto_functionalized
    from hcu_vllm_das import lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()

    # Case 1: placeholder residual -> MUST NOT defunctionalize (EAGLE alias safety!)
    g1 = fx.Graph()
    x = g1.placeholder("x")
    r = g1.placeholder("r")
    w = g1.placeholder("w")
    res = g1.call_function(torch.ops.aten.empty.memory_format, ([4, 64],))
    sc = g1.call_function(torch.ops.aten.empty.memory_format, ([4, 1],))
    af = g1.call_function(
        auto_functionalized,
        (torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,),
        {"result": res, "x": x, "weight": w, "scale": sc, "epsilon": 1e-6, "residual": r},
    )
    g1.output((g1.call_function(operator.getitem, (af, 1)), g1.call_function(operator.getitem, (af, 2)), g1.call_function(operator.getitem, (af, 3))))
    assert mod._defunctionalize_safe_hcu_ops(g1) == 0

    # Case 2: single-use intermediate residual -> safe to defunctionalize in-place!
    g2 = fx.Graph()
    x2 = g2.placeholder("x")
    r2_in = g2.placeholder("r_in")
    w2 = g2.placeholder("w")
    r2 = g2.call_function(torch.ops.aten.add.Tensor, (r2_in, x2))
    res2 = g2.call_function(torch.ops.aten.empty.memory_format, ([4, 64],))
    sc2 = g2.call_function(torch.ops.aten.empty.memory_format, ([4, 1],))
    af2 = g2.call_function(
        auto_functionalized,
        (torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,),
        {"result": res2, "x": x2, "weight": w2, "scale": sc2, "epsilon": 1e-6, "residual": r2},
    )
    g2.output((g2.call_function(operator.getitem, (af2, 1)), g2.call_function(operator.getitem, (af2, 2)), g2.call_function(operator.getitem, (af2, 3))))
    assert mod._defunctionalize_safe_hcu_ops(g2) == 1
    assert torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default in [n.target for n in g2.nodes]
    assert auto_functionalized not in [n.target for n in g2.nodes]

    # Case 3: single-use view/slice/transpose/get_attr of placeholder MUST NOT defunctionalize!
    for make_alias in (
        lambda g, r: g.call_function(torch.ops.aten.view.default, (r, [4, 64])),
        lambda g, r: g.call_function(torch.ops.aten.slice.Tensor, (r, 0, 0, 4)),
        lambda g, r: g.call_function(torch.ops.aten.transpose.int, (r, 0, 1)),
        lambda g, r: g.get_attr("model_buf"),
    ):
        g_alias = fx.Graph()
        xa = g_alias.placeholder("x")
        ra_in = g_alias.placeholder("r")
        wa = g_alias.placeholder("w")
        ra = make_alias(g_alias, ra_in)
        resa = g_alias.call_function(torch.ops.aten.empty.memory_format, ([4, 64],))
        sca = g_alias.call_function(torch.ops.aten.empty.memory_format, ([4, 1],))
        afa = g_alias.call_function(
            auto_functionalized,
            (torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,),
            {"result": resa, "x": xa, "weight": wa, "scale": sca, "epsilon": 1e-6, "residual": ra},
        )
        g_alias.output((
            g_alias.call_function(operator.getitem, (afa, 1)),
            g_alias.call_function(operator.getitem, (afa, 2)),
            g_alias.call_function(operator.getitem, (afa, 3)),
        ))
        assert mod._defunctionalize_safe_hcu_ops(g_alias) == 0

    # Case 4a: read-vs-mutated same-node alias (x is residual) MUST NOT defunctionalize!
    g_same_xr = fx.Graph()
    xs_in = g_same_xr.placeholder("x_in")
    ws = g_same_xr.placeholder("w")
    shared_xr = g_same_xr.call_function(torch.ops.aten.add.Tensor, (xs_in, xs_in))
    ress = g_same_xr.call_function(torch.ops.aten.empty.memory_format, ([4, 64],))
    scs = g_same_xr.call_function(torch.ops.aten.empty.memory_format, ([4, 1],))
    afs = g_same_xr.call_function(
        auto_functionalized,
        (torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,),
        {"result": ress, "x": shared_xr, "weight": ws, "scale": scs, "epsilon": 1e-6, "residual": shared_xr},
    )
    g_same_xr.output((
        g_same_xr.call_function(operator.getitem, (afs, 1)),
        g_same_xr.call_function(operator.getitem, (afs, 2)),
        g_same_xr.call_function(operator.getitem, (afs, 3)),
    ))
    assert mod._defunctionalize_safe_hcu_ops(g_same_xr) == 0

    # Case 4b: duplicate mutated buffer (result is residual) MUST NOT defunctionalize!
    g_same_rr = fx.Graph()
    xrr = g_same_rr.placeholder("x_in")
    wrr = g_same_rr.placeholder("w")
    dup_buf = g_same_rr.call_function(torch.ops.aten.empty.memory_format, ([4, 64],))
    scrr = g_same_rr.call_function(torch.ops.aten.empty.memory_format, ([4, 1],))
    afrr = g_same_rr.call_function(
        auto_functionalized,
        (torch.ops.vllm.hcu_add_rms_norm_fp8_quant_lightop.default,),
        {"result": dup_buf, "x": xrr, "weight": wrr, "scale": scrr, "epsilon": 1e-6, "residual": dup_buf},
    )
    g_same_rr.output((
        g_same_rr.call_function(operator.getitem, (afrr, 1)),
        g_same_rr.call_function(operator.getitem, (afrr, 2)),
        g_same_rr.call_function(operator.getitem, (afrr, 3)),
    ))
    assert mod._defunctionalize_safe_hcu_ops(g_same_rr) == 0


def test_vllm_topk_sigmoid_guards_padding_and_int64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from vllm.model_executor.layers.fused_moe.router import base_router
    from hcu_vllm_das import grouped_topk_lightop as mod

    fallback_calls = []
    lightop_calls = []

    def fake_orig(tw, ti, tei, logits, renorm=False, bias=None, rsf=1.0):
        fallback_calls.append(ti.dtype)
        return tw, ti

    fake_mod = SimpleNamespace(vllm_topk_sigmoid=fake_orig)
    mod._bind_fused_topk_bias_router(fake_mod)
    monkeypatch.setattr(mod, "_can_use_lightop_gate", lambda **kw: True)
    monkeypatch.setattr(
        mod,
        "_run_lightop_gate",
        lambda **kw: (
            lightop_calls.append(kw["topk"]) or torch.ones((4, 8)),
            torch.zeros((4, 8), dtype=torch.int32),
        ),
    )

    tw = torch.empty((4, 8), dtype=torch.float32)
    ti32 = torch.empty((4, 8), dtype=torch.int32)
    ti64 = torch.empty((4, 8), dtype=torch.int64)
    tei = torch.empty((4, 8), dtype=torch.int32)
    logits = torch.randn(4, 256)
    bias = torch.randn(256)

    # 1. int32 + no padding -> takes LightOp
    monkeypatch.setattr(base_router, "get_moe_padding_mask", lambda n: None)
    fake_mod.vllm_topk_sigmoid(tw, ti32, tei, logits, True, bias, 1.0)
    assert lightop_calls == [8] and not fallback_calls

    # 2. int64 -> must fall back to Core to avoid cast overhead
    fake_mod.vllm_topk_sigmoid(tw, ti64, tei, logits, True, bias, 1.0)
    assert fallback_calls == [torch.int64]

    # 3. active padding mask -> must fall back to Core's native fused masking
    monkeypatch.setattr(
        base_router,
        "get_moe_padding_mask",
        lambda n: torch.tensor([False, False, True, True]),
    )
    fake_mod.vllm_topk_sigmoid(tw, ti32, tei, logits, True, bias, 1.0)
    assert fallback_calls == [torch.int64, torch.int32]
    assert lightop_calls == [8]


def test_eager_silu_and_mul_hook_respects_switches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import vllm
    from hcu_vllm_das import lightop_fusion_pass as mod

    core_calls = []
    lo_calls = []

    class FakeSiluAndMul:
        def forward_cuda(self, x):
            core_calls.append(tuple(x.shape))
            d = x.shape[-1] // 2
            return torch.nn.functional.silu(x[..., :d]) * x[..., d:]

    fake_mod = SimpleNamespace(SiluAndMul=FakeSiluAndMul)
    mod._bind_eager_silu_and_mul(fake_mod)

    def fake_lo(x_2d, out_2d):
        lo_calls.append(tuple(x_2d.shape))
        d = x_2d.shape[-1] // 2
        out_2d.copy_(torch.nn.functional.silu(x_2d[..., :d]) * x_2d[..., d:])

    monkeypatch.setattr(mod, "_resolve_lightop", lambda m, a: fake_lo)
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)

    layer = FakeSiluAndMul()
    x_cpu = torch.randn(4, 64, dtype=torch.bfloat16)
    # CPU tensor must stay on Core
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    layer.forward_cuda(x_cpu)
    assert len(core_calls) == 1 and not lo_calls

    # Pretend tensor is CUDA to verify master switch & batch invariant gates
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    layer.forward_cuda(x_cpu)
    assert len(core_calls) == 2 and not lo_calls

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", True)
    layer.forward_cuda(x_cpu)
    assert len(core_calls) == 3 and not lo_calls

    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    out = layer.forward_cuda(x_cpu)
    assert lo_calls == [(4, 64)]
    assert out.shape == (4, 32)


def test_fusion_pass_aten_fp8_quant_and_compile_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    import vllm.ir.ops  # noqa: F401
    from hcu_vllm_das import environment, lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()

    # Verify compile factor registration includes LightOp fusion identity
    registry = SimpleNamespace(environment_variables={}, compile_factors=lambda: {})
    environment.register_compile_factors(registry)
    assert "VLLM_HCU_DAS_LIGHTOP_FUSION_PASS" in registry.environment_variables
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    id_on = registry.environment_variables["VLLM_HCU_DAS_LIGHTOP_FUSION_PASS"]()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    id_off = registry.environment_variables["VLLM_HCU_DAS_LIGHTOP_FUSION_PASS"]()
    assert id_on != id_off and "enabled=1" in id_on and "enabled=0" in id_off

    # Build synthetic FX graph matching QuantFP8.forward_native after SiluAndMul
    def build_silu_aten_fp8_graph(*, with_scale_ub: bool = False):
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        s1 = g.call_function(torch.ops.aten.slice.Tensor, (x, 1, 0, 2048))
        s1.meta["val"] = _fake_meta((16, 2048), torch.bfloat16)
        silu = g.call_function(torch.ops.aten.silu.default, (s1,))
        s2 = g.call_function(torch.ops.aten.slice.Tensor, (x, 1, 2048, 9223372036854775807))
        y = g.call_function(torch.ops.aten.mul.Tensor, (silu, s2))
        y.meta["val"] = _fake_meta((16, 2048), torch.bfloat16)
        v = g.call_function(torch.ops.aten.view.default, (y, [-1, 2048]))
        v.meta["val"] = _fake_meta((16, 2048), torch.bfloat16)
        ab = g.call_function(torch.ops.aten.abs.default, (v,))
        am = g.call_function(torch.ops.aten.amax.default, (ab, [-1]))
        uq = g.call_function(torch.ops.aten.unsqueeze.default, (am, -1))
        tf = g.call_function(torch.ops.prims.convert_element_type.default, (uq, torch.float32))
        if with_scale_ub:
            ub = g.placeholder("ub")
            tf = g.call_function(torch.ops.aten.clamp_max.Tensor, (tf, ub))
        dv = g.call_function(torch.ops.aten.div.Tensor, (tf, 448.0))
        sc = g.call_function(torch.ops.aten.clamp_min.default, (dv, 4.359654e-6))
        sc.meta["val"] = _fake_meta((16, 1), torch.float32)
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (v, torch.float32))
        rc = g.call_function(torch.ops.aten.reciprocal.default, (sc,))
        ml = g.call_function(torch.ops.aten.mul.Tensor, (xf, rc))
        cl = g.call_function(torch.ops.aten.clamp_min.default, (ml, -448.0))
        ch = g.call_function(torch.ops.aten.clamp_max.default, (cl, 448.0))
        qf = g.call_function(torch.ops.prims.convert_element_type.default, (ch, torch.float8_e4m3fn))
        qf.meta["val"] = _fake_meta((16, 2048), torch.float8_e4m3fn)
        g.output((qf, sc))
        return g

    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)
    monkeypatch.setattr(mod, "_has_lightop", lambda m, a: True)
    monkeypatch.setattr(mod, "_device_arch", lambda idx=0: "gfx938")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    pass_cls = mod._build_pass_class()
    # Default VLLM_COMPILE sets custom_ops=['none'] and pass_config flags False
    cfg_none = SimpleNamespace(
        model_config=None,
        device_config=None,
        optimization_level=None,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(
                fuse_act_quant=False,
                fuse_norm_quant=False,
                uuid=lambda: "pc_none",
            ),
            custom_ops=["+sparse_attn_indexer", "none"],
            debug_dump_path=None,
            splitting_ops=[],
            use_inductor_graph_partition=False,
        ),
    )

    g_fp8 = build_silu_aten_fp8_graph(with_scale_ub=False)
    p = pass_cls(cfg_none)
    p(g_fp8)
    assert p.last_counts.get("silu_mul_fp8_quant") == 1
    assert torch.ops.vllm.hcu_silu_mul_fp8_quant_lightop.default in [n.target for n in g_fp8.nodes]

    # scale_ub must NOT fuse into LightOp FP8 quant
    g_ub = build_silu_aten_fp8_graph(with_scale_ub=True)
    p2 = pass_cls(cfg_none)
    p2(g_ub)
    assert p2.last_counts.get("silu_mul_fp8_quant", 0) == 0


def test_install_registers_custom_ops_eagerly_for_aot_cache_reload() -> None:
    torch = pytest.importorskip("torch")
    from hcu_vllm_das import (
        fp8_group_quant_lightop,
        grouped_topk_lightop,
        layer_norm,
        lightop_fusion_pass,
    )

    grouped_topk_lightop.install()
    layer_norm.install()
    fp8_group_quant_lightop.install()
    lightop_fusion_pass.install()

    for op_name in (
        "hcu_moe_fused_gate_lightop",
        "hcu_layer_norm_lightop",
        "hcu_per_token_group_quant_fp8_lightop",
        "hcu_silu_mul_int8_quant_lightop",
        "hcu_silu_mul_fp8_quant_lightop",
        "hcu_silu_and_mul_lightop",
        "hcu_fused_add_rmsnorm_int8_quant_lightop",
        "hcu_rms_norm_fp8_quant_lightop",
        "hcu_add_rms_norm_fp8_quant_lightop",
        "hcu_gemma_rms_norm_fp8_quant_lightop",
        "hcu_gemma_add_rms_norm_fp8_quant_lightop",
        "hcu_gemma_rms_norm_int8_quant_lightop",
    ):
        assert hasattr(torch.ops.vllm, op_name), f"missing eager registration: {op_name}"


def test_fusion_pass_rejects_3d_nonidentity_view_custom_floor_and_topo_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    import vllm.ir.ops  # noqa: F401
    from hcu_vllm_das import lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()
    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)
    monkeypatch.setattr(mod, "_has_lightop", lambda m, a: True)
    monkeypatch.setattr(mod, "_device_arch", lambda idx=0: "gfx938")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    pass_cls = mod._build_pass_class()
    cfg = SimpleNamespace(
        model_config=None,
        device_config=None,
        optimization_level=None,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(
                fuse_act_quant=True,
                fuse_norm_quant=True,
                uuid=lambda: "pc_strict",
            ),
            custom_ops=[],
            debug_dump_path=None,
            splitting_ops=[],
            use_inductor_graph_partition=False,
        ),
    )

    def build_aten_silu_fp8(*, in_shape=(16, 4096), view_shape=None, floor=4.359654e-6, early_scale_user=False):
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta(in_shape, torch.bfloat16)
        d = in_shape[-1] // 2
        y_shape = (*in_shape[:-1], d)
        v_shape = view_shape or y_shape
        s_shape = (*v_shape[:-1], 1)
        s1 = g.call_function(torch.ops.aten.slice.Tensor, (x, len(in_shape) - 1, 0, d))
        s1.meta["val"] = _fake_meta(y_shape, torch.bfloat16)
        silu = g.call_function(torch.ops.aten.silu.default, (s1,))
        s2 = g.call_function(torch.ops.aten.slice.Tensor, (x, len(in_shape) - 1, d, 9223372036854775807))
        y = g.call_function(torch.ops.aten.mul.Tensor, (silu, s2))
        y.meta["val"] = _fake_meta(y_shape, torch.bfloat16)
        v = g.call_function(torch.ops.aten.view.default, (y, list(v_shape)))
        v.meta["val"] = _fake_meta(v_shape, torch.bfloat16)
        ab = g.call_function(torch.ops.aten.abs.default, (v,))
        am = g.call_function(torch.ops.aten.amax.default, (ab, [-1]))
        uq = g.call_function(torch.ops.aten.unsqueeze.default, (am, -1))
        tf = g.call_function(torch.ops.prims.convert_element_type.default, (uq, torch.float32))
        dv = g.call_function(torch.ops.aten.div.Tensor, (tf, 448.0))
        sc = g.call_function(torch.ops.aten.clamp_min.default, (dv, floor))
        sc.meta["val"] = _fake_meta(s_shape, torch.float32)
        extra_out = None
        if early_scale_user:
            # Consumes scale_node BEFORE qf (would trigger use-before-def if fused at qf!)
            extra_out = g.call_function(torch.ops.aten.mul.Scalar, (sc, 2.0))
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (v, torch.float32))
        rc = g.call_function(torch.ops.aten.reciprocal.default, (sc,))
        ml = g.call_function(torch.ops.aten.mul.Tensor, (xf, rc))
        cl = g.call_function(torch.ops.aten.clamp_min.default, (ml, -448.0))
        ch = g.call_function(torch.ops.aten.clamp_max.default, (cl, 448.0))
        qf = g.call_function(torch.ops.prims.convert_element_type.default, (ch, torch.float8_e4m3fn))
        qf.meta["val"] = _fake_meta(v_shape, torch.float8_e4m3fn)
        g.output((qf, sc, extra_out) if extra_out is not None else (qf, sc))
        return g

    # 1. 3D input [2, 3, 128] must NOT fuse
    g3d = build_aten_silu_fp8(in_shape=(2, 3, 128))
    p = pass_cls(cfg); p(g3d); g3d.lint()
    assert p.last_counts.get("silu_mul_fp8_quant", 0) == 0

    # 2. Non-identity reshape [2, 3, 64] -> [3, 2, 64] or [4, 2048] -> [2, 4096] must NOT strip view
    gnonid = build_aten_silu_fp8(in_shape=(4, 4096), view_shape=(2, 4096))
    p = pass_cls(cfg); p(gnonid); gnonid.lint()
    assert p.last_counts.get("silu_mul_fp8_quant", 0) == 0

    # 3. Custom scale floor 5e-4 != 4.359654e-6 must NOT fuse
    gfloor = build_aten_silu_fp8(floor=5e-4)
    p = pass_cls(cfg); p(gfloor); gfloor.lint()
    assert p.last_counts.get("silu_mul_fp8_quant", 0) == 0

    # 4. Early consumer of scale_node before qf must NOT create use-before-def
    gtopo = build_aten_silu_fp8(early_scale_user=True)
    p = pass_cls(cfg); p(gtopo); gtopo.lint()
    assert p.last_counts.get("silu_mul_fp8_quant", 0) == 0

    # 5. Stage 2b intermediate consumer of residual (ir_users[1]) before quant_node + variance_size_override kwarg
    from torch._higher_order_ops.auto_functionalize import auto_functionalized
    import vllm._custom_ops  # noqa: F401

    def build_add_rms_int8(*, early_res_user=False, var_override_kw=None):
        g = fx.Graph()
        x = g.placeholder("x"); x.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        r = g.placeholder("r"); r.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        w = g.placeholder("w"); w.meta["val"] = _fake_meta((4096,), torch.bfloat16)
        kw = {"variance_size_override": var_override_kw} if var_override_kw is not None else {}
        ir = g.call_function(torch.ops.vllm_ir.fused_add_rms_norm.default, (x, r, w, 1e-6), kw)
        y = g.call_function(operator.getitem, (ir, 0)); y.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        r2 = g.call_function(operator.getitem, (ir, 1)); r2.meta["val"] = _fake_meta((16, 4096), torch.bfloat16)
        early = g.call_function(torch.ops.aten.mul.Scalar, (r2, 2.0)) if early_res_user else None
        res = g.call_function(torch.ops.aten.empty.memory_format, ([16, 4096],), {"dtype": torch.int8})
        res.meta["val"] = _fake_meta((16, 4096), torch.int8)
        sc = g.call_function(torch.ops.aten.empty.memory_format, ([16, 1],), {"dtype": torch.float32})
        sc.meta["val"] = _fake_meta((16, 1), torch.float32)
        af = g.call_function(
            auto_functionalized,
            (torch.ops._C.dynamic_scaled_int8_quant.default,),
            {"result": res, "input": y, "scale": sc, "azp": None},
        )
        g1 = g.call_function(operator.getitem, (af, 1)); g1.meta["val"] = _fake_meta((16, 4096), torch.int8)
        g2 = g.call_function(operator.getitem, (af, 2)); g2.meta["val"] = _fake_meta((16, 1), torch.float32)
        g.output((g1, g2, r2, early) if early is not None else (g1, g2, r2))
        return g

    g_early_r = build_add_rms_int8(early_res_user=True)
    p = pass_cls(cfg); p(g_early_r); g_early_r.lint()
    assert p.last_counts.get("add_rms_int8_quant", 0) == 0

    g_var_kw = build_add_rms_int8(var_override_kw=64)
    p = pass_cls(cfg); p(g_var_kw); g_var_kw.lint()
    assert p.last_counts.get("add_rms_int8_quant", 0) == 0

    # 6. Mixed-precision SiLU: gate cast to FP16 * BF16 up -> FP32 output MUST NOT fuse!
    def build_silu_standalone(gate_out_dtype, mul_out_dtype):
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, 128), torch.bfloat16)
        gate = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 0, 64))
        gate.meta["val"] = _fake_meta((2, 64), torch.bfloat16)
        up = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 64, 128))
        up.meta["val"] = _fake_meta((2, 64), torch.bfloat16)
        gf = g.call_function(torch.ops.prims.convert_element_type.default, (gate, torch.float32))
        gf.meta["val"] = _fake_meta((2, 64), torch.float32)
        sig = g.call_function(torch.ops.aten.sigmoid.default, (gf,))
        sig.meta["val"] = _fake_meta((2, 64), torch.float32)
        s = g.call_function(torch.ops.aten.mul.Tensor, (gf, sig))
        s.meta["val"] = _fake_meta((2, 64), torch.float32)
        sc = g.call_function(torch.ops.prims.convert_element_type.default, (s, gate_out_dtype))
        sc.meta["val"] = _fake_meta((2, 64), gate_out_dtype)
        out = g.call_function(torch.ops.aten.mul.Tensor, (sc, up))
        out.meta["val"] = _fake_meta((2, 64), mul_out_dtype)
        g.output(out)
        return g

    g_mixed = build_silu_standalone(torch.float16, torch.float32)
    p = pass_cls(cfg); p(g_mixed); g_mixed.lint()
    assert p.last_counts.get("silu_and_mul", 0) == 0

    g_bf16 = build_silu_standalone(torch.bfloat16, torch.bfloat16)
    p = pass_cls(cfg); p(g_bf16); g_bf16.lint()
    assert p.last_counts.get("silu_and_mul", 0) == 1

    # 7. Functional FP8/INT8 quant with padded buffers (num_token_padding=17 > M=1) MUST NOT fuse!
    g_pad_fp8 = fx.Graph()
    xp = g_pad_fp8.placeholder("x")
    xp.meta["val"] = _fake_meta((1, 128), torch.bfloat16)
    gp = g_pad_fp8.call_function(torch.ops.aten.slice.Tensor, (xp, -1, 0, 64))
    gp.meta["val"] = _fake_meta((1, 64), torch.bfloat16)
    up = g_pad_fp8.call_function(torch.ops.aten.slice.Tensor, (xp, -1, 64, 128))
    up.meta["val"] = _fake_meta((1, 64), torch.bfloat16)
    sp = g_pad_fp8.call_function(torch.ops.aten.silu.default, (gp,))
    sp.meta["val"] = _fake_meta((1, 64), torch.bfloat16)
    mp = g_pad_fp8.call_function(torch.ops.aten.mul.Tensor, (sp, up))
    mp.meta["val"] = _fake_meta((1, 64), torch.bfloat16)
    res_p = g_pad_fp8.call_function(torch.ops.aten.empty.memory_format, ([17, 64],), {"dtype": torch.float8_e4m3fn})
    res_p.meta["val"] = _fake_meta((17, 64), torch.float8_e4m3fn)
    sc_p = g_pad_fp8.call_function(torch.ops.aten.empty.memory_format, ([17, 1],), {"dtype": torch.float32})
    sc_p.meta["val"] = _fake_meta((17, 1), torch.float32)
    af_p = g_pad_fp8.call_function(
        auto_functionalized,
        (torch.ops._C.dynamic_per_token_scaled_fp8_quant.default,),
        {"result": res_p, "input": mp, "scale": sc_p, "scale_ub": None},
    )
    gp1 = g_pad_fp8.call_function(operator.getitem, (af_p, 1)); gp1.meta["val"] = _fake_meta((17, 64), torch.float8_e4m3fn)
    gp2 = g_pad_fp8.call_function(operator.getitem, (af_p, 2)); gp2.meta["val"] = _fake_meta((17, 1), torch.float32)
    g_pad_fp8.output((gp1, gp2))
    p = pass_cls(cfg); p(g_pad_fp8); g_pad_fp8.lint()
    assert p.last_counts.get("silu_mul_fp8_quant", 0) == 0

    # 8. Core-fused rms_norm_dynamic_per_token_quant with padded [17, 64] buffers on [1, 64] input must be rejected.
    core_rms_fp8 = getattr(torch.ops._C, "rms_norm_dynamic_per_token_quant", None)
    if core_rms_fp8 is not None:
        g_pad_rms = fx.Graph()
        xr = g_pad_rms.placeholder("x"); xr.meta["val"] = _fake_meta((1, 64), torch.bfloat16)
        wr = g_pad_rms.placeholder("w"); wr.meta["val"] = _fake_meta((64,), torch.bfloat16)
        rr = g_pad_rms.call_function(torch.ops.aten.empty.memory_format, ([17, 64],), {"dtype": torch.float8_e4m3fn})
        rr.meta["val"] = _fake_meta((17, 64), torch.float8_e4m3fn)
        sr = g_pad_rms.call_function(torch.ops.aten.empty.memory_format, ([17, 1],), {"dtype": torch.float32})
        sr.meta["val"] = _fake_meta((17, 1), torch.float32)
        af_r = g_pad_rms.call_function(
            auto_functionalized,
            (core_rms_fp8.default,),
            {"result": rr, "input": xr, "weight": wr, "scale": sr, "epsilon": 1e-6, "scale_ub": None, "residual": None},
        )
        gr1 = g_pad_rms.call_function(operator.getitem, (af_r, 1)); gr1.meta["val"] = _fake_meta((17, 64), torch.float8_e4m3fn)
        gr2 = g_pad_rms.call_function(operator.getitem, (af_r, 2)); gr2.meta["val"] = _fake_meta((17, 1), torch.float32)
        g_pad_rms.output((gr1, gr2))
        p = pass_cls(cfg); p(g_pad_rms); g_pad_rms.lint()
        assert p.last_counts.get("rms_fp8_quant", 0) == 0


def test_provider_lookup_never_locks_during_dynamo_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from hcu_vllm_das import fp8_group_quant_lightop, grouped_topk_lightop, layer_norm

    class _ForbiddenLock:
        def __enter__(self):
            raise AssertionError("Lock must never be acquired during Dynamo tracing")

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    for mod, fn_name in (
        (layer_norm, "_get_lightop_layer_norm"),
        (grouped_topk_lightop, "_get_lightop_moe_fused_gate"),
        (fp8_group_quant_lightop, "_get_lightop_group_quant"),
    ):
        monkeypatch.setattr(mod, "_PROVIDER", None)
        monkeypatch.setattr(mod, "_PROVIDER_FAILED", False)
        monkeypatch.setattr(mod, "_LOCK", _ForbiddenLock())
        assert getattr(mod, fn_name)() is None


def test_fake_quant_outputs_contiguous_for_transposed_inputs_and_gemma_alpha(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    from hcu_vllm_das import lightop_fusion_pass as mod

    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)

    x_t = torch.empty((8, 16), dtype=torch.bfloat16).transpose(0, 1)
    r_t = torch.empty((8, 16), dtype=torch.bfloat16).transpose(0, 1)
    w = torch.empty((8,), dtype=torch.bfloat16)
    w_f32 = torch.empty((8,), dtype=torch.float32)
    assert not x_t.is_contiguous() and not r_t.is_contiguous()

    q1, s1, r1 = mod._fused_add_rmsnorm_int8_quant_fake(x_t, r_t, w, 1e-6)
    assert q1.is_contiguous() and s1.is_contiguous() and r1.is_contiguous()
    assert q1.shape == x_t.shape and r1.shape == r_t.shape

    q2, s2 = mod._rms_norm_fp8_quant_fake(x_t, w, 1e-6)
    assert q2.is_contiguous() and s2.is_contiguous() and q2.shape == x_t.shape

    q3, s3 = mod._gemma_rms_norm_fp8_quant_fake(x_t, w, 1e-6)
    assert q3.is_contiguous() and s3.is_contiguous() and q3.shape == x_t.shape

    q4, s4 = mod._gemma_rms_norm_int8_quant_fake(x_t, w_f32, 1e-6)
    assert q4.is_contiguous() and s4.is_contiguous() and q4.shape == x_t.shape

    # _match_gemma_weight must reject non-unit alpha (e.g. w + 1.0 * alpha=2)
    def make_gemma_add(kwargs):
        g = fx.Graph()
        rw = g.placeholder("w")
        rw.meta["val"] = _fake_meta((64,), torch.bfloat16)
        wf = g.call_function(torch.ops.prims.convert_element_type.default, (rw, torch.float32))
        add = g.call_function(torch.ops.aten.add.Tensor, (wf, 1.0), kwargs)
        return add

    assert mod._match_gemma_weight(make_gemma_add({}), torch.bfloat16) is not None
    assert mod._match_gemma_weight(make_gemma_add({"alpha": 1.0}), torch.bfloat16) is not None
    assert mod._match_gemma_weight(make_gemma_add({"alpha": 2.0}), torch.bfloat16) is None
    assert mod._match_gemma_weight(make_gemma_add({"alpha": True}), torch.bfloat16) is None

    # _match_gemma_weight must reject non-contiguous 1-D weight views (e.g. stride-2 slice)
    g_nc = fx.Graph()
    rw_nc = g_nc.placeholder("w_nc")
    rw_nc.meta["val"] = SimpleNamespace(
        shape=(64,),
        ndim=1,
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="cuda", index=0),
        is_contiguous=lambda: False,
    )
    wf_nc = g_nc.call_function(torch.ops.prims.convert_element_type.default, (rw_nc, torch.float32))
    add_nc = g_nc.call_function(torch.ops.aten.add.Tensor, (wf_nc, 1.0))
    assert mod._match_gemma_weight(add_nc, torch.bfloat16) is None


def test_decomposed_silu_alpha_and_symbolic_half_width_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import operator
    torch = pytest.importorskip("torch")
    from torch import fx
    from hcu_vllm_das import lightop_fusion_pass as mod

    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)

    # 1. Decomposed SiLU denominator must reject non-unit alpha (e.g. exp(-x) + 1.0 * 2.0)
    def make_decomposed_silu(add_kwargs):
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((4, 32), torch.bfloat16)
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (x, torch.float32))
        neg = g.call_function(torch.ops.aten.neg.default, (xf,))
        exp_n = g.call_function(torch.ops.aten.exp.default, (neg,))
        add_n = g.call_function(torch.ops.aten.add.Tensor, (exp_n, 1.0), add_kwargs)
        div_n = g.call_function(torch.ops.aten.div.Tensor, (xf, add_n))
        out = g.call_function(torch.ops.prims.convert_element_type.default, (div_n, torch.bfloat16))
        out.meta["val"] = _fake_meta((4, 32), torch.bfloat16)
        return out

    assert mod._match_silu_input(make_decomposed_silu({})) is not None
    assert mod._match_silu_input(make_decomposed_silu({"alpha": 1.0})) is not None
    assert mod._match_silu_input(make_decomposed_silu({"alpha": 2.0})) is None
    assert mod._match_silu_input(make_decomposed_silu({"alpha": True})) is None

    # 2. Symbolic half-width must require sym_size(x, last_dim) // 2 and matching half-width slices
    class _SymHalf:
        def __init__(self, name: str, scale: int = 1):
            self.name = name
            self.scale = scale

        def __mul__(self, other: int):
            return _SymHalf(self.name, self.scale * other)

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _SymHalf) and self.name == other.name and self.scale == other.scale

    sym_full = _SymHalf("D", 2)
    sym_half = _SymHalf("D", 1)

    def make_symbolic_silu_mul(sym_axis: int, gate_w, up_w, out_w):
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, sym_full), torch.bfloat16)
        sz = g.call_function(torch.ops.aten.sym_size.int, (x, sym_axis))
        half = g.call_function(operator.floordiv, (sz, 2))
        s1 = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 0, half))
        s1.meta["val"] = _fake_meta((2, gate_w), torch.bfloat16)
        s2 = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, half, 9223372036854775807))
        s2.meta["val"] = _fake_meta((2, up_w), torch.bfloat16)
        si = g.call_function(torch.ops.aten.silu.default, (s1,))
        si.meta["val"] = _fake_meta((2, gate_w), torch.bfloat16)
        mul = g.call_function(torch.ops.aten.mul.Tensor, (si, s2))
        mul.meta["val"] = _fake_meta((2, out_w), torch.bfloat16)
        return mul

    # Wrong axis (batch dim 0 instead of last dim) must be rejected
    assert mod._match_silu_and_mul(make_symbolic_silu_mul(0, 1, 31, 31), ()) is None
    assert mod._match_silu_and_mul(make_symbolic_silu_mul(0, sym_half, sym_half, sym_half), ()) is None
    # Mismatched slice widths even on last dim must be rejected
    assert mod._match_silu_and_mul(make_symbolic_silu_mul(-1, 1, 31, 31), ()) is None
    # Valid sym_size(x, -1) // 2 with matching half-widths is accepted
    assert mod._match_silu_and_mul(make_symbolic_silu_mul(-1, sym_half, sym_half, sym_half), ()) is not None
    assert mod._match_silu_and_mul(make_symbolic_silu_mul(1, sym_half, sym_half, sym_half), ()) is not None

    # Inductor post-grad symbolic placeholder (arg1_1 with val=s27 == x.shape[-1])
    def make_placeholder_silu_mul(ph_val):
        g = fx.Graph()
        s_node = g.placeholder("s_dim")
        s_node.meta["val"] = ph_val
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, sym_full), torch.bfloat16)
        half = g.call_function(operator.floordiv, (s_node, 2))
        s1 = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 0, half))
        s1.meta["val"] = _fake_meta((2, sym_half), torch.bfloat16)
        s2 = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, half, 9223372036854775807))
        s2.meta["val"] = _fake_meta((2, sym_half), torch.bfloat16)
        si = g.call_function(torch.ops.aten.silu.default, (s1,))
        si.meta["val"] = _fake_meta((2, sym_half), torch.bfloat16)
        mul = g.call_function(torch.ops.aten.mul.Tensor, (si, s2))
        mul.meta["val"] = _fake_meta((2, sym_half), torch.bfloat16)
        return mul

    assert mod._match_silu_and_mul(make_placeholder_silu_mul(sym_full), ()) is not None
    assert mod._match_silu_and_mul(make_placeholder_silu_mul(_SymHalf("B", 2)), ()) is None


def test_inplace_buffer_rejects_same_dtype_convert_element_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    from hcu_vllm_das import lightop_fusion_pass as mod

    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)

    g = fx.Graph()
    ph = g.placeholder("caller_buf")
    ph.meta["val"] = _fake_meta((8, 64), torch.bfloat16)

    # Same-dtype convert_element_type is a zero-copy alias -> MUST be rejected!
    same_cast = g.call_function(torch.ops.prims.convert_element_type.default, (ph, torch.bfloat16))
    same_cast.meta["val"] = _fake_meta((8, 64), torch.bfloat16)
    g.call_function(torch.ops.aten.abs.default, (same_cast,))
    assert mod._is_safe_inplace_buffer(same_cast) is False

    # Cross-dtype convert_element_type allocates fresh storage -> allowed for single-use.
    cross_cast = g.call_function(torch.ops.prims.convert_element_type.default, (ph, torch.float32))
    cross_cast.meta["val"] = _fake_meta((8, 64), torch.float32)
    g.call_function(torch.ops.aten.abs.default, (cross_cast,))
    assert mod._is_safe_inplace_buffer(cross_cast) is True

    # Missing source metadata -> conservative False.
    ph_nometa = g.placeholder("nometa")
    unknown_cast = g.call_function(torch.ops.prims.convert_element_type.default, (ph_nometa, torch.float32))
    unknown_cast.meta["val"] = _fake_meta((8, 64), torch.float32)
    g.call_function(torch.ops.aten.abs.default, (unknown_cast,))
    assert mod._is_safe_inplace_buffer(unknown_cast) is False


def test_quant_buf_shapes_match_avoids_symint_hint_specialization() -> None:
    torch = pytest.importorskip("torch")
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
    from torch._dynamo.source import LocalSource
    from hcu_vllm_das import lightop_fusion_pass as mod

    shape_env = ShapeEnv()
    # Trace hint matches num_token_padding = 17 exactly; bare `res.shape[0] == s0`
    # would evaluate the hint to True AND inject a spurious `s0 == 17` guard!
    s0 = shape_env.create_symintnode(
        shape_env.create_symbol(17, source=LocalSource("m")),
        hint=17,
        source=LocalSource("m"),
    )
    assert len(shape_env.guards) == 0

    res_padded = SimpleNamespace(ndim=2, shape=(17, 64))
    scale_padded = SimpleNamespace(ndim=2, shape=(17, 1))
    assert mod._quant_buf_shapes_match(res_padded, scale_padded, s0, 64) is False
    assert len(shape_env.guards) == 0  # Zero specialization guards injected!

    # Symbolic-vs-symbolic with same symbol returns True without adding guards.
    res_sym = SimpleNamespace(ndim=2, shape=(s0, 64))
    scale_sym = SimpleNamespace(ndim=2, shape=(s0, 1))
    assert mod._quant_buf_shapes_match(res_sym, scale_sym, s0, 64) is True
    assert len(shape_env.guards) == 0

    # Symbolic Max(17, s0) vs s0 returns False without evaluating hint or adding guards.
    s_max = torch.sym_max(17, s0)
    res_sym_pad = SimpleNamespace(ndim=2, shape=(s_max, 64))
    scale_sym_pad = SimpleNamespace(ndim=2, shape=(s_max, 1))
    assert mod._quant_buf_shapes_match(res_sym_pad, scale_sym_pad, s0, 64) is False
    assert len(shape_env.guards) == 0
    del DimDynamic


def test_aten_fp8_quant_rejects_kwarg_keepdim_true_with_unsqueeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import fx
    from hcu_vllm_das import lightop_fusion_pass as mod

    monkeypatch.setattr(mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None)

    def _build(keepdim_kwarg: bool):
        g = fx.Graph()
        y = g.placeholder("y")
        y.meta["val"] = _fake_meta((2, 16), torch.bfloat16)
        ab = g.call_function(torch.ops.aten.abs.default, (y,))
        am = g.call_function(torch.ops.aten.amax.default, (ab, [-1]), {"keepdim": keepdim_kwarg})
        uq = g.call_function(torch.ops.aten.unsqueeze.default, (am, -1))
        tf = g.call_function(torch.ops.prims.convert_element_type.default, (uq, torch.float32))
        dv = g.call_function(torch.ops.aten.div.Tensor, (tf, 448.0))
        sc = g.call_function(torch.ops.aten.clamp_min.default, (dv, 4.359654e-6))
        sc.meta["val"] = _fake_meta((2, 1, 1) if keepdim_kwarg else (2, 1), torch.float32)
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (y, torch.float32))
        rc = g.call_function(torch.ops.aten.reciprocal.default, (sc,))
        ml = g.call_function(torch.ops.aten.mul.Tensor, (xf, rc))
        cl = g.call_function(torch.ops.aten.clamp_min.default, (ml, -448.0))
        ch = g.call_function(torch.ops.aten.clamp_max.default, (cl, 448.0))
        qf = g.call_function(torch.ops.prims.convert_element_type.default, (ch, torch.float8_e4m3fn))
        qf.meta["val"] = _fake_meta((2, 2, 16) if keepdim_kwarg else (2, 16), torch.float8_e4m3fn)
        return qf

    assert mod._match_aten_dyn_fp8_quant(_build(keepdim_kwarg=True)) is None
    assert mod._match_aten_dyn_fp8_quant(_build(keepdim_kwarg=False)) is not None


@pytest.mark.parametrize(
    "arch_map",
    [
        {0: "gfx938", 1: "gfx936"},
        {0: "gfx936", 1: "gfx938"},
    ],
    ids=["dev0-938-dev1-936", "dev0-936-dev1-938"],
)
def test_fp8_fusion_uses_actual_graph_device_arch_on_heterogeneous_gpus(
    monkeypatch: pytest.MonkeyPatch,
    arch_map: dict[int, str],
) -> None:
    """Same pass instance must fuse FP8 subgraphs ONLY on actual gfx938 device nodes."""
    import operator
    torch = pytest.importorskip("torch")
    from torch import fx
    from torch._higher_order_ops.auto_functionalize import auto_functionalized
    from hcu_vllm_das import lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(mod, "_device_arch", lambda idx=0: arch_map.get(idx, ""))
    monkeypatch.setattr(mod, "_current_device_index", lambda: 0)
    monkeypatch.setattr(
        mod, "_visible_device_arches", lambda: tuple(arch_map[i] for i in sorted(arch_map))
    )
    monkeypatch.setattr(mod, "_has_lightop", lambda m, a: True)
    monkeypatch.setattr(
        mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    cfg = SimpleNamespace(
        model_config=None,
        device_config=None,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(
                fuse_act_quant=True,
                fuse_norm_quant=True,
                uuid=lambda: "pc",
            ),
            custom_ops=(),
            debug_dump_path=None,
            splitting_ops=[],
            use_inductor_graph_partition=False,
        ),
    )
    pass_cls = mod._build_pass_class()
    fusion_pass = pass_cls(cfg)

    def _build_aten_silu_fp8_graph(device_str: str) -> fx.Graph:
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, 256), torch.bfloat16, device=device_str)
        gate = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 0, 128))
        gate.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device=device_str)
        up = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 128, 256))
        up.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device=device_str)
        sg = g.call_function(torch.ops.aten.silu.default, (gate,))
        sg.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device=device_str)
        y = g.call_function(torch.ops.aten.mul.Tensor, (sg, up))
        y.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device=device_str)
        ab = g.call_function(torch.ops.aten.abs.default, (y,))
        am = g.call_function(torch.ops.aten.amax.default, (ab, [-1], True))
        tf = g.call_function(torch.ops.prims.convert_element_type.default, (am, torch.float32))
        dv = g.call_function(torch.ops.aten.div.Tensor, (tf, 448.0))
        sc = g.call_function(torch.ops.aten.clamp_min.default, (dv, 4.359654e-6))
        sc.meta["val"] = _fake_meta((2, 1), torch.float32, device=device_str)
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (y, torch.float32))
        rc = g.call_function(torch.ops.aten.reciprocal.default, (sc,))
        ml = g.call_function(torch.ops.aten.mul.Tensor, (xf, rc))
        cl = g.call_function(torch.ops.aten.clamp_min.default, (ml, -448.0))
        ch = g.call_function(torch.ops.aten.clamp_max.default, (cl, 448.0))
        qf = g.call_function(torch.ops.prims.convert_element_type.default, (ch, torch.float8_e4m3fn))
        qf.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device=device_str)
        g.output((qf, sc))
        return g

    def _build_core_rms_fp8_graph(device_str: str) -> fx.Graph:
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device=device_str)
        w = g.placeholder("w")
        w.meta["val"] = _fake_meta((128,), torch.bfloat16, device=device_str)
        res = g.call_function(torch.ops.aten.empty.memory_format, ([2, 128],))
        res.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device=device_str)
        sc = g.call_function(torch.ops.aten.empty.memory_format, ([2, 1],))
        sc.meta["val"] = _fake_meta((2, 1), torch.float32, device=device_str)
        af = g.call_function(
            auto_functionalized,
            args=(torch.ops._C.rms_norm_dynamic_per_token_quant.default,),
            kwargs={"result": res, "input": x, "weight": w, "scale": sc, "epsilon": 1e-6},
        )
        g_res = g.call_function(operator.getitem, (af, 1))
        g_res.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device=device_str)
        g_sc = g.call_function(operator.getitem, (af, 2))
        g_sc.meta["val"] = _fake_meta((2, 1), torch.float32, device=device_str)
        g.output((g_res, g_sc))
        return g

    # Process cuda:0 and cuda:1 sequentially on the SAME pass instance.
    for dev_idx in (0, 1):
        dev_str = f"cuda:{dev_idx}"
        expect_fp8 = 1 if arch_map[dev_idx] == "gfx938" else 0

        g_silu = _build_aten_silu_fp8_graph(dev_str)
        fusion_pass(g_silu)
        assert fusion_pass.last_counts.get("silu_mul_fp8_quant", 0) == expect_fp8

        g_rms = _build_core_rms_fp8_graph(dev_str)
        fusion_pass(g_rms)
        assert fusion_pass.last_counts.get("rms_fp8_quant", 0) == expect_fp8

    # Missing/unindexed `torch.device("cuda")` (index=None) MUST conservatively keep original graph.
    g_unindexed = _build_aten_silu_fp8_graph("cuda")
    fusion_pass(g_unindexed)
    assert fusion_pass.last_counts.get("silu_mul_fp8_quant", 0) == 0
    g_rms_unindexed = _build_core_rms_fp8_graph("cuda")
    fusion_pass(g_rms_unindexed)
    assert fusion_pass.last_counts.get("rms_fp8_quant", 0) == 0

    # Pass cache uuid() reflects visible device architecture ordering.
    u1 = fusion_pass.uuid()
    monkeypatch.setattr(mod, "_visible_device_arches", lambda: ("gfx936", "gfx936"))
    u2 = fusion_pass.uuid()
    assert u1 != u2


def test_fp8_fusions_honor_quant_fp8_opt_out_while_keeping_standalone_lowerings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """custom_ops=['none', '-quant_fp8'] must disable FP8 fusions while keeping standalone lowerings."""
    import operator
    torch = pytest.importorskip("torch")
    from torch import fx
    from torch._higher_order_ops.auto_functionalize import auto_functionalized
    from hcu_vllm_das import lightop_fusion_pass as mod

    mod.ensure_custom_ops_registered()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(mod, "_device_arch", lambda idx=0: "gfx938")
    monkeypatch.setattr(mod, "_current_device_index", lambda: 0)
    monkeypatch.setattr(mod, "_visible_device_arches", lambda: ("gfx938",))
    monkeypatch.setattr(mod, "_has_lightop", lambda m, a: True)
    monkeypatch.setattr(
        mod, "_node_val", lambda n: n.meta.get("val") if isinstance(n, fx.Node) else None
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _make_pass(custom_ops: tuple[str, ...]):
        cfg = SimpleNamespace(
            model_config=None,
            device_config=None,
            optimization_level=3,
            compilation_config=SimpleNamespace(
                pass_config=SimpleNamespace(
                    fuse_act_quant=False,
                    fuse_norm_quant=False,
                    uuid=lambda: "pc",
                ),
                custom_ops=custom_ops,
                debug_dump_path=None,
                splitting_ops=[],
                use_inductor_graph_partition=False,
            ),
        )
        return mod._build_pass_class()(cfg)

    def _build_aten_silu_fp8_graph() -> fx.Graph:
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, 256), torch.bfloat16, device="cuda:0")
        gate = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 0, 128))
        gate.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device="cuda:0")
        up = g.call_function(torch.ops.aten.slice.Tensor, (x, -1, 128, 256))
        up.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device="cuda:0")
        sg = g.call_function(torch.ops.aten.silu.default, (gate,))
        sg.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device="cuda:0")
        y = g.call_function(torch.ops.aten.mul.Tensor, (sg, up))
        y.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device="cuda:0")
        ab = g.call_function(torch.ops.aten.abs.default, (y,))
        am = g.call_function(torch.ops.aten.amax.default, (ab, [-1], True))
        tf = g.call_function(torch.ops.prims.convert_element_type.default, (am, torch.float32))
        dv = g.call_function(torch.ops.aten.div.Tensor, (tf, 448.0))
        sc = g.call_function(torch.ops.aten.clamp_min.default, (dv, 4.359654e-6))
        sc.meta["val"] = _fake_meta((2, 1), torch.float32, device="cuda:0")
        xf = g.call_function(torch.ops.prims.convert_element_type.default, (y, torch.float32))
        rc = g.call_function(torch.ops.aten.reciprocal.default, (sc,))
        ml = g.call_function(torch.ops.aten.mul.Tensor, (xf, rc))
        cl = g.call_function(torch.ops.aten.clamp_min.default, (ml, -448.0))
        ch = g.call_function(torch.ops.aten.clamp_max.default, (cl, 448.0))
        qf = g.call_function(torch.ops.prims.convert_element_type.default, (ch, torch.float8_e4m3fn))
        qf.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device="cuda:0")
        g.output((qf, sc))
        return g

    def _build_core_rms_fp8_graph() -> fx.Graph:
        g = fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = _fake_meta((2, 128), torch.bfloat16, device="cuda:0")
        w = g.placeholder("w")
        w.meta["val"] = _fake_meta((128,), torch.bfloat16, device="cuda:0")
        res = g.call_function(torch.ops.aten.empty.memory_format, ([2, 128],))
        res.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device="cuda:0")
        sc = g.call_function(torch.ops.aten.empty.memory_format, ([2, 1],))
        sc.meta["val"] = _fake_meta((2, 1), torch.float32, device="cuda:0")
        af = g.call_function(
            auto_functionalized,
            args=(torch.ops._C.rms_norm_dynamic_per_token_quant.default,),
            kwargs={"result": res, "input": x, "weight": w, "scale": sc, "epsilon": 1e-6},
        )
        g_res = g.call_function(operator.getitem, (af, 1))
        g_res.meta["val"] = _fake_meta((2, 128), torch.float8_e4m3fn, device="cuda:0")
        g_sc = g.call_function(operator.getitem, (af, 2))
        g_sc.meta["val"] = _fake_meta((2, 1), torch.float32, device="cuda:0")
        g.output((g_res, g_sc))
        return g

    # Explicit -quant_fp8 opt-out blocks both ATen and Core FP8 fusions,
    # while permitting standalone SiluAndMul lowering.
    p_optout = _make_pass(("none", "-quant_fp8"))
    g1 = _build_aten_silu_fp8_graph()
    p_optout(g1)
    assert p_optout.last_counts.get("silu_mul_fp8_quant", 0) == 0
    assert p_optout.last_counts.get("silu_and_mul", 0) == 1

    g2 = _build_core_rms_fp8_graph()
    p_optout(g2)
    assert p_optout.last_counts.get("rms_fp8_quant", 0) == 0

    # Default custom_ops=('none',) without -quant_fp8 continues to fuse FP8 chains.
    p_default = _make_pass(("none",))
    g3 = _build_aten_silu_fp8_graph()
    p_default(g3)
    assert p_default.last_counts.get("silu_mul_fp8_quant", 0) == 1

    g4 = _build_core_rms_fp8_graph()
    p_default(g4)
    assert p_default.last_counts.get("rms_fp8_quant", 0) == 1
