# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real HCU device tests (numerical parity + changed-input HIP Graph replay)
for shared LightOp operators and post-grad fusion pass on gfx936 and gfx938."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.environ.get("VLLM036_HCU_TEST") != "1" or not torch.cuda.is_available(),
        reason="Set VLLM036_HCU_TEST=1 on an idle HCU device to run live tests",
    ),
]


def _arch() -> str:
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").split(":")[0]


def _bootstrap():
    if os.environ.get("VLLM_PLUGINS") == "__disabled__":
        os.environ.pop("VLLM_PLUGINS", None)
    from vllm.plugins import load_general_plugins

    load_general_plugins()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


# ---------------------------------------------------------------------------
# 1. GroupedTopk & vllm_topk_sigmoid: parity + changed-input HIP Graph replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("experts", "groups", "topk_group", "topk", "dtype"),
    [
        (256, 8, 4, 8, torch.float32),
        (256, 8, 4, 8, torch.bfloat16),
        (384, 8, 4, 8, torch.float32),
        (256, 1, 1, 8, torch.float32),
        (384, 1, 1, 8, torch.float32),
    ],
)
def test_grouped_topk_lightop_parity_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
    experts: int,
    groups: int,
    topk_group: int,
    topk: int,
    dtype: torch.dtype,
) -> None:
    _bootstrap()
    from vllm.model_executor.layers.fused_moe.router import grouped_topk_router as gtr
    from hcu_vllm_das import grouped_topk_lightop as gt_mod

    assert getattr(gtr.grouped_topk, "_hcu_lightop_grouped_topk", False)
    provider = gt_mod._get_lightop_moe_fused_gate()
    assert provider is not None, "LightOp moe_fused_gate must be available on HCU"
    orig = gtr.grouped_topk._hcu_original

    device = "cuda:0"
    torch.manual_seed(123)
    m = 32
    h = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
    logits_a = torch.randn(m, experts, device=device, dtype=dtype)
    logits_b = torch.randn(m, experts, device=device, dtype=dtype) * 1.3 - 0.2
    bias = torch.randn(experts, device=device, dtype=torch.float32) * 0.1
    pad = torch.zeros(m, device=device, dtype=torch.bool)
    pad[-3:] = True

    assert gt_mod._can_use_lightop_gate(
        logits_a, bias, topk, True, groups, topk_group, "sigmoid", 2.5
    ) is True

    lightop_calls = [0]

    def _spy_provider(*args, **kwargs):
        lightop_calls[0] += 1
        return provider(*args, **kwargs)

    # Parity vs Core original (prove LightOp kernel actually executes)
    ref_w, ref_i = orig(h, logits_a, topk, True, groups, topk_group, "sigmoid", 2.5, bias, pad)
    with monkeypatch.context() as mp:
        mp.setattr(gt_mod, "_PROVIDER", _spy_provider)
        got_w, got_i = gtr.grouped_topk(
            h, logits_a, topk, True, groups, topk_group, "sigmoid", 2.5, bias, pad
        )
    assert lightop_calls[0] == 1, "Expected LightOp moe_fused_gate to execute for grouped_topk"

    assert torch.equal(got_i.sort(dim=-1).values, ref_i.sort(dim=-1).values)
    got_ws = got_w.gather(-1, got_i.argsort(dim=-1))
    ref_ws = ref_w.gather(-1, ref_i.argsort(dim=-1))
    torch.testing.assert_close(got_ws, ref_ws, atol=1e-5, rtol=1e-5)
    assert torch.all(got_w[-3:] == 0.0) and torch.all(got_i[-3:] == -1)

    # Changed-input HIP Graph replay
    buf_logits = logits_a.clone()
    out_w = torch.empty((m, topk), device=device, dtype=torch.float32)
    out_i = torch.empty((m, topk), device=device, dtype=torch.int32)

    for _ in range(3):
        w, i = gtr.grouped_topk(h, buf_logits, topk, True, groups, topk_group, "sigmoid", 2.5, bias, pad)
        out_w.copy_(w)
        out_i.copy_(i)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w, i = gtr.grouped_topk(h, buf_logits, topk, True, groups, topk_group, "sigmoid", 2.5, bias, pad)
        out_w.copy_(w)
        out_i.copy_(i)

    # Replay with input B (must change outputs and match Core reference for B!)
    buf_logits.copy_(logits_b)
    g.replay()
    torch.cuda.synchronize()

    ref_wb, ref_ib = orig(h, logits_b, topk, True, groups, topk_group, "sigmoid", 2.5, bias, pad)
    assert not torch.equal(out_i[:-3], got_i[:-3])
    assert torch.equal(out_i.sort(dim=-1).values, ref_ib.sort(dim=-1).values)
    out_ws = out_w.gather(-1, out_i.argsort(dim=-1))
    ref_wsb = ref_wb.gather(-1, ref_ib.argsort(dim=-1))
    torch.testing.assert_close(out_ws, ref_wsb, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. HcuLayerNorm OOT: parity + non-mutation + changed-input HIP Graph replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(32, 1152), (4, 16, 1152), (64, 4096)])
def test_layer_norm_oot_parity_and_graph_replay(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
) -> None:
    _bootstrap()
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import LayerNorm
    from hcu_vllm_das import layer_norm as ln_mod

    provider = ln_mod._get_lightop_layer_norm()
    assert provider is not None, "LightOp layer_norm must be available on HCU"

    device = "cuda:0"
    torch.manual_seed(42)
    h = shape[-1]
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cuda"))):
        layer = LayerNorm(h, eps=1e-5).to(device=device, dtype=torch.bfloat16)
        assert type(layer).__name__ == "HcuLayerNorm"

        xa = torch.randn(shape, device=device, dtype=torch.bfloat16)
        xb = torch.randn(shape, device=device, dtype=torch.bfloat16) * 2.0 + 0.5
        xa_orig = xa.clone()

        assert layer._can_use_lightop(xa) is True
        lightop_calls = [0]

        def _spy_ln(*args, **kwargs):
            lightop_calls[0] += 1
            return provider(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(ln_mod, "_PROVIDER", _spy_ln)
            ya = layer(xa)
        assert lightop_calls[0] == 1, "Expected LightOp layer_norm to execute"
        ref_a = layer.forward_native(xa_orig)
        # Input must NOT be mutated
        assert torch.equal(xa, xa_orig)
        assert _cos(ya, ref_a) > 0.99999

        # Changed-input HIP Graph replay
        buf_x = xa.clone()
        buf_y = torch.empty_like(xa)
        for _ in range(3):
            buf_y.copy_(layer(buf_x))
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            buf_y.copy_(layer(buf_x))
        buf_x.copy_(xb)
        g.replay()
        torch.cuda.synchronize()
        ref_b = layer.forward_native(xb)
        assert not torch.equal(buf_y, ya)
        assert _cos(buf_y, ref_b) > 0.99999


# ---------------------------------------------------------------------------
# 3. FP8 group-128 quant on gfx938 (and clean fallback on gfx936)
# ---------------------------------------------------------------------------


@pytest.mark.hcu
@pytest.mark.gfx938
def test_fp8_group_quant_parity_and_graph_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    _bootstrap()
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from hcu_vllm_das import fp8_group_quant_lightop as fp8_mod

    assert getattr(fp8_utils.per_token_group_quant_fp8, "_hcu_lightop_fp8_group_quant", False)
    if _arch() != "gfx938":
        pytest.skip("FP8 E4M3 group-128 LightOp kernel targets gfx938")

    provider = fp8_mod._get_lightop_group_quant()
    assert provider is not None, "LightOp quant.per_token_group_quant_fp8 must be available on gfx938"

    orig = fp8_utils.per_token_group_quant_fp8._hcu_original
    device = "cuda:0"
    torch.manual_seed(7)
    xa = torch.randn(64, 5120, device=device, dtype=torch.bfloat16)
    xb = torch.randn(64, 5120, device=device, dtype=torch.bfloat16) * 1.5

    assert fp8_mod._can_use_lightop_group_quant(
        xa, 128, torch.float8_e4m3fn, False, False, None, None
    ) is True

    # Spy on the real LightOp provider to prove the LightOp kernel actually executes
    # (never passing vacuously by comparing Core against itself).
    lightop_calls = [0]

    def _spy_provider(*args, **kwargs):
        lightop_calls[0] += 1
        return provider(*args, **kwargs)

    q_ref, s_ref = orig(xa, group_size=128, dtype=torch.float8_e4m3fn)
    with monkeypatch.context() as mp:
        mp.setattr(fp8_mod, "_PROVIDER", _spy_provider)
        q_got, s_got = fp8_utils.per_token_group_quant_fp8(
            xa, group_size=128, dtype=torch.float8_e4m3fn
        )
    assert lightop_calls[0] == 1, "Expected LightOp per_token_group_quant_fp8 to execute"
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    torch.testing.assert_close(s_got, s_ref, atol=0, rtol=0)

    # Changed-input HIP Graph replay
    buf_x = xa.clone()
    buf_q = torch.empty_like(q_got)
    buf_s = torch.empty_like(s_got)
    for _ in range(3):
        q, s = fp8_utils.per_token_group_quant_fp8(buf_x, group_size=128, dtype=torch.float8_e4m3fn)
        buf_q.copy_(q)
        buf_s.copy_(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q, s = fp8_utils.per_token_group_quant_fp8(buf_x, group_size=128, dtype=torch.float8_e4m3fn)
        buf_q.copy_(q)
        buf_s.copy_(s)
    buf_x.copy_(xb)
    g.replay()
    torch.cuda.synchronize()
    q_ref_b, s_ref_b = orig(xb, group_size=128, dtype=torch.float8_e4m3fn)
    assert torch.equal(buf_q.view(torch.uint8), q_ref_b.view(torch.uint8))
    torch.testing.assert_close(buf_s, s_ref_b, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# 4. Full compiled Inductor PostGradPassManager fusion + graph replay tests
# ---------------------------------------------------------------------------


def test_post_grad_fusion_pass_compiled_parity_and_graph_replay() -> None:
    _bootstrap()
    import vllm._custom_ops as ops
    import vllm.ir.op as vop
    import vllm.ir.ops
    from torch._inductor import config as inductor_config
    from vllm.compilation.passes.inductor_pass import pass_context
    from vllm.compilation.passes.pass_manager import PostGradPassManager
    from vllm.config import (
        CompilationConfig,
        DeviceConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )

    device = "cuda:0"
    arch = _arch()
    torch.manual_seed(99)

    vllm_cfg = VllmConfig(
        device_config=DeviceConfig(device="cuda"),
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_norm_quant=True, fuse_act_quant=True)
        ),
    )
    with set_current_vllm_config(vllm_cfg), pass_context(None):
        pm = PostGradPassManager()
        pm.configure(vllm_cfg)
        hcu_pass = next(p for p in pm.passes if type(p).__name__ == "HcuLightopFusionPass")

        # Case A: SiluAndMul + INT8 quant
        def fn_silu_int8(x):
            d = x.shape[-1] // 2
            y = F.silu(x[..., :d]) * x[..., d:]
            q, s, _ = ops.scaled_int8_quant(y, None, None, symmetric=True)
            return q, s

        x2a = torch.randn(32, 4096, device=device, dtype=torch.bfloat16)
        x2b = torch.randn(32, 4096, device=device, dtype=torch.bfloat16) * 1.4
        with inductor_config.patch(
            post_grad_custom_post_pass=pm, force_disable_caches=True
        ), vop.enable_torch_wrap(True):
            torch._dynamo.reset()
            c_silu_i8 = torch.compile(fn_silu_int8, dynamic=True)
            q_a, s_a = c_silu_i8(x2a)
            assert hcu_pass.last_counts.get("silu_mul_int8_quant", 0) == 1
            ref_qa, ref_sa = fn_silu_int8(x2a)
            assert _cos(q_a.float() * s_a, ref_qa.float() * ref_sa) > 0.99999

            # Changed-input HIP Graph replay
            buf_x = x2a.clone()
            buf_q = torch.empty_like(q_a)
            buf_s = torch.empty_like(s_a)
            for _ in range(3):
                qq, ss = c_silu_i8(buf_x)
                buf_q.copy_(qq); buf_s.copy_(ss)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                qq, ss = c_silu_i8(buf_x)
                buf_q.copy_(qq); buf_s.copy_(ss)
            buf_x.copy_(x2b)
            g.replay()
            torch.cuda.synchronize()
            ref_qb, ref_sb = fn_silu_int8(x2b)
            assert _cos(buf_q.float() * buf_s, ref_qb.float() * ref_sb) > 0.99999

        # Case B: FusedAddRMSNorm + INT8 quant (must NOT mutate caller placeholders!)
        def fn_add_rms_i8(x, r, w):
            y, r2 = vllm.ir.ops.fused_add_rms_norm(x, r, w, 1e-6)
            q, s, _ = ops.scaled_int8_quant(y, None, None, symmetric=True)
            return q, s, r2

        xa = torch.randn(32, 4096, device=device, dtype=torch.bfloat16)
        ra = torch.randn(32, 4096, device=device, dtype=torch.bfloat16)
        w = torch.randn(4096, device=device, dtype=torch.bfloat16)
        xa_orig, ra_orig = xa.clone(), ra.clone()
        with inductor_config.patch(
            post_grad_custom_post_pass=pm, force_disable_caches=True
        ), vop.enable_torch_wrap(True):
            torch._dynamo.reset()
            c_ar = torch.compile(fn_add_rms_i8, dynamic=True)
            q_ar, s_ar, r_ar = c_ar(xa, ra, w)
            assert hcu_pass.last_counts.get("add_rms_int8_quant", 0) == 1
            assert torch.equal(xa, xa_orig)
            assert torch.equal(ra, ra_orig)
            ref_q, ref_s, ref_r = fn_add_rms_i8(xa_orig, ra_orig, w)
            assert _cos(q_ar.float() * s_ar, ref_q.float() * ref_s) > 0.9998
            torch.testing.assert_close(r_ar, ref_r, atol=0, rtol=0)

        # Case C: Standalone GemmaRMSNorm + GemmaRMS+INT8
        def fn_gemma_i8(x, w):
            y = vllm.ir.ops.rms_norm(x, w.float() + 1.0, 1e-6)
            q, s, _ = ops.scaled_int8_quant(y, None, None, symmetric=True)
            return q, s

        with inductor_config.patch(
            post_grad_custom_post_pass=pm, force_disable_caches=True
        ), vop.enable_torch_wrap(True):
            torch._dynamo.reset()
            xa_dyn = xa.clone()
            torch._dynamo.mark_dynamic(xa_dyn, 0)
            c_gi = torch.compile(fn_gemma_i8)
            qg, sg = c_gi(xa_dyn, w)
            assert hcu_pass.last_counts.get("gemma_rms_int8_quant", 0) == 1
            ref_qg, ref_sg = fn_gemma_i8(xa, w)
            assert _cos(qg.float() * sg, ref_qg.float() * ref_sg) > 0.99995

        # Case C2: Standalone SiluAndMul & Standalone Compiled GemmaRMSNorm
        def fn_standalone_silu_gemma(x2, x, r, w):
            d = x2.shape[-1] // 2
            s_out = F.silu(x2[..., :d]) * x2[..., d:]
            xm = x + 0.1
            rm = r + 0.1
            g1 = vllm.ir.ops.rms_norm(xm, w.float() + 1.0, 1e-6)
            g2, r2 = vllm.ir.ops.fused_add_rms_norm(g1, rm, w.float() + 1.0, 1e-6)
            return s_out, g2, r2

        with inductor_config.patch(
            post_grad_custom_post_pass=pm, force_disable_caches=True
        ), vop.enable_torch_wrap(True):
            torch._dynamo.reset()
            c_sg = torch.compile(fn_standalone_silu_gemma, dynamic=True)
            s_o, g2_o, r2_o = c_sg(x2a, xa, ra, w)
            assert hcu_pass.last_counts.get("silu_and_mul", 0) == 1
            assert hcu_pass.last_counts.get("gemma_rms_norm", 0) == 1
            assert hcu_pass.last_counts.get("gemma_add_rms_norm", 0) == 1
            rs_o, rg2_o, rr2_o = fn_standalone_silu_gemma(x2a, xa, ra, w)
            assert _cos(s_o, rs_o) > 0.99999
            assert _cos(g2_o, rg2_o) > 0.99995
            assert _cos(r2_o, rr2_o) > 0.99995

        # Case D: FP8 fusions on gfx938 (Silu+FP8, RMS+FP8, AddRMS+FP8, GemmaAddRMS+FP8)
        if arch == "gfx938":
            def fn_silu_fp8(x):
                d = x.shape[-1] // 2
                y = F.silu(x[..., :d]) * x[..., d:]
                return ops.scaled_fp8_quant(y, use_per_token_if_dynamic=True)

            def fn_gemma_add_fp8(x, r, w):
                # Make intermediate x_mid, r_mid to also exercise safe defunctionalization
                xm = x + 0.1
                rm = r + 0.1
                y, r2 = vllm.ir.ops.fused_add_rms_norm(xm, rm, w.float() + 1.0, 1e-6)
                q, s = ops.scaled_fp8_quant(y, use_per_token_if_dynamic=True)
                return q, s, r2

            with inductor_config.patch(
            post_grad_custom_post_pass=pm, force_disable_caches=True
        ), vop.enable_torch_wrap(True):
                torch._dynamo.reset()
                c_sf = torch.compile(fn_silu_fp8, dynamic=True)
                qf, sf = c_sf(x2a)
                assert hcu_pass.last_counts.get("silu_mul_fp8_quant", 0) == 1
                rqf, rsf = fn_silu_fp8(x2a)
                assert _cos(qf.float() * sf, rqf.float() * rsf) > 0.9998

                torch._dynamo.reset()
                c_gaf = torch.compile(fn_gemma_add_fp8, dynamic=True)
                qgaf, sgaf, rgaf = c_gaf(xa, ra, w)
                assert hcu_pass.last_counts.get("gemma_add_rms_fp8_quant", 0) == 1
                assert torch.equal(xa, xa_orig) and torch.equal(ra, ra_orig)
                rqg, rsg, rrg = fn_gemma_add_fp8(xa_orig, ra_orig, w)
                assert _cos(qgaf.float() * sgaf, rqg.float() * rsg) > 0.9995
                torch.testing.assert_close(rgaf, rrg, atol=0, rtol=0)

                def fn_rms_fp8(x, r, w):
                    xm = x + 0.1
                    rm = r + 0.1
                    y1 = vllm.ir.ops.rms_norm(xm, w, 1e-6)
                    q1, s1 = ops.scaled_fp8_quant(y1, use_per_token_if_dynamic=True)
                    y2, r2 = vllm.ir.ops.fused_add_rms_norm(xm, rm, w, 1e-6)
                    q2, s2 = ops.scaled_fp8_quant(y2, use_per_token_if_dynamic=True)
                    return q1, s1, q2, s2, r2

                torch._dynamo.reset()
                c_rf = torch.compile(fn_rms_fp8, dynamic=True)
                q1, s1, q2, s2, r2 = c_rf(xa, ra, w)
                assert hcu_pass.last_counts.get("rms_fp8_quant", 0) == 1
                assert hcu_pass.last_counts.get("add_rms_fp8_quant", 0) == 1
                rq1, rs1, rq2, rs2, rr2 = fn_rms_fp8(xa_orig, ra_orig, w)
                assert _cos(q1.float() * s1, rq1.float() * rs1) > 0.9995
                assert _cos(q2.float() * s2, rq2.float() * rs2) > 0.9995
                torch.testing.assert_close(r2, rr2, atol=0, rtol=0)

            # Case E: Default VLLM_COMPILE (custom_ops=['none'], QuantFP8.forward_native)
            from vllm.config import CompilationMode
            from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
            from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

            vllm_cfg_none = VllmConfig(
                device_config=DeviceConfig(device="cuda"),
                compilation_config=CompilationConfig(
                    mode=CompilationMode.VLLM_COMPILE,
                    custom_ops=["+sparse_attn_indexer", "none"],
                    pass_config=PassConfig(fuse_norm_quant=False, fuse_act_quant=False),
                ),
            )
            with set_current_vllm_config(vllm_cfg_none):
                pm_none = PostGradPassManager()
                pm_none.configure(vllm_cfg_none)
                hcu_none = next(
                    p for p in pm_none.passes if type(p).__name__ == "HcuLightopFusionPass"
                )
                qfp8_native = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN)

                def fn_native_fp8(x2, x, r, w):
                    d = x2.shape[-1] // 2
                    s_y = F.silu(x2[..., :d]) * x2[..., d:]
                    qs, ss = qfp8_native(s_y)
                    xm = x + 0.1
                    rm = r + 0.1
                    y_a, r_a = vllm.ir.ops.fused_add_rms_norm(xm, rm, w, 1e-6)
                    qa, sa = qfp8_native(y_a.view(-1, y_a.shape[-1]))
                    xm2 = x + 0.2
                    rm2 = r + 0.2
                    y_g, r_g = vllm.ir.ops.fused_add_rms_norm(xm2, rm2, w.float() + 1.0, 1e-6)
                    qg, sg = qfp8_native(y_g.view(-1, y_g.shape[-1]))
                    return qs, ss, qa, sa, r_a, qg, sg, r_g

                with inductor_config.patch(
                    post_grad_custom_post_pass=pm_none,
                    enable_auto_functionalized_v2=False,
                    force_disable_caches=True,
                ), vop.enable_torch_wrap(True):
                    torch._dynamo.reset()
                    x2_d, x_d, r_d = x2a.clone(), xa.clone(), ra.clone()
                    for t in (x2_d, x_d, r_d):
                        torch._dynamo.mark_dynamic(t, 0)
                    c_nf = torch.compile(fn_native_fp8)
                    qs, ss, qa, sa, r_a, qg, sg, r_g = c_nf(x2_d, x_d, r_d, w)
                    assert hcu_none.last_counts.get("silu_mul_fp8_quant", 0) == 1
                    assert hcu_none.last_counts.get("add_rms_fp8_quant", 0) == 1
                    assert hcu_none.last_counts.get("gemma_add_rms_fp8_quant", 0) == 1
                    rqs, rss, rqa, rsa, rr_a, rqg, rsg, rr_g = fn_native_fp8(x2a, xa_orig, ra_orig, w)
                    assert _cos(qs.float() * ss, rqs.float() * rss) > 0.9998
                    assert _cos(qa.float() * sa, rqa.float() * rsa) > 0.9995
                    assert _cos(qg.float() * sg, rqg.float() * rsg) > 0.9995
                    torch.testing.assert_close(r_a, rr_a, atol=0, rtol=0)
                    torch.testing.assert_close(r_g, rr_g, atol=0, rtol=0)

                    # Changed-input HIP Graph replay on compiled ATen-FP8 fused graph
                    bx2, bx, br = x2a.clone(), xa.clone(), ra.clone()
                    b_qa = torch.empty_like(qa)
                    b_sa = torch.empty_like(sa)
                    b_qs = torch.empty_like(qs)
                    b_ss = torch.empty_like(ss)
                    for _ in range(3):
                        o = c_nf(bx2, bx, br, w)
                        b_qs.copy_(o[0]); b_ss.copy_(o[1])
                        b_qa.copy_(o[2]); b_sa.copy_(o[3])
                    torch.cuda.synchronize()
                    g_nf = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_nf):
                        o = c_nf(bx2, bx, br, w)
                        b_qs.copy_(o[0]); b_ss.copy_(o[1])
                        b_qa.copy_(o[2]); b_sa.copy_(o[3])
                    xb = torch.randn_like(xa) * 1.3
                    rb = torch.randn_like(ra) * 0.8
                    bx2.copy_(x2b); bx.copy_(xb); br.copy_(rb)
                    g_nf.replay()
                    torch.cuda.synchronize()
                    r_b = fn_native_fp8(x2b, xb, rb, w)
                    assert _cos(b_qs.float() * b_ss, r_b[0].float() * r_b[1]) > 0.9998
                    assert _cos(b_qa.float() * b_sa, r_b[2].float() * r_b[3]) > 0.9995

                # Case F: Placeholder & view-of-placeholder inputs must NEVER be mutated
                # under BOTH enable_auto_functionalized_v2=False and True, and zero rows match Core scale!
                def fn_placeholder_view_fp8(x, r, w):
                    xv = x.view(x.shape[0], x.shape[1])
                    rv = r.view(r.shape[0], r.shape[1])
                    y, r2 = vllm.ir.ops.fused_add_rms_norm(xv, rv, w, 1e-6)
                    q, s = qfp8_native(y)
                    return q, s, r2

                for af_v2 in (False, True):
                    with inductor_config.patch(
                        post_grad_custom_post_pass=pm_none,
                        enable_auto_functionalized_v2=af_v2,
                        force_disable_caches=True,
                    ), vop.enable_torch_wrap(True):
                        torch._dynamo.reset()
                        x_zero = torch.zeros_like(xa)
                        r_zero = torch.zeros_like(ra)
                        x_snap, r_snap = xa.clone(), ra.clone()
                        c_pv = torch.compile(fn_placeholder_view_fp8, dynamic=True)
                        qp, sp, rp = c_pv(xa, ra, w)
                        assert torch.equal(xa, x_snap)
                        assert torch.equal(ra, r_snap)
                        rqp, rsp, rrp = fn_placeholder_view_fp8(x_snap, r_snap, w)
                        assert _cos(qp.float() * sp, rqp.float() * rsp) > 0.9995
                        torch.testing.assert_close(rp, rrp, atol=0, rtol=0)

                        # Zero-row scale floor must match Core exactly
                        qz, sz, _ = c_pv(x_zero, r_zero, w)
                        rqz, rsz, _ = fn_placeholder_view_fp8(x_zero, r_zero, w)
                        torch.testing.assert_close(sz, rsz, atol=1e-7, rtol=1e-4)
                        assert torch.equal(qz.view(torch.uint8), rqz.view(torch.uint8))


def test_fp8_group_quant_fallback_paths_hcu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise all fallback branches of per_token_group_quant_fp8 on both gfx936 and gfx938."""
    _bootstrap()
    from vllm.model_executor.layers.quantization.utils import fp8_utils

    assert getattr(fp8_utils.per_token_group_quant_fp8, "_hcu_lightop_fp8_group_quant", False)
    device = "cuda:0"
    torch.manual_seed(17)
    x = torch.randn(16, 256, device=device, dtype=torch.bfloat16)

    # 1. Master switch OFF fallback
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    q_off, s_off = fp8_utils.per_token_group_quant_fp8(x, 128)
    assert q_off.shape == x.shape and s_off.shape == (16, 2)

    # 2. column_major_scales, tma_aligned_scales, group_size=64, explicit out_q
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    q_cm, s_cm = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=True)
    assert q_cm.shape == x.shape and s_cm.shape == (16, 2)
    q_64, s_64 = fp8_utils.per_token_group_quant_fp8(x, 64)
    assert q_64.shape == x.shape and s_64.shape == (16, 4)
    out_q = torch.empty(x.shape, dtype=q_off.dtype, device=device)
    q_pre, s_pre = fp8_utils.per_token_group_quant_fp8(x, 128, out_q=out_q)
    assert q_pre.data_ptr() == out_q.data_ptr() and s_pre.shape == (16, 2)


def test_vllm_topk_sigmoid_parity_and_graph_replay_hcu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify hooked vllm_topk_sigmoid matches Core and replays cleanly in HIP graphs."""
    _bootstrap()
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as ftbr
    from hcu_vllm_das import grouped_topk_lightop as gt_mod

    assert getattr(ftbr.vllm_topk_sigmoid, "_hcu_lightop_topk_sigmoid", False)
    provider = gt_mod._get_lightop_moe_fused_gate()
    assert provider is not None, "LightOp moe_fused_gate must be available on HCU"
    orig = ftbr.vllm_topk_sigmoid._hcu_original
    device = "cuda:0"
    torch.manual_seed(55)
    m, experts, topk = 16, 256, 8
    logits_a = torch.randn(m, experts, device=device, dtype=torch.float32)
    logits_b = torch.randn(m, experts, device=device, dtype=torch.float32) * 1.2
    bias = torch.randn(experts, device=device, dtype=torch.float32) * 0.1
    tw = torch.empty((m, topk), device=device, dtype=torch.float32)
    ti = torch.empty((m, topk), device=device, dtype=torch.int32)
    tei = torch.empty((m, topk), device=device, dtype=torch.int32)

    assert gt_mod._can_use_lightop_gate(
        logits_a, bias, topk, True, 1, 1, "sigmoid", 1.0
    ) is True
    lightop_calls = [0]

    def _spy_provider(*args, **kwargs):
        lightop_calls[0] += 1
        return provider(*args, **kwargs)

    ref_w, ref_i = orig(tw.clone(), ti.clone(), tei.clone(), logits_a, True, bias, 1.0)
    with monkeypatch.context() as mp:
        mp.setattr(gt_mod, "_PROVIDER", _spy_provider)
        got_w, got_i = ftbr.vllm_topk_sigmoid(
            tw.clone(), ti.clone(), tei.clone(), logits_a, True, bias, 1.0
        )
    assert lightop_calls[0] == 1, "Expected LightOp moe_fused_gate to execute for vllm_topk_sigmoid"
    assert torch.equal(got_i.sort(dim=-1).values, ref_i.sort(dim=-1).values)
    torch.testing.assert_close(
        got_w.gather(-1, got_i.argsort(dim=-1)),
        ref_w.gather(-1, ref_i.argsort(dim=-1)),
        atol=1e-5,
        rtol=1e-5,
    )

    buf_l = logits_a.clone()
    out_w = torch.empty_like(tw)
    out_i = torch.empty_like(ti)
    for _ in range(3):
        w, i = ftbr.vllm_topk_sigmoid(tw, ti, tei, buf_l, True, bias, 1.0)
        out_w.copy_(w); out_i.copy_(i)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        w, i = ftbr.vllm_topk_sigmoid(tw, ti, tei, buf_l, True, bias, 1.0)
        out_w.copy_(w); out_i.copy_(i)
    buf_l.copy_(logits_b)
    g.replay()
    torch.cuda.synchronize()
    ref_wb, ref_ib = orig(tw.clone(), ti.clone(), tei.clone(), logits_b, True, bias, 1.0)
    assert torch.equal(out_i.sort(dim=-1).values, ref_ib.sort(dim=-1).values)
