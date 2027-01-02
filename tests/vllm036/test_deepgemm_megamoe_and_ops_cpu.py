# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Portable CPU contract tests for unified DeepGEMM MegaMoE and shared HCU ops."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from vllm import envs


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _cuda_like(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _make_moe_config(**overrides):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    ep_size = overrides.get("ep_size", 4)
    ep_rank = overrides.get("ep_rank", 0)
    num_experts = overrides.get("num_experts", 64)
    parallel = SimpleNamespace(
        use_ep=overrides.get("use_ep", ep_size > 1),
        ep_size=ep_size,
        ep_rank=ep_rank,
        tp_size=overrides.get("tp_size", 1),
        dp_size=overrides.get("dp_size", 1),
        pcp_size=overrides.get("pcp_size", 1),
        is_sequence_parallel=overrides.get("is_sp", False),
        enable_eplb=overrides.get("enable_eplb", False),
        use_deepep_ht_kernels=overrides.get("ht", False),
        use_deepep_ll_kernels=overrides.get("ll", False),
        all2all_backend=overrides.get("all2all", "allgather_reducescatter"),
    )
    return SimpleNamespace(
        moe_backend=overrides.get("moe_backend", "deep_gemm_mega_moe"),
        moe_parallel_config=parallel,
        in_dtype=overrides.get("in_dtype", torch.bfloat16),
        has_bias=overrides.get("has_bias", False),
        is_act_and_mul=overrides.get("is_act_and_mul", True),
        is_lora_enabled=overrides.get("is_lora_enabled", False),
        activation=overrides.get("activation", MoEActivation.SILU),
        swiglu_alpha=overrides.get("swiglu_alpha", None),
        swiglu_beta=overrides.get("swiglu_beta", None),
        swiglu_limit=overrides.get("swiglu_limit", None),
        activation_situ_beta=overrides.get("activation_situ_beta", None),
        activation_situ_linear_beta=overrides.get("activation_situ_linear_beta", None),
        skip_final_all_reduce=overrides.get("skip_final_all_reduce", False),
        num_experts=num_experts,
        num_logical_experts=overrides.get("num_logical_experts", num_experts),
        num_local_experts=overrides.get("num_local_experts", num_experts // max(ep_size, 1)),
        experts_per_token=overrides.get("topk", 6),
        hidden_dim=overrides.get("hidden", 4096),
        intermediate_size_per_partition=overrides.get("inter", 2048),
        max_num_tokens=overrides.get("max_num_tokens", 1024),
        ep_size=ep_size,
        pcp_size=overrides.get("pcp_size", 1),
    )


def _make_fake_mega(*, mls_enabled: bool = True, hang_fix: bool = False):
    calls = []
    destroyed = []

    class FakeBuf:
        def __init__(self, cap, num_experts, topk, mode):
            self.num_max_tokens_per_rank = cap
            self.num_experts = num_experts
            self.num_topk = topk
            self.mode = mode

        def destroy(self):
            destroyed.append((self.mode, self.num_max_tokens_per_rank))

    def get_symm_buffer_for_mega_moe(group, num_experts, cap, topk, hidden, inter, **kw):
        calls.append(("symm_buf", cap, kw.get("quant_mode")))
        return FakeBuf(cap, num_experts, topk, kw.get("quant_mode", "w8a8"))

    def transform_weights_for_mega_moe(l1, l2, mode="w8a8"):
        calls.append(("transform", mode))
        return l1, l2

    def tile256_gate_up(t):
        return t.clone()

    def mega_moe_preprocess(x, ids, weights, buf, rows, mode="w8a8"):
        calls.append(("preprocess", rows, mode, ids.clone(), weights.clone()))

    def fp8_mega_moe(y, l1, l2, buf, activation_clamp=float("inf"), fast_math=True, mode="w8a8"):
        calls.append(("launch", y.shape[0], mode, activation_clamp))
        y.fill_(1.5)

    def repack_mls(p1, s1, p2, s2):
        calls.append(("repack_mls", tuple(p1.shape), tuple(p2.shape)))
        return p1.unsqueeze(-1).unsqueeze(-1), s1, p2.unsqueeze(-1).unsqueeze(-1), s2

    fake_c = SimpleNamespace(
        w4a8_mega_moe=lambda *a, **k: None,
        w4a8_mls_repack_weights=repack_mls,
    )
    mega = SimpleNamespace(
        __file__="<fake_mega>",
        _C=fake_c,
        get_symm_buffer_for_mega_moe=get_symm_buffer_for_mega_moe,
        transform_weights_for_mega_moe=transform_weights_for_mega_moe,
        tile256_gate_up=tile256_gate_up,
        mega_moe_preprocess=mega_moe_preprocess,
        fp8_mega_moe=fp8_mega_moe,
        set_megamoe_w4a8_mls_max_tokens=lambda cap: calls.append(("set_mls_cap", cap)),
        w4a8_mls_enabled_for_config=lambda **kw: mls_enabled,
        w4a8_hang_fix_enabled_for_config=lambda **kw: hang_fix,
    )
    return mega, calls, destroyed


def test_deepgemm_megamoe_eligibility_guards(monkeypatch):
    from hcu_vllm_das.moe import deepgemm_megamoe as mod

    mega, _, _ = _make_fake_mega(mls_enabled=True)
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(mod, "_load_mega_provider", lambda: mega)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    cfg_graph = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8, 64]),
    )
    cfg_eager = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
    )

    moe = _make_moe_config(hidden=4096, inter=1536, topk=8, ep_size=4, num_experts=64)
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_graph) is True
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="w4a8", config=cfg_graph) is True
    # Uncompiled FP8 shape (topk=4, H=2048, IH=512) must be rejected cleanly before load,
    # whereas W4A8 MLS accepts arbitrary H%256==0, IH%256==0 shapes!
    moe_small = _make_moe_config(hidden=2048, inter=512, topk=4, ep_size=4, num_experts=64)
    assert mod.supports_deepgemm_megamoe(moe_small, quant_mode="fp8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(moe_small, quant_mode="w4a8", config=cfg_graph) is True

    # Master switch OFF / batch invariant / kill switch must reject.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_graph) is False
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="w4a8", config=cfg_graph) is False
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_deepgemm_megamoe")
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_graph) is False
    monkeypatch.delenv("HCU_DISABLE_OPS")

    # ep_size=1, EPLB, bias, wrong backend rejected.
    assert mod.supports_deepgemm_megamoe(_make_moe_config(ep_size=1), quant_mode="fp8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(enable_eplb=True), quant_mode="fp8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(has_bias=True), quant_mode="w4a8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(moe_backend="deep_gemm"), quant_mode="fp8", config=cfg_graph) is False

    # gfx936 rejects FP8; non-MLS W4A8 requires eager mode and H%512==0.
    mega_no_mls, _, _ = _make_fake_mega(mls_enabled=False, hang_fix=True)
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx936")
    monkeypatch.setattr(mod, "_load_mega_provider", lambda: mega_no_mls)
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_eager) is False
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="w4a8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="w4a8", config=cfg_eager) is True
    assert mod.supports_deepgemm_megamoe(
        _make_moe_config(hidden=768, inter=256), quant_mode="w4a8", config=cfg_eager
    ) is False


def test_deepgemm_megamoe_two_phase_sync_destroy_padding_and_empty_rank(monkeypatch):
    import torch.distributed as dist
    from hcu_vllm_das.moe import deepgemm_megamoe as mod

    mega, calls, destroyed = _make_fake_mega(mls_enabled=True)
    mega.fp8_enabled_for_config = lambda **kw: True
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(mod, "_load_mega_provider", lambda: mega)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8]),
    )
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: cfg)

    # 1. Phase-1 peer pack failure -> aborts BEFORE creating any SymmBuffer.
    ep_destroyed = []
    ep_fail = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        device_group="dev_g",
        cpu_group="cpu_g",
        destroy=lambda: ep_destroyed.append("ep_fail"),
    )
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_fail)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    gather_step = [0]

    def fake_all_gather_p1_fail(out_list, obj, group=None):
        gather_step[0] += 1
        if gather_step[0] == 1:
            # policy sync matches
            out_list[0] = obj
            out_list[1] = obj
        else:
            # Phase-1 status sync: rank 1 failed local pack
            out_list[0] = obj
            out_list[1] = "RuntimeError: rank1 pack OOM"

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_p1_fail)

    moe = _make_moe_config(ep_size=2, num_experts=16, hidden=512, inter=256, topk=2)
    layer = torch.nn.Module()
    layer.register_parameter("w13_weight", torch.nn.Parameter(torch.zeros((8, 512, 512), dtype=torch.float8_e4m3fn), requires_grad=False))
    layer.register_parameter("w2_weight", torch.nn.Parameter(torch.zeros((8, 512, 256), dtype=torch.float8_e4m3fn), requires_grad=False))
    layer.register_parameter("w13_weight_scale", torch.nn.Parameter(torch.ones((8, 512, 1)), requires_grad=False))
    layer.register_parameter("w2_weight_scale", torch.nn.Parameter(torch.ones((8, 512, 1)), requires_grad=False))
    layer.apply_router_weight_on_input = False
    layer.expert_placement_strategy = "linear"
    layer.activation = moe.activation
    layer.global_num_experts = 16
    layer.expert_map = None

    m_fail = mod.HcuDeepGemmMegaMoEMethod(None, None, moe, "layer.0", quant_mode="fp8")
    with pytest.raises(RuntimeError, match="peer EP rank failed packing"):
        m_fail.process_weights_after_loading(layer)
    assert not any(c[0] == "symm_buf" for c in calls)

    # 2. Successful FP8 load -> runs M>0 with -1 padding sanitization AND M==0 without skipping collective -> ep.destroy releases SymmBuffer BEFORE orig_destroy.
    calls.clear()
    destroyed.clear()
    ep_ok = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        device_group="dev_ok",
        cpu_group="cpu_ok",
        destroy=lambda: ep_destroyed.append("ep_ok"),
    )
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_ok)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group=None: [out.__setitem__(i, obj) for i in range(len(out))])

    m_ok = mod.HcuDeepGemmMegaMoEMethod(None, None, moe, "layer.1", quant_mode="fp8")
    m_ok.process_weights_after_loading(layer)
    # Packed weight tensors MUST alias installed layer parameters (zero duplicate VRAM).
    assert m_ok.moe_kernel.fused_experts.l1[0].data_ptr() == layer.w13_weight.data_ptr()
    assert m_ok.moe_kernel.fused_experts.l2[0].data_ptr() == layer.w2_weight.data_ptr()

    # Test M=2 with padded slot (-1) AND vLLM 0.36 SharedExperts (runner-scheduled, never invoked by sync MK)
    class _RunnerOwnedSharedExperts(torch.nn.Module):
        def forward(self, x_in, order):
            raise AssertionError("Sync MegaMoE kernel must not invoke runner-owned SharedExperts")

    x = torch.randn((2, 512), dtype=torch.bfloat16)
    ids = torch.tensor([[1, -1], [3, 5]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
    out = m_ok.apply(
        layer, x, weights, ids,
        shared_experts=_RunnerOwnedSharedExperts(),
        shared_experts_input=x,
    )
    assert isinstance(out, torch.Tensor) and out.shape == (2, 512)
    prep_call = next(c for c in calls if c[0] == "preprocess")
    assert prep_call[1] == 2
    assert prep_call[3][0, 1].item() == 0
    assert prep_call[4][0, 1].item() == 0.0

    # Test M=0 empty rank STILL calls preprocess + launch (never skips IPC!)
    calls.clear()
    x0 = torch.empty((0, 512), dtype=torch.bfloat16)
    ids0 = torch.empty((0, 2), dtype=torch.int32)
    w0 = torch.empty((0, 2), dtype=torch.float32)
    out0 = m_ok.apply(layer, x0, w0, ids0)
    assert out0.shape == (0, 512)
    assert any(c[0] == "preprocess" and c[1] == 0 for c in calls)
    assert any(c[0] == "launch" and c[1] == 0 for c in calls)

    # Verify ep.destroy destroys SymmBuffer BEFORE underlying ep_ok.destroy.
    order = []
    orig_buf_destroy = next(iter(ep_ok._hcu_unified_mega_buffers.values())).destroy
    next(iter(ep_ok._hcu_unified_mega_buffers.values())).destroy = lambda: (order.append("buf"), orig_buf_destroy())
    ep_ok.destroy()
    assert order == ["buf"]
    assert "ep_ok" in ep_destroyed
    assert destroyed == [("w8a8", 512)]


def test_lightop_ep_permute_clones_aligned_counts_and_respects_guards(monkeypatch):
    from hcu_vllm_das.moe import lightop_ep_permute as mod

    seen = []

    def fake_scatter(rx, rxs, ltopk, emap, counts_arg, out, outs, mids, oidx, num_e, align_m):
        # Simulate LightOp's in-place cursor mutation of counts_arg!
        seen.append(("scatter", counts_arg.clone(), ltopk.clone(), emap, num_e, align_m))
        counts_arg.zero_()

    def fake_gather(inp, ltopk, w, idx, emap, out):
        seen.append(("gather", ltopk.clone(), emap))

    core_calls = []
    monkeypatch.setattr(mod, "_SCATTER", fake_scatter)
    monkeypatch.setattr(mod, "_GATHER", fake_gather)
    monkeypatch.setattr(mod, "core_ep_scatter", lambda **kw: core_calls.append("core_scatter"))
    monkeypatch.setattr(mod, "core_ep_gather", lambda **kw: core_calls.append("core_gather"))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    counts = _cuda_like(torch.tensor([3, 257], dtype=torch.int32))
    counts_orig = counts.clone()
    emap = _cuda_like(torch.tensor([0, 1, -1, -1], dtype=torch.int32))
    # Include out-of-bounds sentinel ID 99 to test upper-bound clamping safety!
    topk = _cuda_like(torch.tensor([[0, 99], [1, -1]], dtype=torch.int32))
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=_cuda_like(torch.zeros((2,), dtype=torch.int32)),
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((768, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((768, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((768,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert len(seen) == 1 and seen[0][0] == "scatter"
    assert torch.equal(seen[0][1], torch.tensor([3, 257], dtype=torch.int32))
    assert seen[0][2][0, 1].item() == -1  # out-of-bounds sentinel 99 mapped to -1
    assert seen[0][3] is None and seen[0][4] == 2 and seen[0][5] == 256
    assert torch.equal(counts, counts_orig)  # caller's counts untouched!

    mod.ep_gather_fast(
        input_tensor=_cuda_like(torch.zeros((768, 128), dtype=torch.bfloat16)),
        recv_topk_ids=topk,
        recv_topk_weight=_cuda_like(torch.ones((2, 2), dtype=torch.float32)),
        input_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((2, 128), dtype=torch.bfloat16)),
    )
    assert len(seen) == 2 and seen[1][0] == "gather"

    # Master switch OFF -> falls back to Core
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=_cuda_like(torch.zeros((2,), dtype=torch.int32)),
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((768, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((768, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((768,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert core_calls == ["core_scatter"]


def test_aiter_topk_softmax_admission_and_padding(monkeypatch):
    from hcu_vllm_das import router_topk_softmax as mod

    monkeypatch.setattr(mod, "_PROVIDER", lambda *a: None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    w = _cuda_like(torch.zeros((4, 8), dtype=torch.float32))
    ids = _cuda_like(torch.zeros((4, 8), dtype=torch.int32))
    slots = _cuda_like(torch.zeros((4, 8), dtype=torch.int32))
    g256 = _cuda_like(torch.randn((4, 256), dtype=torch.float32))
    g384 = _cuda_like(torch.randn((4, 384), dtype=torch.float32))

    assert mod._is_eligible(w, ids, slots, g256) is True
    assert mod._is_eligible(w, ids, slots, g384) is False  # E > 256 must stay Core

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._is_eligible(w, ids, slots, g256) is False
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")

    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_aiter_topk_softmax")
    assert mod._is_eligible(w, ids, slots, g256) is False
    monkeypatch.delenv("HCU_DISABLE_OPS")

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert mod._is_eligible(w, ids, slots, g256) is False


def test_triton_quant_activation_and_attention_fusion_guards(monkeypatch):
    from vllm.model_executor.kernels.linear.fp8.triton import TritonFp8LinearKernel
    from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticTensorSym,
        kInt8DynamicTokenSym,
    )
    from hcu_vllm_das import environment
    from hcu_vllm_das.attention import fused_gate_quant as gate_mod
    from hcu_vllm_das.attention import fused_gated_norm_quant as norm_mod
    from hcu_vllm_das.quantization import triton_quant_activation as qa_mod

    assert qa_mod.install() is True
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    fp8_k = object.__new__(TritonFp8LinearKernel)
    fp8_k.fp8_dtype = torch.float8_e4m3fn
    fp8_k.config = SimpleNamespace(activation_quant_key=kFp8DynamicTokenSym)
    assert fp8_k.input_quant_key() == kFp8DynamicTokenSym
    fp8_k.config = SimpleNamespace(activation_quant_key=kFp8StaticTensorSym)
    assert fp8_k.input_quant_key() == kFp8StaticTensorSym

    int8_k = object.__new__(TritonInt8LinearKernel)
    int8_k.config = SimpleNamespace(is_static_input_scheme=False, input_symmetric=True)
    assert int8_k.input_quant_key() == kInt8DynamicTokenSym

    # Master switch OFF disables key exposure cleanly.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert fp8_k.input_quant_key() is None
    assert int8_k.input_quant_key() is None
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")

    # Attention fusion guards (non-short-circuiting via CUDA-like tensors).
    monkeypatch.setattr(gate_mod, "_device_arch", lambda idx: "gfx938")
    monkeypatch.setattr(norm_mod, "_device_arch", lambda idx: "gfx938")

    y = _cuda_like(torch.randn((4, 2048), dtype=torch.bfloat16))
    g = _cuda_like(torch.randn((4, 2048), dtype=torch.bfloat16))
    assert gate_mod._is_eligible(y, g, kFp8DynamicTokenSym) is True
    assert gate_mod._is_eligible(y, g, kInt8DynamicTokenSym) is True
    assert gate_mod._is_eligible(_cuda_like(torch.randn((4, 9000), dtype=torch.bfloat16)), _cuda_like(torch.randn((4, 9000), dtype=torch.bfloat16)), kFp8DynamicTokenSym) is False

    x3 = _cuda_like(torch.randn((4, 16, 128), dtype=torch.bfloat16))
    z3 = _cuda_like(torch.randn((4, 16, 128), dtype=torch.bfloat16))
    w1 = _cuda_like(torch.ones((128,), dtype=torch.bfloat16))
    norm_ok = SimpleNamespace(weight=w1, bias=None, norm_before_gate=True, activation="silu", group_size=None, eps=1e-6)
    norm_bad = SimpleNamespace(weight=w1, bias=None, norm_before_gate=False, activation="silu", group_size=None, eps=1e-6)
    assert norm_mod._is_eligible(norm_ok, x3, z3, kFp8DynamicTokenSym) is True
    assert norm_mod._is_eligible(norm_ok, x3, z3, kInt8DynamicTokenSym) is True
    assert norm_mod._is_eligible(norm_bad, x3, z3, kFp8DynamicTokenSym) is False

    # gfx936 must reject FP8 quant key while keeping INT8 enabled.
    monkeypatch.setattr(gate_mod, "_device_arch", lambda idx: "gfx936")
    monkeypatch.setattr(norm_mod, "_device_arch", lambda idx: "gfx936")
    assert gate_mod._is_eligible(y, g, kFp8DynamicTokenSym) is False
    assert gate_mod._is_eligible(y, g, kInt8DynamicTokenSym) is True
    assert norm_mod._is_eligible(norm_ok, x3, z3, kFp8DynamicTokenSym) is False
    assert norm_mod._is_eligible(norm_ok, x3, z3, kInt8DynamicTokenSym) is True

    # Compile factor changes cleanly with master switch / kill switch.
    id_on = environment.shared_fused_ops_compile_identity()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    id_off = environment.shared_fused_ops_compile_identity()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_fused_gate_quant")
    id_ks = environment.shared_fused_ops_compile_identity()
    assert id_on != id_off and id_on != id_ks and id_off == "disabled"
