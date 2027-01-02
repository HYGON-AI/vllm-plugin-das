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

    # ep_size=1, EPLB, bias, wrong backend, offloading, sleep_mode rejected.
    assert mod.supports_deepgemm_megamoe(_make_moe_config(ep_size=1), quant_mode="fp8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(enable_eplb=True), quant_mode="fp8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(has_bias=True), quant_mode="w4a8", config=cfg_graph) is False
    assert mod.supports_deepgemm_megamoe(_make_moe_config(moe_backend="deep_gemm"), quant_mode="fp8", config=cfg_graph) is False
    cfg_uva = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8]),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=8.0),
            prefetch=SimpleNamespace(offload_group_size=0),
        ),
    )
    cfg_prefetch = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8]),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0.0),
            prefetch=SimpleNamespace(offload_group_size=2),
        ),
    )
    cfg_sleep = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False, enable_sleep_mode=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 8]),
    )
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_uva) is False
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="w4a8", config=cfg_prefetch) is False
    assert mod.supports_deepgemm_megamoe(moe, quant_mode="fp8", config=cfg_sleep) is False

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
    from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
        DecoderReplayCudaGraphManager,
    )
    from hcu_vllm_das.moe import deepgemm_megamoe as mod

    monkeypatch.setattr(
        DecoderReplayCudaGraphManager, "run", DecoderReplayCudaGraphManager.run
    )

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
    monkeypatch.setattr(mod, "require_update_preflight", lambda: None)

    # 1. Phase-2 peer pack failure -> configures buffer BEFORE transform, then
    #    symmetrically destroys and uncaches the newly created SymmBuffer.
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

    def fake_all_gather_p2_fail(out_list, obj, group=None):
        gather_step[0] += 1
        if gather_step[0] <= 3:
            # Step 1: policy sync; Step 2: preflight sync; Step 3: Phase-1 buffer sync
            out_list[0] = obj
            out_list[1] = obj
        else:
            # Step 4: Phase-2 packing sync: rank 1 failed local pack
            out_list[0] = obj
            out_list[1] = "RuntimeError: rank1 pack OOM"

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_p2_fail)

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
    # Buffer MUST be acquired before transform AND rolled back on peer failure.
    symm_idx = next(i for i, c in enumerate(calls) if c[0] == "symm_buf")
    xform_idx = next(i for i, c in enumerate(calls) if c[0] == "transform")
    assert symm_idx < xform_idx
    assert destroyed == [("w8a8", 512)]
    assert ep_fail._hcu_unified_mega_buffers == {}

    # 2. Successful FP8 load -> runs M>0 with -1 padding sanitization AND M==0 without skipping collective -> ep.destroy releases SymmBuffer BEFORE orig_destroy.
    calls.clear()
    destroyed.clear()
    order = []
    ep_ok = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        device_group="dev_ok",
        cpu_group="cpu_ok",
        destroy=lambda: (order.append("ep_ok"), ep_destroyed.append("ep_ok")),
    )
    monkeypatch.setattr(mod, "get_ep_group", lambda: ep_ok)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group=None: [out.__setitem__(i, obj) for i in range(len(out))])

    m_ok = mod.HcuDeepGemmMegaMoEMethod(None, None, moe, "layer.1", quant_mode="fp8")
    m_ok.process_weights_after_loading(layer)
    # Capacity-dependent FP8 buffer MUST be configured before weight transform.
    assert next(i for i, c in enumerate(calls) if c[0] == "symm_buf") < next(
        i for i, c in enumerate(calls) if c[0] == "transform"
    )
    # Packed weight tensors MUST alias installed layer parameters (zero duplicate VRAM).
    assert m_ok.moe_kernel.fused_experts.l1[0].data_ptr() == layer.w13_weight.data_ptr()
    assert m_ok.moe_kernel.fused_experts.l2[0].data_ptr() == layer.w2_weight.data_ptr()
    # Reload guard: validate_weight_update and double postprocessing MUST raise.
    with pytest.raises(RuntimeError, match="cannot update packed weights"):
        m_ok.validate_weight_update(layer, operation="reload_weights")
    m_reload = mod.HcuDeepGemmMegaMoEMethod(None, None, moe, "layer.reload", quant_mode="fp8")
    m_reload.process_weights_after_loading(layer)
    with pytest.raises(RuntimeError, match="postprocessed twice"):
        m_reload.process_weights_after_loading(layer)
    with pytest.raises(RuntimeError, match="postprocessed twice"):
        m_reload.apply(layer, torch.randn((1, 512), dtype=torch.bfloat16), torch.ones((1, 2)), torch.zeros((1, 2), dtype=torch.int32))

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
    orig_buf_destroy = next(iter(ep_ok._hcu_unified_mega_buffers.values())).destroy
    next(iter(ep_ok._hcu_unified_mega_buffers.values())).destroy = lambda: (
        order.append("buf"),
        orig_buf_destroy(),
    )
    ep_ok.destroy()
    assert order == ["buf", "ep_ok"]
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

    counts = _cuda_like(torch.tensor([3, 257, 10], dtype=torch.int32))
    counts_orig = counts.clone()
    emap = _cuda_like(torch.tensor([0, 1, 2, -1], dtype=torch.int32))
    starts = _cuda_like(torch.full((3,), -99, dtype=torch.int32))
    # Include out-of-bounds sentinel ID 99 to test upper-bound clamping safety!
    topk = _cuda_like(torch.tensor([[0, 99], [1, -1]], dtype=torch.int32))
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((1024, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((1024,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert len(seen) == 1 and seen[0][0] == "scatter"
    assert torch.equal(seen[0][1], torch.tensor([3, 257, 10], dtype=torch.int32))
    assert seen[0][2][0, 1].item() == -1  # out-of-bounds sentinel 99 mapped to -1
    assert seen[0][3] is None and seen[0][4] == 3 and seen[0][5] == 256
    assert torch.equal(counts, counts_orig)  # caller's counts untouched!
    # expert_start_loc populated matching Core ep_scatter post-scatter ends:
    # starts = [0, 256, 768], ends = starts + counts = [3, 513, 778]
    assert starts.tolist() == [3, 513, 778]

    # Empty expert_map (numel == 0) must map all IDs to -1 without OOB indexing!
    empty_emap = _cuda_like(torch.empty((0,), dtype=torch.int32))
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=empty_emap,
        output_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((1024, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((1024,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert seen[-1][2].tolist() == [[-1, -1], [-1, -1]]

    # expert_map=None must still mask >= num_local_experts sentinel IDs to -1!
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=None,
        output_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((1024, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((1024,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert seen[-1][2].tolist() == [[0, -1], [1, -1]]

    # Mismatched output_tensor_scale rows -> safely falls back to Core.
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((512, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((1024,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert core_calls == ["core_scatter"]
    core_calls.clear()

    mod.ep_gather_fast(
        input_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.bfloat16)),
        recv_topk_ids=topk,
        recv_topk_weight=_cuda_like(torch.ones((2, 2), dtype=torch.float32)),
        input_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((2, 128), dtype=torch.bfloat16)),
    )
    assert seen[-1][0] == "gather"

    # Master switch OFF -> falls back to Core
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    mod.ep_scatter_fast(
        recv_x=_cuda_like(torch.zeros((2, 128), dtype=torch.float8_e4m3fn)),
        recv_x_scale=_cuda_like(torch.ones((2, 1), dtype=torch.float32)),
        recv_topk=topk,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=emap,
        output_tensor=_cuda_like(torch.zeros((1024, 128), dtype=torch.float8_e4m3fn)),
        output_tensor_scale=_cuda_like(torch.zeros((1024, 1), dtype=torch.float32)),
        m_indices=_cuda_like(torch.full((1024,), -1, dtype=torch.int32)),
        output_index=_cuda_like(torch.zeros((2, 2), dtype=torch.int32)),
        align_m=256,
        block_size=128,
    )
    assert core_calls == ["core_scatter"]


def test_aiter_topk_softmax_admission_and_padding(monkeypatch):
    from vllm.model_executor.layers.fused_moe.router import fused_topk_router as ftr
    from hcu_vllm_das import router_topk_softmax as mod

    provider_calls = []
    monkeypatch.setattr(mod, "_PROVIDER", lambda *a: provider_calls.append(a))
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

    # Static dim-1 width mismatch rejected even during torch.compile tracing.
    ids_bad_k = _cuda_like(torch.zeros((4, 4), dtype=torch.int32))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert mod._is_eligible(w, ids_bad_k, slots, g256) is False
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    # Empty batch (rows == 0) early-returns cleanly without invoking aiter.
    mod._hcu_aiter_topk_softmax_impl(
        torch.empty((0, 8), dtype=torch.float32),
        torch.empty((0, 8), dtype=torch.int32),
        torch.empty((0, 8), dtype=torch.int32),
        torch.empty((0, 64), dtype=torch.float32),
        True,
    )
    assert provider_calls == []

    # install() skips _resolve_provider when master switch is OFF.
    monkeypatch.setattr(ftr, "vllm_topk_softmax", ftr.vllm_topk_softmax)
    resolve_calls = []
    monkeypatch.setattr(mod, "_resolve_provider", lambda: resolve_calls.append(1))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod.install() is True
    assert resolve_calls == []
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

    monkeypatch.setattr(
        TritonFp8LinearKernel, "input_quant_key", TritonFp8LinearKernel.input_quant_key
    )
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

    # TritonInt8LinearKernel remains untouched so native INT8 callable anchors stay intact.
    assert not hasattr(TritonInt8LinearKernel.apply_weights, "__wrapped__")

    # Master switch OFF and -quant_fp8 opt-out disable FP8 key exposure cleanly.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert fp8_k.input_quant_key() is None
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")

    import vllm.model_executor.custom_op as custom_op_mod

    with monkeypatch.context() as mp:
        mp.setattr(
            custom_op_mod,
            "get_cached_compilation_config",
            lambda: SimpleNamespace(custom_ops=["none", "-quant_fp8"]),
        )
        assert fp8_k.input_quant_key() is None

    # Attention fusion guards (non-short-circuiting via CUDA-like tensors).
    monkeypatch.setattr(gate_mod, "_device_arch", lambda idx: "gfx938")
    monkeypatch.setattr(norm_mod, "_device_arch", lambda idx: "gfx938")

    y = _cuda_like(torch.randn((4, 2048), dtype=torch.bfloat16))
    g = _cuda_like(torch.randn((4, 2048), dtype=torch.bfloat16))
    assert gate_mod._is_eligible(y, g, kFp8DynamicTokenSym) is True
    assert gate_mod._is_eligible(y, g, kInt8DynamicTokenSym) is True
    # 3D [M, H, D] must be rejected so fused_gate_quant never computes per-head scale.
    y3d = _cuda_like(torch.randn((4, 8, 256), dtype=torch.bfloat16))
    g3d = _cuda_like(torch.randn((4, 8, 256), dtype=torch.bfloat16))
    assert gate_mod._is_eligible(y3d, g3d, kFp8DynamicTokenSym) is False
    assert gate_mod._is_eligible(_cuda_like(torch.randn((4, 9000), dtype=torch.bfloat16)), _cuda_like(torch.randn((4, 9000), dtype=torch.bfloat16)), kFp8DynamicTokenSym) is False

    x3 = _cuda_like(torch.randn((4, 16, 128), dtype=torch.bfloat16))
    z3 = _cuda_like(torch.randn((4, 16, 128), dtype=torch.bfloat16))
    w1 = _cuda_like(torch.ones((128,), dtype=torch.bfloat16))
    norm_ok = SimpleNamespace(weight=w1, bias=None, norm_before_gate=True, activation="silu", group_size=None, eps=1e-6)
    norm_bad = SimpleNamespace(weight=w1, bias=None, norm_before_gate=False, activation="silu", group_size=None, eps=1e-6)
    assert norm_mod._is_eligible(norm_ok, x3, z3, kFp8DynamicTokenSym) is True
    assert norm_mod._is_eligible(norm_ok, x3, z3, kInt8DynamicTokenSym) is True
    assert norm_mod._is_eligible(norm_bad, x3, z3, kFp8DynamicTokenSym) is False

    # Explicit -rms_norm_gated opt-out or forward_native dispatch MUST disable
    # fused gated RMSNorm+quant and delegate to the original projection path.
    for opt_out_ops in (["all", "-rms_norm_gated"], ["none", "-rms_norm_gated"]):
        with monkeypatch.context() as mp:
            mp.setattr(
                custom_op_mod,
                "get_cached_compilation_config",
                lambda _ops=opt_out_ops: SimpleNamespace(custom_ops=_ops),
            )
            assert norm_mod._is_eligible(norm_ok, x3, z3, kFp8DynamicTokenSym) is False
            assert norm_mod._is_eligible(norm_ok, x3, z3, kInt8DynamicTokenSym) is False

    class _FakeNormWithNative:
        name = "rms_norm_gated"
        weight = w1
        bias = None
        norm_before_gate = True
        activation = "silu"
        group_size = None
        eps = 1e-6

        def forward_native(self, x, z=None):
            return x

        def forward_hip(self, x, z=None):
            return x

    native_norm = _FakeNormWithNative()
    native_norm._forward_method = native_norm.forward_hip
    assert norm_mod._is_eligible(native_norm, x3, z3, kFp8DynamicTokenSym) is True
    native_norm._forward_method = native_norm.forward_native
    assert norm_mod._is_eligible(native_norm, x3, z3, kFp8DynamicTokenSym) is False
    assert norm_mod._is_eligible(native_norm, x3, z3, kInt8DynamicTokenSym) is False

    # Verify wrapped QwenGatedDeltaNetAttention._output_projection delegates to
    # original when -rms_norm_gated is configured (even with forward_hip active)
    # instead of launching the fused op.
    from vllm.model_executor.layers.fusion.quant_activation import expose_input_quant_key
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    native_norm._forward_method = native_norm.forward_hip
    fp8_k.config = SimpleNamespace(activation_quant_key=kFp8DynamicTokenSym)
    assert norm_mod.install() is True
    orig_calls = []
    orig_proj = QwenGatedDeltaNetAttention._output_projection
    fake_out_proj = torch.nn.Module()
    fake_out_proj.input_scale_ub = None
    fake_out_proj.forward = lambda qa: ("fused_out", None)
    expose_input_quant_key(fake_out_proj, fp8_k)
    fake_attn = SimpleNamespace(norm=native_norm, out_proj=fake_out_proj)
    fused_calls = []
    with monkeypatch.context() as mp:
        wrapped_orig = orig_proj._hcu_original
        mp.setattr(
            QwenGatedDeltaNetAttention,
            "_output_projection",
            lambda self, x, z: orig_calls.append((x, z)) or "delegated",
        )
        assert norm_mod.install() is True
        mp.setattr(
            torch.ops.vllm,
            "hcu_gated_rmsnorm_dynamic_quant",
            lambda x, z, w, eps, is_fp8: (
                fused_calls.append(is_fp8),
                (torch.empty((x.shape[0], x.shape[1] * x.shape[2]), dtype=torch.float8_e4m3fn),
                 torch.ones((x.shape[0], 1), dtype=torch.float32)),
            )[1],
        )
        # Positive control: without -rms_norm_gated, the wrapper launches the fused op.
        mp.setattr(
            custom_op_mod,
            "get_cached_compilation_config",
            lambda: SimpleNamespace(custom_ops=["all"]),
        )
        assert QwenGatedDeltaNetAttention._output_projection(fake_attn, x3, z3) == "fused_out"
        assert fused_calls == [True] and orig_calls == []

        # Negative check: with -rms_norm_gated, the wrapper delegates to original.
        mp.setattr(
            custom_op_mod,
            "get_cached_compilation_config",
            lambda: SimpleNamespace(custom_ops=["all", "-rms_norm_gated"]),
        )
        assert QwenGatedDeltaNetAttention._output_projection(fake_attn, x3, z3) == "delegated"
        assert fused_calls == [True] and len(orig_calls) == 1
        mp.setattr(QwenGatedDeltaNetAttention, "_output_projection", orig_proj)
        assert getattr(QwenGatedDeltaNetAttention._output_projection, "_hcu_original", None) is wrapped_orig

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


def test_megamoe_dp_extent_chunk_padding_v4_pcp_and_int8_consumer(monkeypatch):
    import torch.distributed as dist
    from hcu_vllm_das.moe import deepgemm_megamoe as mod
    from hcu_vllm_das.quantization import channel_fp8_moe, triton_quant_activation, v41_int8_consumer
    from vllm.model_executor.kernels.linear.fp8.triton import TritonFp8LinearKernel
    from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
    from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
        DecoderReplayCudaGraphManager,
    )

    monkeypatch.setattr(
        TritonFp8LinearKernel, "input_quant_key", TritonFp8LinearKernel.input_quant_key
    )
    monkeypatch.setattr(
        DecoderReplayCudaGraphManager, "run", DecoderReplayCudaGraphManager.run
    )

    # 1. Uneven DP+EP: _synchronized_extent MUST prefer dp_metadata over rank-local batch_descriptor.
    moe_dp = _make_moe_config(ep_size=2, dp_size=2, num_experts=16, hidden=512, inter=256, topk=2)
    fake_ctx = SimpleNamespace(
        batch_descriptor=SimpleNamespace(num_tokens=1024),
        dp_metadata=SimpleNamespace(
            max_tokens_across_dp_cpu=None,
            num_tokens_across_dp_cpu=torch.tensor([1024, 8192], dtype=torch.int64),
            local_sizes=[1024, 8192],
        ),
        is_padding=torch.tensor([True, False, False, False], dtype=torch.bool),
    )
    monkeypatch.setattr(mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(mod, "get_forward_context", lambda: fake_ctx)
    assert mod._synchronized_extent(moe_dp, None, 1024, 4096) == 8192

    # 1b. PCP+EP and TP+SP with dp_size==1 MUST NOT short-circuit to rank-local
    #     batch_descriptor, and when cpu_group is None MUST use device_group with
    #     a CUDA tensor (never CPU tensor on RCCL/NCCL group).
    seen_reduces = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mod, "_is_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    orig_tensor = torch.tensor
    created_devices = []

    def fake_tensor(data, *, dtype=None, device=None):
        created_devices.append(str(device))
        return orig_tensor(data, dtype=dtype, device="cpu")

    def fake_all_reduce(t, op=None, group=None):
        seen_reduces.append((int(t.item()), group))
        t.fill_(8192)

    monkeypatch.setattr(mod.torch, "tensor", fake_tensor)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        mod,
        "get_forward_context",
        lambda: SimpleNamespace(
            batch_descriptor=SimpleNamespace(num_tokens=1024), dp_metadata=None
        ),
    )
    ep_no_cpu = SimpleNamespace(cpu_group=None, device_group="rccl_dev_grp")
    for moe_uneven in (
        _make_moe_config(ep_size=4, pcp_size=4, dp_size=1),
        _make_moe_config(ep_size=4, is_sp=True, dp_size=1),
    ):
        assert mod._synchronized_extent(moe_uneven, ep_no_cpu, 1024, 4096) == 8192
    assert seen_reduces == [(1024, "rccl_dev_grp"), (1024, "rccl_dev_grp")]
    assert created_devices == ["cuda:0", "cuda:0"]
    monkeypatch.setattr(mod.torch, "tensor", orig_tensor)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # 2. Multi-chunk run() with VLLM_MOE_SKIP_PADDING=1 MUST slice is_padding at chunk_offset.
    mega, calls, _ = _make_fake_mega(mls_enabled=True)
    monkeypatch.setattr(envs, "VLLM_MOE_SKIP_PADDING", True)
    # Chunk size cap=2, 4 total rows: row 0 is padding, row 2 (index 0 of chunk 1) is REAL.
    fake_ctx_chunk = SimpleNamespace(
        batch_descriptor=SimpleNamespace(num_tokens=4),
        dp_metadata=None,
        is_padding=torch.tensor([True, False, False, True], dtype=torch.bool),
    )
    monkeypatch.setattr(mod, "get_forward_context", lambda: fake_ctx_chunk)
    moe_c = _make_moe_config(ep_size=2, dp_size=1, num_experts=16, hidden=64, inter=32, topk=2)
    buf_c = SimpleNamespace(num_max_tokens_per_rank=2)
    exp = mod._UnifiedMegaExperts(
        moe_c,
        mod.FusedMoEQuantConfig.make(torch.float8_e4m3fn, per_act_token_quant=True, per_out_ch_quant=True),
        mega=mega,
        buffer=buf_c,
        ep_group=None,
        l1=(None, None),
        l2=(None, None),
        quant_mode="fp8",
        use_mls=False,
        use_hang_fix=False,
        clamp=float("inf"),
    )
    x4 = torch.zeros((4, 64), dtype=torch.bfloat16)
    out4 = torch.empty_like(x4)
    ids4 = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int32)
    w4 = torch.full((4, 2), 0.5, dtype=torch.float32)
    exp.run(out4, x4, ids4, w4)
    prep_calls = [c for c in calls if c[0] == "preprocess"]
    assert len(prep_calls) == 2
    # Chunk 0: row 0 masked (weight=0), row 1 preserved (weight=0.5)
    assert prep_calls[0][4][0].tolist() == [0.0, 0.0]
    assert prep_calls[0][4][1].tolist() == [0.5, 0.5]
    # Chunk 1: row 2 (local idx 0) MUST stay preserved (weight=0.5), row 3 masked (weight=0)
    assert prep_calls[1][4][0].tolist() == [0.5, 0.5]
    assert prep_calls[1][4][1].tolist() == [0.0, 0.0]

    # 3. DeepSeek V4 PCP4/EP4 HT routes to unified HcuDeepGemmMegaMoEMethod (not V4.1 384-expert method).
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(mod, "_load_mega_provider", lambda: mega)
    monkeypatch.setattr(mod, "get_current_vllm_config_or_none", lambda: SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
    ))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    moe_v4_pcp = _make_moe_config(
        ep_size=4, pcp_size=4, tp_size=1, dp_size=1, ht=True,
        num_experts=256, num_logical_experts=256, num_local_experts=64,
        topk=6, hidden=4096, inter=2048, moe_backend="deep_gemm_mega_moe",
    )
    v4_method = channel_fp8_moe.create_channel_fp8_moe_method(None, None, moe_v4_pcp, "layers.0.ffn.experts")
    assert isinstance(v4_method, mod.HcuDeepGemmMegaMoEMethod)

    # 4. triton_quant_activation.install() leaves TritonInt8LinearKernel untouched for
    #    both v41_int8_consumer and hcu_adapter lightop_int8_linear native anchors.
    assert triton_quant_activation.install() is True
    assert not hasattr(TritonInt8LinearKernel.apply_weights, "__wrapped__")
    kernel = object.__new__(TritonInt8LinearKernel)
    assert v41_int8_consumer.original_method(
        kernel, "apply_weights", v41_int8_consumer._KERNEL_APPLY
    ) is True

    # 5. DSV4.1 DecoderReplayCudaGraphManager.run dtype alignment: int32 input_ids -> int64 buffer.
    from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
        DecoderReplayCudaGraphManager,
    )

    mod._patch_dsv41_decoder_replay_input_ids_dtype()
    seen_inputs = []
    mgr = object.__new__(DecoderReplayCudaGraphManager)
    mgr.input_buffers = [
        torch.zeros((4, 8), dtype=torch.bfloat16),
        torch.zeros((4,), dtype=torch.int64),
        torch.zeros((4,), dtype=torch.int64),
    ]
    mgr.breakable_cg_runner = lambda *args: (seen_inputs.extend(args), (args[0].clone(),))[1]
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph.get_forward_context",
        lambda: SimpleNamespace(batch_descriptor=SimpleNamespace(num_tokens=2)),
    )
    rows = torch.tensor([0, 2], dtype=torch.int64)
    in_h = torch.randn((3, 8), dtype=torch.bfloat16)
    in_pos = torch.tensor([10, 11, 12], dtype=torch.int64)
    in_ids_i32 = torch.tensor([101, 102, 103], dtype=torch.int32)
    out = mgr.run(rows, (in_h, in_pos, in_ids_i32))
    assert out[0].shape == (2, 8)
    assert mgr.input_buffers[2][:2].tolist() == [101, 103]
    assert mgr.input_buffers[2].dtype == torch.int64


def test_lightop_ep_scatter_and_gather_mask_oob_ids_consistently(monkeypatch):
    """Scatter and gather must pass identical masked local_topk for OOB IDs & inv_idx==-1."""
    from hcu_vllm_das.moe import lightop_ep_permute as ep_mod

    recorded = {}

    def fake_scatter(rx, rs, local_topk, unused, counts_scratch, out_x, out_s, m_idx, out_idx, n_local, align):
        recorded["scatter_local_topk"] = local_topk.clone()
        # Simulate scatter writing valid index ONLY where local_topk >= 0.
        out_idx.fill_(-1)
        out_idx[0, 0] = 0

    def fake_gather(inp, local_topk, weights, inv_idx, unused, out):
        recorded["gather_local_topk"] = local_topk.clone()

    monkeypatch.setattr(ep_mod, "_resolve_providers", lambda: (fake_scatter, fake_gather))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)

    # 2 local experts, expert_map=None, topk_ids=[[0, 2, -1]] (ID 2 is OOB >= 2).
    recv_x = _cuda_like(torch.zeros((1, 16), dtype=torch.int8))
    recv_s = _cuda_like(torch.ones((1, 1), dtype=torch.float32))
    topk_ids = _cuda_like(torch.tensor([[0, 2, -1]], dtype=torch.int32))
    topk_w = _cuda_like(torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32))
    counts = _cuda_like(torch.tensor([1, 0], dtype=torch.int32))
    starts = _cuda_like(torch.empty((2,), dtype=torch.int32))
    out_x = _cuda_like(torch.zeros((256, 16), dtype=torch.int8))
    out_s = _cuda_like(torch.zeros((256, 1), dtype=torch.float32))
    m_idx = _cuda_like(torch.full((256,), -1, dtype=torch.int32))
    inv_idx = _cuda_like(torch.empty((1, 3), dtype=torch.int32))
    gather_in = _cuda_like(torch.zeros((256, 16), dtype=torch.bfloat16))
    gather_out = _cuda_like(torch.zeros((1, 16), dtype=torch.bfloat16))

    ep_mod.ep_scatter_fast(
        recv_x=recv_x,
        recv_x_scale=recv_s,
        recv_topk=topk_ids,
        num_recv_tokens_per_expert=counts,
        expert_start_loc=starts,
        expert_map=None,
        output_tensor=out_x,
        output_tensor_scale=out_s,
        m_indices=m_idx,
        output_index=inv_idx,
    )
    assert recorded["scatter_local_topk"].tolist() == [[0, -1, -1]]
    assert inv_idx.tolist() == [[0, -1, -1]]

    # 1. Explicit num_local_experts=2 matches scatter mask even if inv_idx were non-negative.
    ep_mod.ep_gather_fast(
        input_tensor=gather_in,
        recv_topk_ids=topk_ids,
        recv_topk_weight=topk_w,
        input_index=_cuda_like(torch.tensor([[0, 5, -1]], dtype=torch.int32)),
        expert_map=None,
        output_tensor=gather_out,
        num_local_experts=2,
    )
    assert recorded["gather_local_topk"].tolist() == [[0, -1, -1]]

    # 2. Even if caller omits num_local_experts, inv_idx == -1 from scatter STILL masks slot to -1.
    ep_mod.ep_gather_fast(
        input_tensor=gather_in,
        recv_topk_ids=topk_ids,
        recv_topk_weight=topk_w,
        input_index=inv_idx,
        expert_map=None,
        output_tensor=gather_out,
    )
    assert recorded["gather_local_topk"].tolist() == [[0, -1, -1]]
