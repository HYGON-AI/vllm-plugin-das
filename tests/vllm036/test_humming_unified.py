# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for unified HCU Humming linear, MoE, and MegaMoE integration."""
from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.moe import humming_w4a8 as mod
from hcu_vllm_das.quantization import channel_w4a8 as cw


def _channel_w4a8_scheme():
    return {
        "format": "pack-quantized",
        "weights": SimpleNamespace(
            num_bits=4,
            type="int",
            strategy="channel",
            symmetric=True,
            dynamic=False,
            group_size=None,
        ),
        "input_activations": SimpleNamespace(
            num_bits=8,
            type="int",
            strategy="token",
            symmetric=True,
            dynamic=True,
            group_size=None,
        ),
    }


def _fake_moe(
    backend="humming",
    *,
    dtype=torch.bfloat16,
    has_bias=False,
    is_act_and_mul=True,
    is_lora=False,
):
    return SimpleNamespace(
        moe_backend=backend,
        in_dtype=dtype,
        has_bias=has_bias,
        is_act_and_mul=is_act_and_mul,
        is_lora_enabled=is_lora,
    )


def _megamoe_config(
    *,
    activation=None,
    ep_size: int = 8,
    ep_rank: int = 0,
    dp_size: int = 1,
    tp_size: int = 1,
    pcp_size: int = 1,
    use_ep: bool = True,
    enable_eplb: bool = False,
    is_sequence_parallel: bool = False,
    sp_size: int = 1,
    num_experts: int = 64,
    experts_per_token: int = 6,
    hidden_dim: int = 128,
    intermediate_size_per_partition: int = 64,
    max_num_tokens: int = 256,
    skip_final_all_reduce: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    swiglu_limit: float | None = None,
):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if activation is None:
        activation = MoEActivation.SILU
    parallel = SimpleNamespace(
        use_ep=use_ep,
        ep_size=ep_size,
        ep_rank=ep_rank,
        dp_size=dp_size,
        tp_size=tp_size,
        pcp_size=pcp_size,
        enable_eplb=enable_eplb,
        is_sequence_parallel=is_sequence_parallel,
        use_passthrough_all2all=False,
        use_all2all_kernels=use_ep and (dp_size > 1 or pcp_size > 1 or is_sequence_parallel),
    )
    return SimpleNamespace(
        moe_parallel_config=parallel,
        tp_size=tp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        ep_rank=ep_rank,
        pcp_size=pcp_size,
        sp_size=sp_size,
        use_ep=use_ep,
        is_sequence_parallel=is_sequence_parallel,
        in_dtype=torch.bfloat16,
        has_bias=False,
        is_act_and_mul=activation.is_gated,
        is_lora_enabled=False,
        activation=activation,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        hidden_dim=hidden_dim,
        intermediate_size_per_partition=intermediate_size_per_partition,
        max_num_tokens=max_num_tokens,
        moe_backend="humming",
        skip_final_all_reduce=skip_final_all_reduce,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
    )


def _linear_expert_map(num_experts: int, ep_size: int, ep_rank: int) -> torch.Tensor:
    local = num_experts // ep_size
    emap = torch.full((num_experts,), -1, dtype=torch.int32)
    start = ep_rank * local
    emap[start : start + local] = torch.arange(local, dtype=torch.int32)
    return emap


def _round_robin_expert_map(num_experts: int, ep_size: int, ep_rank: int) -> torch.Tensor:
    emap = torch.full((num_experts,), -1, dtype=torch.int32)
    slot = 0
    for e in range(num_experts):
        if e % ep_size == ep_rank:
            emap[e] = slot
            slot += 1
    return emap


def _make_fake_megamoe_provider():
    packed_calls = []
    runner_calls = []
    forward_calls = []
    closed = []
    cache = {}

    class FakeProvider:
        @staticmethod
        def megamoe_available(arch=None):
            return True

        @staticmethod
        def pack_megamoe_w4a8(raw, scale, *, arch=None):
            packed_calls.append(
                (tuple(raw.shape), raw.dtype, float(scale.mean().item()), arch)
            )
            return ("packed", raw.shape, scale.clone())

        @staticmethod
        def acquire_megamoe_runner(**kwargs):
            runner_calls.append(kwargs)
            role = kwargs["role"]
            key = (
                kwargs.get("group"),
                kwargs.get("control_group"),
                "cuda:0",
                role,
                kwargs.get("num_experts"),
                kwargs.get("topk"),
                kwargs.get("hidden"),
                kwargs.get("inter"),
                kwargs.get("capacity"),
                kwargs.get("activation_clamp_mode"),
                kwargs.get("activation_alpha"),
                kwargs.get("activation_beta"),
                kwargs.get("activation_limit"),
            )
            if key in cache:
                return cache[key], key, False

            def _run(
                x,
                topk_ids,
                topk_weights,
                w13,
                w2,
                *,
                shared_out=None,
                rounds=1,
                global_max_tokens=None,
            ):
                forward_calls.append(
                    (role, tuple(x.shape), shared_out is not None, rounds, global_max_tokens)
                )
                out = x * 2.0
                if shared_out is not None:
                    out = out + shared_out
                return out

            cache[key] = _run
            return _run, key, True

        @staticmethod
        def build_megamoe_runner(**kwargs):
            return FakeProvider.acquire_megamoe_runner(**kwargs)[0]

        @staticmethod
        def close_megamoe_runners(*, group=None, role=None, key=None, collective=True):
            closed.append((group, role, key, collective))
            if key is not None:
                cache.pop(key, None)
            else:
                for k in list(cache.keys()):
                    if (group is None or k[0] == group) and (role is None or k[3] == role):
                        cache.pop(k, None)

    return FakeProvider, packed_calls, runner_calls, forward_calls, closed


def _make_ct_layer(local_experts: int = 8, hidden: int = 128, inter: int = 64):
    layer = torch.nn.Module()
    layer.w13_weight_packed = torch.nn.Parameter(
        torch.zeros((local_experts, 2 * inter, hidden // 8), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w2_weight_packed = torch.nn.Parameter(
        torch.zeros((local_experts, hidden, inter // 8), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.full((local_experts, 2 * inter, 1), 16.0),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.full((local_experts, hidden, 1), 16.0),
        requires_grad=False,
    )
    layer.apply_router_weight_on_input = False
    return layer


def _make_slimquant_layer(local_experts: int = 8, hidden: int = 128, inter: int = 64):
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(
        torch.zeros((local_experts, 2 * inter, hidden // 2), dtype=torch.int8),
        requires_grad=False,
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.zeros((local_experts, hidden, inter // 2), dtype=torch.int8),
        requires_grad=False,
    )
    layer.w13_weight_scale = torch.nn.Parameter(
        torch.full((local_experts, 2 * inter, 1), 0.5),
        requires_grad=False,
    )
    layer.w2_weight_scale = torch.nn.Parameter(
        torch.full((local_experts, hidden, 1), 0.25),
        requires_grad=False,
    )
    layer.apply_router_weight_on_input = False
    return layer


def test_slimquant_bytes_to_humming_int32_matches_signed_nibbles():
    e, n, k = 2, 4, 16
    vals = torch.randint(-8, 8, (e, n, k), dtype=torch.int8)
    even = vals[..., 0::2] & 0x0F
    odd = vals[..., 1::2] & 0x0F
    slim = ((even << 4) | odd).to(torch.uint8).view(torch.int8)

    packed_i32 = mod.slimquant_bytes_to_humming_int32(slim)
    assert packed_i32.dtype == torch.int32
    assert packed_i32.shape == (e, n, k // 8)

    u8 = packed_i32.view(torch.uint8)
    rec_even = (u8 & 0x0F).to(torch.int8) - 8
    rec_odd = ((u8 >> 4) & 0x0F).to(torch.int8) - 8
    rec = torch.stack((rec_even, rec_odd), dim=-1).flatten(-2)
    assert torch.equal(rec, vals)


def test_channel_moe_method_routes_humming_when_eligible(monkeypatch):
    scheme = _channel_w4a8_scheme()
    moe = _fake_moe("humming")
    monkeypatch.setattr(mod, "supports_humming_w4a8_moe", lambda s, m: True)

    method = cw.channel_moe_method(scheme, moe, "model.layers.0.mlp.experts")
    assert isinstance(method, mod.HcuHummingChannelW4A8MoEMethod)
    assert method.slimquant_format is False


def test_channel_moe_method_falls_back_when_humming_disabled(monkeypatch):
    scheme = _channel_w4a8_scheme()
    moe = _fake_moe("humming")
    monkeypatch.setattr(mod, "supports_humming_w4a8_moe", lambda s, m: False)

    sentinel = object()
    monkeypatch.setattr(cw, "ChannelW4A8Method", lambda *a, **kw: sentinel)
    assert cw.channel_moe_method(scheme, moe, "model.layers.0.mlp.experts") is sentinel


def test_supports_humming_w4a8_respects_master_switch_and_arch(monkeypatch):
    fake_caps = SimpleNamespace(
        use_local_humming=lambda arch, backend: arch in ("gfx936", "gfx938")
        and backend == "humming"
    )
    fake_provider = SimpleNamespace(check_available=lambda arch, weight_kind=None: (True, None))
    fake_vllm = SimpleNamespace(
        detect_hcu=lambda: SimpleNamespace(detected=True, architecture="gfx938")
    )
    modules = {
        "bridges.vllm": fake_vllm,
        "bridges.vllm_capabilities": fake_caps,
        "kernels.humming_dtk": fake_provider,
    }
    monkeypatch.setattr(mod, "_adapter_module", modules.__getitem__)

    assert mod.supports_humming_w4a8_moe(None, _fake_moe("humming")) is True
    assert mod.supports_humming_w4a8_moe(None, _fake_moe("auto")) is False
    assert mod.supports_humming_w4a8_moe(None, _fake_moe("humming", has_bias=True)) is False
    assert mod.supports_humming_w4a8_moe(None, _fake_moe("humming", is_lora=True)) is False

    modules["kernels.humming_dtk"] = SimpleNamespace(
        check_available=lambda arch, weight_kind=None: (False, "disabled")
    )
    assert mod.supports_humming_w4a8_moe(None, _fake_moe("humming")) is False


def test_slimquant_config_routes_humming_when_eligible(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from hcu_vllm_das.slimquant import SlimQuantConfig

    cfg = SlimQuantConfig({"quant_method": "slimquant", "activation_scheme": "dynamic"})
    layer = object.__new__(RoutedExperts)
    layer.moe_config = _fake_moe("humming")
    monkeypatch.setattr(mod, "supports_humming_w4a8_moe", lambda s, m: True)

    method = cfg.get_quant_method(layer, "model.layers.0.mlp.experts")
    assert isinstance(method, mod.HcuHummingChannelW4A8MoEMethod)
    assert method.slimquant_format is True


def test_humming_int32_slimquant_roundtrip():
    torch.manual_seed(7)
    raw = torch.randint(-128, 128, (4, 16, 32), dtype=torch.int8)
    packed_i32 = mod.slimquant_bytes_to_humming_int32(raw)
    restored = mod.humming_int32_to_slimquant_bytes(packed_i32)
    assert torch.equal(restored, raw)


def test_humming_megamoe_ct_and_slimquant_unified_and_internal_kernel(monkeypatch):
    import vllm.distributed as vdist
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as mr

    FakeProvider, packed_calls, runner_calls, forward_calls, closed = (
        _make_fake_megamoe_provider()
    )
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )
    monkeypatch.setattr(
        vdist,
        "get_ep_group",
        lambda: types.SimpleNamespace(device_group="ep_dev", cpu_group="ep_cpu"),
    )

    moe = _megamoe_config(ep_size=8, ep_rank=2, dp_size=1, tp_size=1)
    layer_ct = _make_ct_layer()
    layer_ct.expert_placement_strategy = "linear"
    layer_ct.expert_map = _linear_expert_map(64, 8, 2)
    assert mod.supports_humming_megamoe(moe, layer_ct)

    # 1. CT pack-quantized W4A8 -> Humming MegaMoE with conforming internal kernel
    method_ct = mod.HcuHummingChannelW4A8MoEMethod(
        None, None, moe, "layer.0.experts", slimquant_format=False
    )
    method_ct.packed = None
    method_ct.process_weights_after_loading(layer_ct)

    assert method_ct._megamoe_active is True
    assert isinstance(method_ct.moe_kernel, mk.FusedMoEKernel)
    assert method_ct.supports_internal_mk is True
    assert method_ct.moe_kernel.output_is_reduced() is True
    assert method_ct.mk_can_overlap_shared_experts is False
    assert method_ct.is_monolithic is False
    assert method_ct.topk_indices_dtype == torch.int32
    assert method_ct.moe_kernel.prepare_finalize.num_dispatchers() == 8
    assert method_ct.moe_kernel.supports_deferred_moe_finalize() is False
    assert method_ct.get_fused_moe_quant_config(layer_ct) is method_ct.moe_quant_config
    assert packed_calls[0][:3] == ((8, 128, 64), torch.int8, 1.0)
    assert packed_calls[1][:3] == ((8, 128, 32), torch.int8, 1.0)
    # Raw CT weight/scale parameters must be released after native packing succeeds
    for attr in ("w13_weight_packed", "w2_weight_packed", "w13_weight_scale", "w2_weight_scale"):
        assert not hasattr(layer_ct, attr), f"raw CT parameter {attr} was not released"
    assert list(layer_ct.parameters()) == []

    # Verify Core MoERunner reduction & naive dispatch/combine ownership on TP+EP
    all_reduce_calls = []
    monkeypatch.setattr(
        mr,
        "tensor_model_parallel_all_reduce",
        lambda t: (all_reduce_calls.append(tuple(t.shape)), t * 10.0)[1],
    )
    runner = object.__new__(mr.MoERunner)
    runner.moe_config = moe
    runner.routed_experts = SimpleNamespace(quant_method=method_ct)
    assert runner._fused_output_is_reduced is True
    assert runner.do_naive_dispatch_combine is False

    routed = torch.ones((4, 128), dtype=torch.bfloat16)
    final = runner._maybe_reduce_final_output(routed, None, runner._fused_output_is_reduced)
    assert all_reduce_calls == []
    assert torch.equal(final, routed)

    # When shared experts exist, MoERunner reduces shared_output separately once
    shared = torch.ones((4, 128), dtype=torch.bfloat16)
    shared_reduced = runner._maybe_reduce_shared_expert_output(
        shared, runner._fused_output_is_reduced
    )
    assert all_reduce_calls == [(4, 128)]
    assert torch.allclose(shared_reduced, shared * 10.0)

    # Pure TP+EP decode (rows <= 128) and prefill (rows > 128) dispatch
    x_dec = torch.ones((4, 128), dtype=torch.bfloat16)
    out_dec = method_ct.apply(
        layer_ct,
        x_dec,
        torch.ones((4, 6)),
        torch.zeros((4, 6), dtype=torch.int32),
    )
    assert torch.allclose(out_dec, x_dec * 2.0)
    assert forward_calls[-1] == ("decode", (4, 128), False, 1, None)

    x_pre = torch.ones((200, 128), dtype=torch.bfloat16)
    out_pre = method_ct.apply(
        layer_ct,
        x_pre,
        torch.ones((200, 6)),
        torch.zeros((200, 6), dtype=torch.int32),
    )
    assert torch.allclose(out_pre, x_pre * 2.0)
    assert forward_calls[-1] == ("prefill", (200, 128), False, 1, 200)

    # 2. SlimQuant W4A8 -> Humming MegaMoE (scales unmodified)
    method_sq = mod.HcuHummingChannelW4A8MoEMethod.from_slimquant(moe, "layer.1.experts")
    method_sq.packed = None
    layer_sq = _make_slimquant_layer()
    layer_sq.expert_map = _linear_expert_map(64, 8, 2)
    method_sq.process_weights_after_loading(layer_sq)
    assert method_sq._megamoe_active is True
    assert isinstance(method_sq.moe_kernel, mk.FusedMoEKernel)
    assert method_sq.moe_kernel.output_is_reduced() is True
    assert packed_calls[2][:3] == ((8, 128, 64), torch.int8, 0.5)
    assert packed_calls[3][:3] == ((8, 128, 32), torch.int8, 0.25)
    for attr in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        assert not hasattr(layer_sq, attr), f"raw SlimQuant parameter {attr} was not released"
    assert list(layer_sq.parameters()) == []

    mod.HcuHummingChannelW4A8MoEMethod.close_megamoe()
    assert closed == [(None, None, None, True)]


def test_humming_megamoe_keeps_raw_weights_on_setup_failure(monkeypatch):
    import vllm.distributed as vdist

    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()
    calls = {"n": 0}

    def _fail_second_pack(raw, scale, *, arch=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated pack failure on w2")
        return ("packed", raw.shape, scale.clone())

    FakeProvider.pack_megamoe_w4a8 = staticmethod(_fail_second_pack)
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )
    monkeypatch.setattr(
        vdist,
        "get_ep_group",
        lambda: types.SimpleNamespace(device_group="ep_dev", cpu_group="ep_cpu"),
    )

    moe = _megamoe_config(ep_size=8, ep_rank=2, dp_size=1, tp_size=1)
    layer_ct = _make_ct_layer()
    layer_ct.expert_map = _linear_expert_map(64, 8, 2)
    method = mod.HcuHummingChannelW4A8MoEMethod(
        None, None, moe, "layer.fail.experts", slimquant_format=False
    )
    method.packed = None
    with pytest.raises(RuntimeError, match="simulated pack failure on w2"):
        method.process_weights_after_loading(layer_ct)

    assert method._megamoe_active is False
    assert hasattr(layer_ct, "w13_weight_packed")
    assert hasattr(layer_ct, "w2_weight_packed")
    assert hasattr(layer_ct, "w13_weight_scale")
    assert hasattr(layer_ct, "w2_weight_scale")


def test_humming_megamoe_rejects_unsupported_activations_and_falls_back(monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )

    assert mod.supports_humming_megamoe(_megamoe_config(activation=MoEActivation.SILU)) is True
    assert (
        mod._megamoe_activation_clamp_mode(_megamoe_config(activation=MoEActivation.SILU))
        == "silu"
    )
    assert (
        mod._megamoe_activation_clamp_mode(
            _megamoe_config(activation=MoEActivation.SILU, swiglu_limit=7.0)
        )
        == "swigluoai"
    )
    assert (
        mod.supports_humming_megamoe(
            _megamoe_config(activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE)
        )
        is True
    )
    assert (
        mod._megamoe_activation_clamp_mode(
            _megamoe_config(activation=MoEActivation.SWIGLUOAI_UNINTERLEAVE)
        )
        == "swigluoai"
    )

    for bad_act in (
        MoEActivation.GELU,
        MoEActivation.GELU_TANH,
        MoEActivation.RELU2,
        MoEActivation.SITU,
        MoEActivation.SWIGLUSTEP,
        MoEActivation.SWIGLUOAI,
        MoEActivation.SILU_NO_MUL,
    ):
        cfg = _megamoe_config(activation=bad_act)
        assert mod.supports_humming_megamoe(cfg) is False, f"{bad_act} must be rejected"

    # Verify GELU falls through process_weights_after_loading to ordinary Humming MoE
    fallback_sentinel = object()
    import sys
    import vllm.model_executor.layers.quantization.utils.humming as vh

    fake_vuh = types.SimpleNamespace(
        CompressedTensorsWeightSchema=lambda **kw: kw,
        CompressedTensorsInputSchema=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.humming", fake_vuh)
    monkeypatch.setattr(vh, "select_humming_moe_experts", lambda **kw: "OrdinaryHumming")
    monkeypatch.setattr(vh, "convert_to_humming_moe_kernel_format", lambda *a, **kw: None)
    monkeypatch.setattr(vh, "get_humming_moe_quant_config", lambda *a, **kw: "qcfg")
    monkeypatch.setattr(vh, "make_humming_moe_kernel", lambda **kw: fallback_sentinel)

    moe_gelu = _megamoe_config(activation=MoEActivation.GELU)
    method = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe_gelu, "layer.gelu")
    method.packed = None
    layer = _make_ct_layer()
    method.process_weights_after_loading(layer)
    assert method._megamoe_active is False
    assert method.moe_kernel is fallback_sentinel


def test_humming_megamoe_rejects_non_linear_placement_and_input_router_weights(monkeypatch):
    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )

    moe = _megamoe_config(ep_size=8, ep_rank=3, num_experts=64)

    # Valid linear placement passes
    linear_layer = _make_ct_layer()
    linear_layer.expert_placement_strategy = "linear"
    linear_layer.expert_map = _linear_expert_map(64, 8, 3)
    assert mod.supports_humming_megamoe(moe, linear_layer) is True

    # Round-robin expert_map rejected
    rr_layer = _make_ct_layer()
    rr_layer.expert_map = _round_robin_expert_map(64, 8, 3)
    assert mod.supports_humming_megamoe(moe, rr_layer) is False

    # Round-robin strategy string rejected even without expert_map
    rr_strat_layer = _make_ct_layer()
    rr_strat_layer.expert_placement_strategy = "round_robin"
    assert mod.supports_humming_megamoe(moe, rr_strat_layer) is False

    # Linear map belonging to a different rank rejected
    wrong_rank_layer = _make_ct_layer()
    wrong_rank_layer.expert_map = _linear_expert_map(64, 8, 0)
    assert mod.supports_humming_megamoe(moe, wrong_rank_layer) is False

    # Non-identity global_to_physical table rejected
    perm_layer = _make_ct_layer()
    perm_layer.expert_map = _linear_expert_map(64, 8, 3)
    perm_layer.expert_global_to_physical = torch.arange(63, -1, -1, dtype=torch.int32)
    assert mod.supports_humming_megamoe(moe, perm_layer) is False

    # Uneven num_experts % ep_size != 0 rejected
    assert mod.supports_humming_megamoe(_megamoe_config(ep_size=8, num_experts=60)) is False

    # skip_final_all_reduce=True rejected (incompatible with reduced-output internal kernel)
    assert mod.supports_humming_megamoe(_megamoe_config(skip_final_all_reduce=True)) is False

    # apply_router_weight_on_input=True rejected -> falls back to ordinary Humming MoE
    rw_layer = _make_ct_layer()
    rw_layer.expert_map = _linear_expert_map(64, 8, 3)
    rw_layer.apply_router_weight_on_input = True
    assert mod.supports_humming_megamoe(moe, rw_layer) is False

    fallback_kernel = SimpleNamespace(calls=[])
    fallback_kernel.apply = lambda **kw: fallback_kernel.calls.append(kw)
    import sys
    import vllm.model_executor.layers.quantization.utils.humming as vh

    fake_vuh = types.SimpleNamespace(
        CompressedTensorsWeightSchema=lambda **kw: kw,
        CompressedTensorsInputSchema=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "vllm.utils.humming", fake_vuh)
    monkeypatch.setattr(vh, "select_humming_moe_experts", lambda **kw: "OrdinaryHumming")
    monkeypatch.setattr(vh, "convert_to_humming_moe_kernel_format", lambda *a, **kw: None)
    monkeypatch.setattr(vh, "get_humming_moe_quant_config", lambda *a, **kw: "qcfg")
    monkeypatch.setattr(vh, "make_humming_moe_kernel", lambda **kw: fallback_kernel)

    for bad_layer in (rr_layer, rw_layer):
        method = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe, "layer.fb")
        method.packed = None
        method.process_weights_after_loading(bad_layer)
        assert method._megamoe_active is False
        assert method.moe_kernel is fallback_kernel
        bad_layer.w13_weight = torch.zeros((8, 128, 16), dtype=torch.int32)
        bad_layer.w2_weight = torch.zeros((8, 128, 8), dtype=torch.int32)
        x = torch.ones((2, 128), dtype=torch.bfloat16)
        method.apply(bad_layer, x, torch.ones((2, 6)), torch.zeros((2, 6), dtype=torch.int32))
        last_call = fallback_kernel.calls[-1]
        assert last_call["expert_map"] is bad_layer.expert_map
        assert last_call["apply_router_weight_on_input"] is bad_layer.apply_router_weight_on_input


def test_humming_megamoe_dp_synchronized_runner_selection(monkeypatch):
    import vllm.distributed as vdist
    import vllm.forward_context as fc
    from vllm.model_executor.layers.fused_moe.runner import moe_runner as mr

    FakeProvider, _, _, forward_calls, _ = _make_fake_megamoe_provider()
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )
    monkeypatch.setattr(
        vdist,
        "get_ep_group",
        lambda: types.SimpleNamespace(device_group="ep_dev", cpu_group="ep_cpu"),
    )

    moe_dp = _megamoe_config(ep_size=8, ep_rank=0, dp_size=2, max_num_tokens=256)
    layer = _make_ct_layer()
    layer.expert_map = _linear_expert_map(64, 8, 0)
    method = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe_dp, "layer.dp")
    method.packed = None
    method.process_weights_after_loading(layer)

    # MoERunner skips naive DP/EP dispatch/combine because supports_internal_mk is True
    runner = object.__new__(mr.MoERunner)
    runner.moe_config = moe_dp
    runner.routed_experts = SimpleNamespace(quant_method=method)
    assert runner.do_naive_dispatch_combine is False
    assert runner._fused_output_is_reduced is True

    # Case 1: Uneven DP [1, 200] -> local rank with 1 token MUST pick prefill (global_max=200)
    dp_meta = fc.DPMetadata(num_tokens_across_dp_cpu=torch.tensor([1, 200], dtype=torch.int32))
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: SimpleNamespace(dp_metadata=dp_meta))

    x_small = torch.ones((1, 128), dtype=torch.bfloat16)
    method.apply(layer, x_small, torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.int32))
    assert forward_calls[-1] == ("prefill", (1, 128), False, 1, 200)

    # Case 2: Idle DP rank [0, 200] -> 0 local tokens MUST enter prefill (global_max=200)
    dp_meta_idle_pre = fc.DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([0, 200], dtype=torch.int32)
    )
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(dp_metadata=dp_meta_idle_pre)
    )
    x_empty = torch.empty((0, 128), dtype=torch.bfloat16)
    method.apply(layer, x_empty, torch.empty((0, 6)), torch.empty((0, 6), dtype=torch.int32))
    assert forward_calls[-1] == ("prefill", (0, 128), False, 1, 200)

    # Case 3: Idle DP rank [0, 32] -> 0 local tokens MUST enter decode matching peer
    dp_meta_idle_dec = fc.DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([0, 32], dtype=torch.int32)
    )
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(dp_metadata=dp_meta_idle_dec)
    )
    method.apply(layer, x_empty, torch.empty((0, 6)), torch.empty((0, 6), dtype=torch.int32))
    assert forward_calls[-1] == ("decode", (0, 128), False, 1, None)

    # Case 4: dp_metadata.local_sizes (SP+DP context) overrides raw counts
    dp_meta_sp = fc.DPMetadata(
        num_tokens_across_dp_cpu=torch.tensor([64, 320], dtype=torch.int32),
        local_sizes=[32, 32, 160, 160],
    )
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(dp_metadata=dp_meta_sp)
    )
    x_sp = torch.ones((32, 128), dtype=torch.bfloat16)
    method.apply(layer, x_sp, torch.ones((32, 6)), torch.zeros((32, 6), dtype=torch.int32))
    assert forward_calls[-1] == ("prefill", (32, 128), False, 1, 160)

    # Case 5: DP > 1 without dp_metadata -> NEVER branch on local rows; always pick prefill
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)
    method.apply(layer, x_small, torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.int32))
    assert forward_calls[-1] == ("prefill", (1, 128), False, 1, None)

    # Case 6: Runtime defense-in-depth if apply_router_weight_on_input is mutated after load
    layer.apply_router_weight_on_input = True
    with pytest.raises(ValueError, match="apply_router_weight_on_input"):
        method.apply(layer, x_small, torch.ones((1, 6)), torch.zeros((1, 6), dtype=torch.int32))


def test_minimax31_humming_retains_quant_config_and_rejects_pcp_ep_runner(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from hcu_vllm_das.parallel import minimax31_ep_runner
    from hcu_vllm_das.quantization.minimax31 import MiniMax31SlimQuantConfig

    monkeypatch.setattr(mod, "supports_humming_w4a8_moe", lambda s, m: True)

    cfg = MiniMax31SlimQuantConfig(ignore=[], w8a8_include=[])
    cfg.routed_backend = "deepgemm_hipc_v1"
    moe = _megamoe_config(ep_size=1, ep_rank=0)
    layer = object.__new__(RoutedExperts)
    layer.moe_config = moe

    monkeypatch.setattr(minimax31_ep_runner, "_installed_factory", None)
    method = cfg.get_quant_method(layer, "language_model.model.layers.0.block_sparse_moe.experts")
    assert isinstance(method, mod.HcuHummingChannelW4A8MoEMethod)
    assert method.quant_config is cfg

    monkeypatch.setattr(minimax31_ep_runner, "_installed_factory", object())
    with pytest.raises(ValueError, match="minimax31_pcp_ep"):
        cfg.get_quant_method(layer, "language_model.model.layers.0.block_sparse_moe.experts")


def test_humming_hcu_test_is_gated_by_external_input():
    import importlib.util
    from pathlib import Path

    ci_path = Path(__file__).resolve().parents[2] / "tools" / "run_v036_ci.py"
    spec = importlib.util.spec_from_file_location("run_v036_ci_probe", ci_path)
    ci_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ci_mod)

    assert ci_mod.EXTERNAL_INPUTS["tests/vllm036/test_humming_hcu.py"] == "RUN_HCU_HUMMING_GPU"
    assert "tests/vllm036/test_humming_hcu.py" not in ci_mod.selected_files("device", {})
    assert "tests/vllm036/test_humming_hcu.py" not in ci_mod.selected_files("device-gfx938", {})
    assert "tests/vllm036/test_humming_hcu.py" in ci_mod.selected_files(
        "device-gfx938", {"RUN_HCU_HUMMING_GPU": "1"}
    )


def test_humming_megamoe_ep_destroy_and_partial_init_cleanup(monkeypatch):
    import vllm.distributed as vdist

    events = []
    fail_prefill = [False]

    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()

    def acquire_runner(**kw):
        if kw["role"] == "prefill" and fail_prefill[0]:
            raise RuntimeError("prefill runner init failed")
        key = (kw["group"], kw.get("control_group"), "cuda:0", kw["role"], kw["inter"])
        return (lambda *a, **k: a[0]), key, True

    FakeProvider.acquire_megamoe_runner = staticmethod(acquire_runner)
    FakeProvider.close_megamoe_runners = staticmethod(
        lambda *, group=None, role=None, key=None, collective=True: events.append(
            ("close", group, role, key is not None, collective)
        )
    )
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )

    # Case 1: 2nd runner (prefill) fails on first layer -> cleans up mutually created decode collectively
    ep1 = types.SimpleNamespace(
        device_group="ep_dev_1",
        cpu_group="ep_cpu_1",
        destroy=lambda: events.append(("destroy", "ep1")),
    )
    monkeypatch.setattr(vdist, "get_ep_group", lambda: ep1)
    fail_prefill[0] = True
    moe = _megamoe_config(ep_size=8, ep_rank=0)
    layer = _make_ct_layer()
    layer.expert_map = _linear_expert_map(64, 8, 0)
    m1 = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe, "layer.fail")
    m1.packed = SimpleNamespace(state="loaded")
    with pytest.raises(RuntimeError, match="prefill runner init failed"):
        m1.process_weights_after_loading(layer)
    assert events == [("close", "ep_dev_1", "decode", True, True)]
    # CT state must roll back to "loaded" so retry succeeds cleanly.
    assert m1.packed.state == "loaded"
    fail_prefill[0] = False
    events.clear()
    m1.process_weights_after_loading(layer)
    assert m1.packed.state == "ready"
    assert m1._megamoe_active is True

    # Case 2: Successful load binds ep.destroy -> closes MegaMoE workspace BEFORE ep.destroy
    events.clear()
    ep2 = types.SimpleNamespace(
        device_group="ep_dev_2",
        cpu_group="ep_cpu_2",
        destroy=lambda: events.append(("destroy", "ep2")),
    )
    monkeypatch.setattr(vdist, "get_ep_group", lambda: ep2)
    layer2 = _make_ct_layer()
    layer2.expert_map = _linear_expert_map(64, 8, 0)
    m2 = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe, "layer.ok")
    m2.process_weights_after_loading(layer2)
    ep2.destroy()
    assert events == [("close", "ep_dev_2", None, False, True), ("destroy", "ep2")]


def test_humming_megamoe_two_rank_stateful_phase2_rollback_no_deadlock(monkeypatch):
    """Simulate 2 ranks with stateful per-rank runner caches across single- and multi-layer failures."""
    import threading
    from contextlib import ExitStack
    import torch.distributed as dist
    import vllm.distributed as vdist

    def _run_two_ranks(
        fail_rank1_role: str,
        *,
        precommit_inter: int | None = None,
        second_inter: int = 64,
        retry_after_fail: bool = False,
    ):
        barrier = threading.Barrier(2, timeout=5.0)
        slot_lock = threading.Lock()
        gathered: list[str | None] = [None, None]
        local_rank = threading.local()
        caches = {0: {}, 1: {}}
        close_log = {0: [], 1: []}
        destroy_close_log = {0: [], 1: []}
        built_log = {0: [], 1: []}
        fail_enabled = [True]
        errors = {}
        destroying = [False]

        class FakePlan:
            def __init__(self, rank, inter, role):
                self.rank = rank
                self.inter = inter
                self.role = role

            def close(self, *, collective=True):
                entry = (self.inter, self.role, collective)
                close_log[self.rank].append(entry)
                if destroying[0]:
                    destroy_close_log[self.rank].append(entry)

        FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()

        def acquire_runner(**kw):
            r = local_rank.rank
            role = kw["role"]
            inter = kw["inter"]
            key = (kw["group"], kw.get("control_group"), "cuda:0", role, inter, kw["capacity"])
            if key in caches[r]:
                return (lambda *a, **k: a[0]), key, False
            built_log[r].append((inter, role))
            if (
                fail_enabled[0]
                and r == 1
                and inter == second_inter
                and role == fail_rank1_role
            ):
                raise RuntimeError(f"rank1 inter={inter} {role} failed")
            caches[r][key] = FakePlan(r, inter, role)
            return (lambda *a, **k: a[0]), key, True

        def close_runners(*, group=None, role=None, key=None, collective=True):
            r = local_rank.rank
            if key is not None:
                plan = caches[r].pop(key, None)
                to_close = [plan] if plan is not None else []
            else:
                keys = [
                    k for k in list(caches[r].keys())
                    if (group is None or k[0] == group) and (role is None or k[3] == role)
                ]
                to_close = [caches[r].pop(k) for k in keys]
            with ExitStack() as stack:
                for plan in to_close:
                    stack.callback(plan.close, collective=bool(collective))

        FakeProvider.acquire_megamoe_runner = staticmethod(acquire_runner)
        FakeProvider.close_megamoe_runners = staticmethod(close_runners)
        monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
        monkeypatch.setattr(
            mod,
            "_adapter_module",
            lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
        )
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)

        def fake_all_gather(out_list, obj, group=None):
            r = local_rank.rank
            with slot_lock:
                gathered[r] = obj
            barrier.wait()
            for i in range(2):
                out_list[i] = gathered[i]
            barrier.wait()

        monkeypatch.setattr(dist, "all_gather_object", fake_all_gather)
        eps = {
            0: types.SimpleNamespace(device_group="ep_2r", cpu_group="cpu_2r", destroy=lambda: None),
            1: types.SimpleNamespace(device_group="ep_2r", cpu_group="cpu_2r", destroy=lambda: None),
        }
        monkeypatch.setattr(vdist, "get_ep_group", lambda: eps[local_rank.rank])

        def worker(rank: int):
            local_rank.rank = rank
            if precommit_inter is not None:
                moe0 = _megamoe_config(
                    ep_size=2, ep_rank=rank, intermediate_size_per_partition=precommit_inter
                )
                l0 = _make_ct_layer(local_experts=32, inter=precommit_inter)
                l0.expert_map = _linear_expert_map(64, 2, rank)
                m0 = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe0, f"layer0.r{rank}")
                m0.process_weights_after_loading(l0)
            moe1 = _megamoe_config(
                ep_size=2, ep_rank=rank, intermediate_size_per_partition=second_inter
            )
            l1 = _make_ct_layer(local_experts=32, inter=second_inter)
            l1.expert_map = _linear_expert_map(64, 2, rank)
            m1 = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe1, f"layer1.r{rank}")
            try:
                m1.process_weights_after_loading(l1)
            except BaseException as exc:
                errors[rank] = exc
            barrier.wait()
            if retry_after_fail:
                fail_enabled[0] = False
                barrier.wait()
                m1.process_weights_after_loading(l1)
                barrier.wait()
            destroying[0] = True
            eps[rank].destroy()

        threads = [threading.Thread(target=worker, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive(), f"deadlock on fail_rank1_role={fail_rank1_role}"
        return built_log, close_log, destroy_close_log, caches, errors

    # Scenario A (first layer): Rank 1 fails decode -> Rank 0 closes decode locally (collective=False).
    built_a, close_a, dclose_a, caches_a, errs_a = _run_two_ranks("decode")
    assert built_a == {0: [(64, "decode")], 1: [(64, "decode")]}
    assert close_a == {0: [(64, "decode", False)], 1: []}
    assert dclose_a == {0: [], 1: []}
    assert caches_a == {0: {}, 1: {}}
    assert isinstance(errs_a[0], RuntimeError) and "peer EP rank" in str(errs_a[0])
    assert isinstance(errs_a[1], RuntimeError) and "decode failed" in str(errs_a[1])

    # Scenario B (first layer): Both succeed decode, Rank 1 fails prefill -> Rank 0 closes prefill locally,
    # then BOTH ranks symmetrically close decode (collective=True).
    built_b, close_b, dclose_b, caches_b, errs_b = _run_two_ranks("prefill")
    assert built_b == {0: [(64, "decode"), (64, "prefill")], 1: [(64, "decode"), (64, "prefill")]}
    assert close_b == {
        0: [(64, "prefill", False), (64, "decode", True)],
        1: [(64, "decode", True)],
    }
    assert dclose_b == {0: [], 1: []}
    assert caches_b == {0: {}, 1: {}}

    # Scenario C (multi-layer distinct inter=64 -> inter=128): Layer 0 succeeds on both ranks,
    # Layer 1 fails decode on Rank 1 -> ONLY 128/decode closed locally on Rank 0; Layer 0's
    # 64/decode + 64/prefill stay intact and ep_group.destroy() runs IDENTICAL collective closes!
    built_c, close_c, dclose_c, caches_c, errs_c = _run_two_ranks(
        "decode", precommit_inter=64, second_inter=128
    )
    assert built_c[0] == [(64, "decode"), (64, "prefill"), (128, "decode")]
    assert built_c[1] == [(64, "decode"), (64, "prefill"), (128, "decode")]
    assert dclose_c[0] == dclose_c[1] == [(64, "prefill", True), (64, "decode", True)]
    assert close_c[0][0] == (128, "decode", False)
    assert caches_c == {0: {}, 1: {}}

    # Scenario D (multi-layer distinct inter=64 -> inter=128): Layer 0 succeeds, Layer 1
    # succeeds decode on both ranks, fails prefill on Rank 1 -> Rank 0 closes 128/prefill locally,
    # BOTH ranks collectively close ONLY 128/decode (keeping 64/* untouched), then destroy matches!
    built_d, close_d, dclose_d, caches_d, errs_d = _run_two_ranks(
        "prefill", precommit_inter=64, second_inter=128
    )
    assert close_d[0][:2] == [(128, "prefill", False), (128, "decode", True)]
    assert close_d[1][:1] == [(128, "decode", True)]
    assert dclose_d[0] == dclose_d[1] == [(64, "prefill", True), (64, "decode", True)]
    assert caches_d == {0: {}, 1: {}}

    # Scenario E (multi-layer retry after failure + same-key reuse): Layer 1 recovers on retry
    # and ep_group.destroy() closes all 4 runners in identical reverse order on both ranks.
    built_e, _, dclose_e, caches_e, _ = _run_two_ranks(
        "prefill", precommit_inter=64, second_inter=128, retry_after_fail=True
    )
    assert dclose_e[0] == dclose_e[1] == [
        (128, "prefill", True), (128, "decode", True),
        (64, "prefill", True), (64, "decode", True),
    ]
    assert caches_e == {0: {}, 1: {}}

    # Scenario F (multi-layer same cache key): Layer 0 (inter=64) and Layer 1 (inter=64)
    # reuse cached runners without creating duplicates (created=False on Layer 1).
    built_f, _, dclose_f, caches_f, errs_f = _run_two_ranks(
        "", precommit_inter=64, second_inter=64
    )
    assert errs_f == {}
    assert built_f == {0: [(64, "decode"), (64, "prefill")], 1: [(64, "decode"), (64, "prefill")]}
    assert dclose_f[0] == dclose_f[1] == [(64, "prefill", True), (64, "decode", True)]
    assert caches_f == {0: {}, 1: {}}


def test_humming_w4a8_scheme_validation_and_shared_experts_contract(monkeypatch):
    import vllm.distributed as vdist
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

    fake_caps = SimpleNamespace(use_local_humming=lambda arch, backend: True)
    fake_provider = SimpleNamespace(check_available=lambda arch, weight_kind=None: (True, None))
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: fake_caps if name == "bridges.vllm_capabilities" else fake_provider,
    )
    moe = _fake_moe("humming")

    # Plain symmetric channel INT4 / token INT8 scheme is accepted.
    assert mod.supports_humming_w4a8_moe(_channel_w4a8_scheme(), moe) is True

    # actorder, output_activations, asymmetric weights, non-channel strategy, wrong format rejected.
    bad_actorder = _channel_w4a8_scheme()
    bad_actorder["weights"].actorder = "group"
    assert mod.supports_humming_w4a8_moe(bad_actorder, moe) is False

    bad_out_act = _channel_w4a8_scheme()
    bad_out_act["output_activations"] = SimpleNamespace(num_bits=8, type="int")
    assert mod.supports_humming_w4a8_moe(bad_out_act, moe) is False

    bad_asym = _channel_w4a8_scheme()
    bad_asym["weights"].symmetric = False
    assert mod.supports_humming_w4a8_moe(bad_asym, moe) is False

    bad_strat = _channel_w4a8_scheme()
    bad_strat["weights"].strategy = "group"
    assert mod.supports_humming_w4a8_moe(bad_strat, moe) is False

    bad_fmt = _channel_w4a8_scheme()
    bad_fmt["format"] = "int-quantized"
    assert mod.supports_humming_w4a8_moe(bad_fmt, moe) is False

    # MegaMoE apply(): rejects raw callable / overlapping SharedExperts, accepts Core non-overlapping SharedExperts.
    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else fake_caps,
    )
    monkeypatch.setattr(
        vdist,
        "get_ep_group",
        lambda: types.SimpleNamespace(device_group="ep_se", cpu_group="cpu_se"),
    )
    moe_ep = _megamoe_config(ep_size=8, ep_rank=0)
    layer = _make_ct_layer()
    layer.expert_map = _linear_expert_map(64, 8, 0)
    method = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe_ep, "layer.se")
    method.process_weights_after_loading(layer)
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    ids = torch.zeros((2, 6), dtype=torch.int32)
    wts = torch.ones((2, 6), dtype=torch.float32)

    with pytest.raises(ValueError, match="shared_experts"):
        method.apply(layer, x, wts, ids, shared_experts=lambda t: t)

    se_overlap = object.__new__(SharedExperts)
    se_overlap._mk_can_overlap_shared_experts = lambda: True
    with pytest.raises(ValueError, match="shared_experts"):
        method.apply(layer, x, wts, ids, shared_experts=se_overlap)

    se_external = object.__new__(SharedExperts)
    se_external._mk_can_overlap_shared_experts = lambda: False
    out = method.apply(layer, x, wts, ids, shared_experts=se_external)
    assert out.shape == x.shape


def test_humming_megamoe_two_phase_pack_sync_and_group_close_isolation(monkeypatch):
    import torch.distributed as dist
    import vllm.distributed as vdist

    FakeProvider, _, _, _, _ = _make_fake_megamoe_provider()
    built = []
    closed = []

    def acquire_runner(**kw):
        built.append((kw["group"], kw["role"]))
        key = (kw["group"], kw.get("control_group"), "cuda:0", kw["role"], kw["inter"])
        return (lambda *a, **k: a[0]), key, True

    def close_runners(*, group=None, role=None, key=None, collective=True):
        closed.append((group, role, key is not None, collective))
        if group == "group_A":
            raise TypeError("internal handle close failure in A")

    FakeProvider.acquire_megamoe_runner = staticmethod(acquire_runner)
    FakeProvider.close_megamoe_runners = staticmethod(close_runners)
    monkeypatch.setattr(mod, "_device_architecture", lambda: "gfx938")
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: FakeProvider if name == "kernels.humming_dtk" else None,
    )

    # 1. Two-phase pack sync: rank 1 fails local pack -> rank 0 sees peer error via
    #    all_gather_object, NEITHER rank creates runners or issues unilateral collective close.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 8)

    def fake_all_gather_pack_fail(out_list, obj, group=None):
        for i in range(len(out_list)):
            out_list[i] = None
        out_list[0] = obj
        out_list[1] = "RuntimeError: rank1 local pack failed"

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_pack_fail)
    ep = types.SimpleNamespace(device_group="ep_dev_sync", cpu_group="ep_cpu_sync", destroy=lambda: None)
    monkeypatch.setattr(vdist, "get_ep_group", lambda: ep)

    moe = _megamoe_config(ep_size=8, ep_rank=0)
    layer = _make_ct_layer()
    layer.expert_map = _linear_expert_map(64, 8, 0)
    method = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe, "layer.sync")
    method.packed = None
    with pytest.raises(RuntimeError, match="peer EP rank"):
        method.process_weights_after_loading(layer)
    assert built == []
    assert closed == []

    # 2. Phase-2b prefill sync: rank 0 succeeds building prefill, rank 1 fails prefill ->
    #    rank 0 closes prefill non-collectively, then closes decode collectively.
    call_idx = [0]

    def fake_all_gather_runner_fail(out_list, obj, group=None):
        call_idx[0] += 1
        for i in range(len(out_list)):
            out_list[i] = None
        out_list[0] = obj
        if call_idx[0] == 3:
            out_list[1] = "RuntimeError: rank1 prefill runner build failed"

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_runner_fail)
    ep2 = types.SimpleNamespace(device_group="ep_dev_sync2", cpu_group="ep_cpu_sync2", destroy=lambda: None)
    monkeypatch.setattr(vdist, "get_ep_group", lambda: ep2)
    layer2 = _make_ct_layer()
    layer2.expert_map = _linear_expert_map(64, 8, 0)
    method2 = mod.HcuHummingChannelW4A8MoEMethod(None, None, moe, "layer.sync2")
    method2.packed = None
    with pytest.raises(RuntimeError, match="peer EP rank"):
        method2.process_weights_after_loading(layer2)
    assert built == [("ep_dev_sync2", "decode"), ("ep_dev_sync2", "prefill")]
    assert closed == [
        ("ep_dev_sync2", "prefill", True, False),
        ("ep_dev_sync2", "decode", True, True),
    ]

    # 3. Internal TypeError during group_A close propagates without falling back to global close
    #    (so unrelated group_B is NOT closed).
    closed.clear()
    with pytest.raises(TypeError, match="internal handle close failure in A"):
        mod.HcuHummingChannelW4A8MoEMethod.close_megamoe(group="group_A")
    assert closed == [("group_A", None, False, True)]

    # 4. Incompatible provider (missing role/key, None, or absent close_megamoe_runners /
    #    acquire_megamoe_runner) MUST be rejected by supports_humming_megamoe() and fail
    #    closed with RuntimeError in close_megamoe() without AttributeError/TypeError.
    partial_calls = []
    FakeProvider.close_megamoe_runners = staticmethod(
        lambda *, group=None, collective=True: partial_calls.append((group, collective))
    )
    assert mod.supports_humming_megamoe(moe, layer) is False
    with pytest.raises(RuntimeError, match="requested cleanup scope"):
        mod.HcuHummingChannelW4A8MoEMethod.close_megamoe(
            group="ep_dev_sync2", role="prefill", collective=False
        )
    assert partial_calls == []

    # Provider lacking `key` kwarg rejected by supports_humming_megamoe() and key-scoped close.
    FakeProvider.close_megamoe_runners = staticmethod(
        lambda *, group=None, role=None, collective=True: partial_calls.append((group, role))
    )
    assert mod.supports_humming_megamoe(moe, layer) is False
    with pytest.raises(RuntimeError, match="requested cleanup scope"):
        mod.HcuHummingChannelW4A8MoEMethod.close_megamoe(
            group="ep_dev_sync2", role="prefill", key=("k",), collective=False
        )
    assert partial_calls == []

    # close_megamoe_runners = None -> rejected cleanly (no TypeError).
    FakeProvider.close_megamoe_runners = None
    assert mod.supports_humming_megamoe(moe, layer) is False
    with pytest.raises(RuntimeError, match="missing callable close_megamoe_runners"):
        mod.HcuHummingChannelW4A8MoEMethod.close_megamoe(group="ep_dev_sync2")

    # Missing attribute altogether -> rejected cleanly (no AttributeError).
    bare_provider = types.SimpleNamespace(
        megamoe_available=lambda arch=None: True,
        pack_megamoe_w4a8=FakeProvider.pack_megamoe_w4a8,
        acquire_megamoe_runner=FakeProvider.acquire_megamoe_runner,
    )
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: bare_provider if name == "kernels.humming_dtk" else None,
    )
    assert mod.supports_humming_megamoe(moe, layer) is False
    with pytest.raises(RuntimeError, match="missing callable close_megamoe_runners"):
        mod.HcuHummingChannelW4A8MoEMethod.close_megamoe(group="ep_dev_sync2")

    # Missing acquire_megamoe_runner -> rejected cleanly.
    no_acq_provider = types.SimpleNamespace(
        megamoe_available=lambda arch=None: True,
        pack_megamoe_w4a8=FakeProvider.pack_megamoe_w4a8,
        close_megamoe_runners=lambda *, group=None, role=None, key=None, collective=True: None,
    )
    monkeypatch.setattr(
        mod,
        "_adapter_module",
        lambda name: no_acq_provider if name == "kernels.humming_dtk" else None,
    )
    assert mod.supports_humming_megamoe(moe, layer) is False
