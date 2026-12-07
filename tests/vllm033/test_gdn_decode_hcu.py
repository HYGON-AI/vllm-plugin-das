# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts, HCU numerics, and changed-input Graph tests for GDN decode."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

PLUGIN_SOURCE_ROOT = (
    Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
)
sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))

from hcu_vllm_das import environment, gdn_backend, gdn_decode


@pytest.fixture(autouse=True)
def reset_gdn_decode_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_installing", False)
    monkeypatch.setattr(gdn_decode, "_failure", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)


class _FakeTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data, *, fake_cuda=True):
        return torch.Tensor._make_subclass(cls, data)

    def __init__(self, data, *, fake_cuda=True):
        self._fake_cuda = fake_cuda

    @property
    def is_cuda(self):
        return self._fake_cuda


def _make_fake_core(calls: list[tuple[str, dict]]):
    def orig_sigmoid(
        A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None,
        initial_state=None, inplace_final_state=True, cu_seqlens=None,
        ssm_state_indices=None, num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=False, is_kda=False,
    ):
        calls.append(("triton_sigmoid", {"indices": ssm_state_indices}))
        return ("triton_out", initial_state)

    def orig_recurrent(
        mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out,
        ssm_state_indices, use_qk_l2norm_in_kernel=False,
    ):
        calls.append(("triton_recurrent", {"indices": ssm_state_indices}))
        return (out, initial_state)

    qwen = SimpleNamespace(
        fused_sigmoid_gating_delta_rule_update=orig_sigmoid,
        fused_recurrent_gated_delta_rule_packed_decode=orig_recurrent,
    )
    modules = {
        gdn_decode._TARGET_MODULE: qwen,
        "vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating": SimpleNamespace(
            fused_sigmoid_gating_delta_rule_update=orig_sigmoid
        ),
        "vllm.third_party.flash_linear_attention.ops.fused_recurrent": SimpleNamespace(
            fused_recurrent_gated_delta_rule_packed_decode=orig_recurrent
        ),
    }
    return qwen, modules


def _make_fake_aiter(calls: list[tuple[str, dict]]):
    def sigmoid(
        A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None,
        initial_state=None, inplace_final_state=True, cu_seqlens=None,
        ssm_state_indices=None, num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=False, is_kda=False,
    ):
        calls.append(("aiter_sigmoid", {"indices": ssm_state_indices.tolist() if ssm_state_indices is not None else None}))
        return ("aiter_out", initial_state)

    def recurrent(
        mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out,
        ssm_state_indices, use_qk_l2norm_in_kernel=False, kernel_cfg=None,
    ):
        calls.append(("aiter_recurrent", {"indices": ssm_state_indices.tolist()}))
        return (out, initial_state)

    return SimpleNamespace(
        vllm_fused_sigmoid_gating_delta_rule_update=sigmoid,
        aiter_fused_recurrent_gated_delta_rule_packed_decode=recurrent,
    )


def _make_fake_boltops(calls: list[tuple[str, dict]]):
    def sigmoid(
        A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None,
        initial_state=None, inplace_final_state=True, cu_seqlens=None,
        ssm_state_indices=None, num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=False, is_kda=False, null_state_index=0,
        kernel_cfg=None,
    ):
        calls.append(("boltops_sigmoid", {"null_state_index": null_state_index}))
        return ("boltops_out", initial_state)

    def recurrent(
        mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out,
        ssm_state_indices, use_qk_l2norm_in_kernel=False, null_state_index=-1,
        kernel_cfg=None,
    ):
        calls.append(("boltops_recurrent", {"null_state_index": null_state_index}))
        return (out, initial_state)

    return SimpleNamespace(
        fused_sigmoid_gating_delta_rule_update=sigmoid,
        fused_recurrent_gated_delta_rule_packed_decode=recurrent,
    )


def _sigmoid_tensors(*, head_k_dim=128):
    return dict(
        A_log=_FakeTensor(torch.zeros(16, dtype=torch.float32)),
        a=_FakeTensor(torch.zeros((2, 16), dtype=torch.bfloat16)),
        b=_FakeTensor(torch.zeros((2, 16), dtype=torch.bfloat16)),
        dt_bias=_FakeTensor(torch.zeros(16, dtype=torch.bfloat16)),
        q=_FakeTensor(torch.zeros((1, 2, 8, head_k_dim), dtype=torch.bfloat16)),
        k=_FakeTensor(torch.zeros((1, 2, 8, head_k_dim), dtype=torch.bfloat16)),
        v=_FakeTensor(torch.zeros((1, 2, 16, 128), dtype=torch.bfloat16)),
        initial_state=_FakeTensor(torch.zeros((4, 16, 128, head_k_dim), dtype=torch.float32)),
        cu_seqlens=_FakeTensor(torch.tensor([0, 1, 2], dtype=torch.int32)),
        ssm_state_indices=_FakeTensor(torch.tensor([2, 0], dtype=torch.int32)),
    )


def _recurrent_tensors():
    return dict(
        mixed_qkv=_FakeTensor(torch.zeros((2, 4096), dtype=torch.bfloat16)),
        a=_FakeTensor(torch.zeros((2, 16), dtype=torch.bfloat16)),
        b=_FakeTensor(torch.zeros((2, 16), dtype=torch.bfloat16)),
        A_log=_FakeTensor(torch.zeros(16, dtype=torch.float32)),
        dt_bias=_FakeTensor(torch.zeros(16, dtype=torch.bfloat16)),
        scale=128 ** -0.5,
        initial_state=_FakeTensor(torch.zeros((4, 16, 128, 128), dtype=torch.float32)),
        out=_FakeTensor(torch.zeros((2, 16, 128), dtype=torch.bfloat16)),
        ssm_state_indices=_FakeTensor(torch.tensor([3, 0], dtype=torch.int32)),
    )


def test_default_routes_aiter_and_remaps_null_slot0_to_minus1() -> None:
    calls: list[tuple[str, dict]] = []
    qwen, core_mods = _make_fake_core(calls)
    assert gdn_decode.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    assert gdn_decode.check_owned()
    gdn_decode.check_health()

    sig_kwargs = _sigmoid_tensors()
    orig_indices = sig_kwargs["ssm_state_indices"].clone()
    qwen.fused_sigmoid_gating_delta_rule_update(**sig_kwargs)
    assert calls[-1] == ("aiter_sigmoid", {"indices": [2, -1]})
    # Caller tensor must not be mutated in place.
    assert sig_kwargs["ssm_state_indices"].tolist() == orig_indices.tolist()

    rec_kwargs = _recurrent_tensors()
    qwen.fused_recurrent_gated_delta_rule_packed_decode(**rec_kwargs)
    assert calls[-1] == ("aiter_recurrent", {"indices": [3, -1]})


def test_fallback_chain_aiter_missing_uses_boltops_with_null0_and_both_missing_uses_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []
    qwen, core_mods = _make_fake_core(calls)

    def missing_aiter(name):
        raise ModuleNotFoundError("no aiter", name="aiter")

    assert gdn_decode.install(
        importer=lambda name: core_mods[name],
        aiter_importer=missing_aiter,
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    qwen.fused_sigmoid_gating_delta_rule_update(**_sigmoid_tensors())
    assert calls[-1] == ("boltops_sigmoid", {"null_state_index": 0})
    qwen.fused_recurrent_gated_delta_rule_packed_decode(**_recurrent_tensors())
    assert calls[-1] == ("boltops_recurrent", {"null_state_index": 0})

    monkeypatch.setattr(gdn_decode, "_installed", None)
    calls2: list[tuple[str, dict]] = []
    qwen2, core_mods2 = _make_fake_core(calls2)

    def missing_boltops(name):
        raise ModuleNotFoundError("no boltops", name="boltops")

    assert gdn_decode.install(
        importer=lambda name: core_mods2[name],
        aiter_importer=missing_aiter,
        boltops_importer=missing_boltops,
    )
    qwen2.fused_sigmoid_gating_delta_rule_update(**_sigmoid_tensors())
    qwen2.fused_recurrent_gated_delta_rule_packed_decode(**_recurrent_tensors())
    assert [n for n, _ in calls2] == ["triton_sigmoid", "triton_recurrent"]


def test_aiter_input_mismatch_falls_back_to_boltops() -> None:
    calls: list[tuple[str, dict]] = []
    qwen, core_mods = _make_fake_core(calls)
    assert gdn_decode.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    qwen.fused_sigmoid_gating_delta_rule_update(**_sigmoid_tensors(head_k_dim=48))
    assert calls[-1] == ("boltops_sigmoid", {"null_state_index": 0})


def test_master_off_or_triton_skips_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert environment.gdn_decode_backend() == "triton"
    assert gdn_decode.install(importer=lambda _: (_ for _ in ()).throw(AssertionError())) is False

    # Explicit VLLM_HCU_GDN_DECODE_BACKEND=triton leaves Triton decode leaves
    # untouched, but clears Core's ROCm AITER single-token bypass flag if set.
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "triton")
    assert environment.gdn_decode_backend() == "triton"
    qwen, core_mods = _make_fake_core([])
    orig_sig = qwen.fused_sigmoid_gating_delta_rule_update
    orig_rec = qwen.fused_recurrent_gated_delta_rule_packed_decode
    qwen.GDN_AITER_TRITON_AVAILABLE = True
    assert gdn_decode.install(importer=lambda name: core_mods[name]) is True
    assert qwen.GDN_AITER_TRITON_AVAILABLE is False
    assert qwen.fused_sigmoid_gating_delta_rule_update is orig_sig
    assert qwen.fused_recurrent_gated_delta_rule_packed_decode is orig_rec
    assert gdn_decode.check_owned()
    gdn_decode.check_health()

    qwen.GDN_AITER_TRITON_AVAILABLE = True
    assert not gdn_decode.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_decode.check_health()


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_install_disables_core_rocm_aiter_single_token_bypass(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    qwen, core_mods = _make_fake_core([])
    qwen.GDN_AITER_TRITON_AVAILABLE = True
    assert gdn_decode.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    assert qwen.GDN_AITER_TRITON_AVAILABLE is False
    assert gdn_decode.check_owned()
    gdn_decode.check_health()

    qwen.GDN_AITER_TRITON_AVAILABLE = True
    assert not gdn_decode.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_decode.check_health()


def test_abi_drift_foreign_owner_and_health_drift() -> None:
    qwen, core_mods = _make_fake_core([])
    orig_sig = qwen.fused_sigmoid_gating_delta_rule_update
    bad_aiter = SimpleNamespace(
        vllm_fused_sigmoid_gating_delta_rule_update=lambda wrong: None,
        aiter_fused_recurrent_gated_delta_rule_packed_decode=None,
    )
    with pytest.raises(gdn_backend.GdnAbiError):
        gdn_decode.install(
            importer=lambda name: core_mods[name],
            aiter_importer=lambda _: bad_aiter,
            boltops_importer=lambda _: _make_fake_boltops([]),
        )
    assert qwen.fused_sigmoid_gating_delta_rule_update is orig_sig

    qwen.fused_sigmoid_gating_delta_rule_update = lambda *a, **kw: None
    with pytest.raises(gdn_backend.GdnAbiError, match="foreign owner"):
        gdn_decode.install(
            importer=lambda name: core_mods[name],
            aiter_importer=lambda _: _make_fake_aiter([]),
            boltops_importer=lambda _: _make_fake_boltops([]),
        )

    qwen2, core_mods2 = _make_fake_core([])
    assert gdn_decode.install(
        importer=lambda name: core_mods2[name],
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    qwen2.fused_sigmoid_gating_delta_rule_update = lambda *a, **kw: None
    assert not gdn_decode.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_decode.check_health()


def test_compile_factor_tracks_gdn_decode_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs = SimpleNamespace(environment_variables={}, compile_factors=dict)
    environment.register_compile_factors(envs)
    getter = envs.environment_variables["VLLM_HCU_DAS_GDN_DECODE_BACKEND"]

    def missing(name):
        raise ModuleNotFoundError(name=name)

    _, core1 = _make_fake_core([])
    assert gdn_decode.install(
        importer=lambda name: core1[name],
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    id_aiter_and_boltops = getter()
    assert "hcu-aiter:" in id_aiter_and_boltops
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", " HCU-AITER ")
    assert getter() == id_aiter_and_boltops
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND")

    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    _, core2 = _make_fake_core([])
    assert gdn_decode.install(
        importer=lambda name: core2[name],
        aiter_importer=missing,
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    id_boltops_fallback = getter()
    assert id_boltops_fallback != id_aiter_and_boltops
    assert "fused_sigmoid_gating_delta_rule_update=hcu-boltops:" in id_boltops_fallback

    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    _, core3 = _make_fake_core([])
    assert gdn_decode.install(
        importer=lambda name: core3[name],
        aiter_importer=missing,
        boltops_importer=missing,
    )
    id_triton_fallback = getter()
    assert id_triton_fallback not in (id_aiter_and_boltops, id_boltops_fallback)
    assert id_triton_fallback.endswith("fused_recurrent_gated_delta_rule_packed_decode=triton")

    # Source/implementation change for the same resolved provider changes identity.
    def alt_aiter():
        ns = _make_fake_aiter([])
        orig_sig = ns.vllm_fused_sigmoid_gating_delta_rule_update
        def sigmoid_v2(
            A_log, a, b, dt_bias, q, k, v, initial_state_source,
            initial_state_indices, cu_seqlens=None, scale=None,
            use_qk_l2norm_in_kernel=False, softplus_beta=1.0,
            softplus_threshold=20.0, is_kda=False,
        ):
            return ("aiter_sigmoid_v2", orig_sig)
        sigmoid_v2.__signature__ = inspect.signature(orig_sig)
        ns.vllm_fused_sigmoid_gating_delta_rule_update = sigmoid_v2
        return ns

    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    _, core4 = _make_fake_core([])
    assert gdn_decode.install(
        importer=lambda name: core4[name],
        aiter_importer=lambda _: alt_aiter(),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    assert getter() != id_aiter_and_boltops

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert getter() == id_triton_fallback


def test_recursive_install_fails_without_deadlock() -> None:
    def reentrant_importer(name: str):
        gdn_decode.install(importer=reentrant_importer)
        raise AssertionError("unreachable")

    with pytest.raises(RuntimeError, match="recursive HCU GDN decode activation"):
        gdn_decode.install(importer=reentrant_importer)
    with pytest.raises(RuntimeError, match="recursive HCU GDN decode activation"):
        gdn_decode.check_health()


@pytest.mark.hcu
@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_decode_mtp3_numerics_null_slot_and_changed_input_graph(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen_mod

    device = torch.device("cuda")
    torch.manual_seed(123)
    # Qwen3.5-35B-A3B TP2 geometry: K_heads=8, V_heads=16, D=128
    # MTP3: 4 tokens per sequence, batch=3 with row 2 being a NULL_BLOCK_ID=0 padding row.
    batch = 3
    q_len = 4
    total_tokens = batch * q_len
    num_slots = 16

    A_log = torch.randn((16,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((16,), dtype=torch.bfloat16, device=device) * 0.1
    a = torch.randn((total_tokens, 16), dtype=torch.bfloat16, device=device) * 0.2
    b = torch.randn((total_tokens, 16), dtype=torch.bfloat16, device=device) * 0.2
    q = torch.randn((1, total_tokens, 8, 128), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((1, total_tokens, 8, 128), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((1, total_tokens, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    cu_seqlens = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=device)
    # 2D state indices [batch, q_len]: seq 0 -> [1,2,3,4], seq 1 -> [5,6,7,8], seq 2 -> NULL [0,0,0,0]
    state_indices = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [0, 0, 0, 0]], dtype=torch.int32, device=device
    )
    num_accepted = torch.tensor([2, 3, 1], dtype=torch.int32, device=device)

    base_state = torch.randn((num_slots, 16, 128, 128), dtype=torch.float32, device=device) * 0.1
    # Place distinct canary in reserved NULL_BLOCK_ID=0 slot.
    canary = torch.full((16, 128, 128), 3.75, dtype=torch.float32, device=device)
    base_state[0].copy_(canary)

    orig_sigmoid = qwen_mod.fused_sigmoid_gating_delta_rule_update
    orig_recurrent = qwen_mod.fused_recurrent_gated_delta_rule_packed_decode

    ref_state = base_state.clone()
    ref_out, _ = orig_sigmoid(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=ref_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
        num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    try:
        assert gdn_decode.install()
        # 1. Eager parity check
        cand_state = base_state.clone()
        cand_out, _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=cand_state, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        # Reserved slot 0 MUST remain untouched!
        torch.testing.assert_close(cand_state[0], canary, atol=0.0, rtol=0.0)
        # Active sequences (tokens 0..7) & active state slots 1..8 must match official Triton.
        assert cand_out[:, :8].abs().max().item() > 0.01
        torch.testing.assert_close(cand_out[:, :8], ref_out[:, :8], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cand_state[1:9], ref_state[1:9], atol=2e-2, rtol=2e-2)

        # 2. CUDA/HIP Graph capture + changed-input replay
        g_q = q.clone()
        g_k = k.clone()
        g_v = v.clone()
        g_state = base_state.clone()
        # Warmup before capture
        _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=g_q, k=g_k, v=g_v,
            initial_state=g_state, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()
        g_state.copy_(base_state)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out, _ = qwen_mod.fused_sigmoid_gating_delta_rule_update(
                A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=g_q, k=g_k, v=g_v,
                initial_state=g_state, inplace_final_state=True,
                cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
                num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
            )
        # Replay with completely different inputs!
        new_q = torch.randn_like(q) * 0.25
        new_k = torch.randn_like(k) * 0.25
        new_v = torch.randn_like(v) * 0.25
        g_q.copy_(new_q)
        g_k.copy_(new_k)
        g_v.copy_(new_v)
        g_state.copy_(base_state)
        graph.replay()
        torch.cuda.synchronize()

        ref_state2 = base_state.clone()
        ref_out2, _ = orig_sigmoid(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=new_q, k=new_k, v=new_v,
            initial_state=ref_state2, inplace_final_state=True,
            cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
            num_accepted_tokens=num_accepted, use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(g_state[0], canary, atol=0.0, rtol=0.0)
        torch.testing.assert_close(g_out[:, :8], ref_out2[:, :8], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(g_state[1:9], ref_state2[1:9], atol=2e-2, rtol=2e-2)
    finally:
        qwen_mod.fused_sigmoid_gating_delta_rule_update = orig_sigmoid
        qwen_mod.fused_recurrent_gated_delta_rule_packed_decode = orig_recurrent
        gdn_decode._installed = None
