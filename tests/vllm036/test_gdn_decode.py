# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for GDN decode routing."""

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
    monkeypatch.delenv("VLLM_GDN_DECODE_KERNEL", raising=False)


class _FakeTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data, *, fake_cuda=True):
        return torch.Tensor._make_subclass(cls, data)

    def __init__(self, data, *, fake_cuda=True):
        self._fake_cuda = fake_cuda

    @property
    def is_cuda(self):
        return self._fake_cuda


def _make_fake_core(calls: list[tuple[str, dict]], *, registry=None):
    registry = {} if registry is None else registry

    class QwenGatedDeltaNetAttention:
        def __init__(self, config, vllm_config, prefix="", gqa_interleaved_layout=False,
                     reduce_results=True, overlap_ba_proj=False, fused_gdn_gated_rms_norm=None,
                     norm_eps=None, a_log_dtype=torch.float32):
            self.enable_fused_gdn_spec_decode = True

        def _can_use_fused_gdn_mtp_decode(self, attn_metadata):
            return True

        @classmethod
        def register_oot(cls, candidate):
            assert cls.__name__ not in registry
            registry[cls.__name__] = candidate
            return candidate

    def orig_sigmoid(
        A_log, a, b, dt_bias, q, k, v, beta=1.0, threshold=20.0, scale=None,
        initial_state=None, inplace_final_state=True, cu_seqlens=None,
        ssm_state_indices=None, num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=False, is_kda=False, beta_scale=1.0,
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
        QwenGatedDeltaNetAttention=QwenGatedDeltaNetAttention,
        fused_sigmoid_gating_delta_rule_update=orig_sigmoid,
        fused_recurrent_gated_delta_rule_packed_decode=orig_recurrent,
    )
    modules = {
        gdn_decode._CUSTOM_OP_MODULE: SimpleNamespace(op_registry_oot=registry,
            op_registry={"qwen_gated_delta_net_attention": QwenGatedDeltaNetAttention}),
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
        out=_FakeTensor(torch.zeros((2, 1, 16, 128), dtype=torch.bfloat16)),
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

    qwen.fused_sigmoid_gating_delta_rule_update(**sig_kwargs, beta_scale=2.0)
    assert calls[-1][0] == "triton_sigmoid"
    assert calls[-1][1]["indices"] is sig_kwargs["ssm_state_indices"]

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


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_packed_decode_requires_dense_heads_but_allows_padded_slots(monkeypatch, backend):
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    calls = []
    qwen, modules = _make_fake_core(calls)
    assert gdn_decode.install(
        importer=modules.__getitem__, aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    packed = qwen.fused_recurrent_gated_delta_rule_packed_decode
    inputs = _recurrent_tensors()
    storage = torch.empty((4, 32, 128, 128), dtype=torch.float32)
    inputs["initial_state"] = _FakeTensor(storage[:, ::2])
    with pytest.raises(ValueError, match="dense initial_state"):
        packed(**inputs)
    inputs["initial_state"] = _FakeTensor(storage[:, :16])
    output = inputs["out"]
    inputs["out"] = _FakeTensor(torch.empty((2, 1, 16, 256))[:, :, :, ::2])
    with pytest.raises(ValueError, match="contiguous output"):
        packed(**inputs)
    assert not calls
    inputs["out"] = output
    packed(**inputs)
    assert calls[-1][0] == backend.removeprefix("hcu-") + "_recurrent"


@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
@pytest.mark.parametrize("field,shape,step", [
    ("ssm_state_indices", (1,), 1), ("ssm_state_indices", (2, 1), 1),
    ("out", (2, 16, 128), 1), ("out", (2, 1, 8, 128), 1),
    ("a", (2, 32), 2), ("b", (2, 32), 2), ("a", (1, 16), 1),
    ("b", (2, 1, 16), 1), ("A_log", (32,), 2), ("dt_bias", (15,), 1),
    ("mixed_qkv", (2, 8192), 2), ("mixed_qkv", (2, 4095), 1),
    ("mixed_qkv", (2, 2816), 1),
])
def test_packed_decode_rejects_invalid_inputs_before_any_kernel(
    monkeypatch, backend, field, shape, step,
):
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    calls = []
    qwen, modules = _make_fake_core(calls)
    assert gdn_decode.install(
        importer=modules.__getitem__, aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    inputs = _recurrent_tensors()
    inputs[field] = _FakeTensor(torch.zeros(shape, dtype=inputs[field].dtype)[..., ::step])
    with pytest.raises(ValueError):
        qwen.fused_recurrent_gated_delta_rule_packed_decode(**inputs)
    assert not calls


@pytest.mark.parametrize("vendor", [None, "hcu-aiter", "hcu-boltops"])
def test_upstream_triton_preserves_core_decode(monkeypatch, vendor):
    if vendor:
        monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", vendor)
    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "cuda")
    assert environment.gdn_decode_backend() == (vendor or "hcu-aiter")
    vendor_key = environment.gdn_model_routing_compile_identity()
    prefill = environment.gdn_prefill_backend()

    monkeypatch.setenv("VLLM_GDN_DECODE_KERNEL", "TrItOn")
    assert gdn_backend.requested_backend("decode") == "triton"
    assert environment.gdn_prefill_backend() == prefill
    assert environment.gdn_model_routing_compile_identity() != vendor_key
    qwen, modules = _make_fake_core([])
    qwen.GDN_AITER_TRITON_AVAILABLE = True
    original = qwen.fused_recurrent_gated_delta_rule_packed_decode
    assert gdn_decode.install(importer=modules.__getitem__)
    assert not qwen.GDN_AITER_TRITON_AVAILABLE
    assert qwen.fused_recurrent_gated_delta_rule_packed_decode is original
    upstream_key = gdn_decode.compile_identity()
    monkeypatch.delenv("VLLM_GDN_DECODE_KERNEL")
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "triton")
    assert gdn_decode.compile_identity() == upstream_key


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


@pytest.mark.parametrize("bad", ["foreign_slot", "constructor_abi", "predicate_abi"])
def test_model_oot_preflight_rejects_drift_before_any_publication(monkeypatch, bad):
    qwen, modules = _make_fake_core([])
    qwen.GDN_AITER_TRITON_AVAILABLE = True
    registry = modules[gdn_decode._CUSTOM_OP_MODULE].op_registry_oot
    if bad == "foreign_slot":
        registry[gdn_decode._ATTENTION_CLASS] = object()
    elif bad == "constructor_abi":
        monkeypatch.setattr(qwen.QwenGatedDeltaNetAttention, "__init__", lambda wrong: None)
    else:
        monkeypatch.setattr(qwen.QwenGatedDeltaNetAttention, "_can_use_fused_gdn_mtp_decode", lambda wrong: False)
    original_registry = dict(registry)
    originals = [getattr(qwen, name) for name in gdn_decode._DECODE_OPS]
    with pytest.raises(gdn_backend.GdnAbiError):
        gdn_decode.install(importer=modules.__getitem__,
            aiter_importer=lambda _: _make_fake_aiter([]),
            boltops_importer=lambda _: _make_fake_boltops([]))
    assert registry == original_registry
    assert qwen.GDN_AITER_TRITON_AVAILABLE is True
    assert all(getattr(qwen, name) is original
               for name, original in zip(gdn_decode._DECODE_OPS, originals))


@pytest.mark.parametrize("owner", ["oot_registry", "core_registry", "core_alias"])
def test_model_oot_health_detects_replaced_owner(owner):
    qwen, modules = _make_fake_core([])
    assert gdn_decode.install(importer=modules.__getitem__,
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]))
    registry = modules[gdn_decode._CUSTOM_OP_MODULE].op_registry_oot
    if owner == "oot_registry":
        registry[gdn_decode._ATTENTION_CLASS] = object()
    elif owner == "core_registry":
        modules[gdn_decode._CUSTOM_OP_MODULE].op_registry.clear()
    else:
        qwen.QwenGatedDeltaNetAttention = object()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_decode.check_health()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_decode.install()


@pytest.mark.parametrize("requested", [None, "hcu-aiter", " HCU-AITER ", "hcu-boltops"])
def test_missing_vendors_keep_model_cache_identity_distinct(monkeypatch, requested):
    """Equal fallback leaves must not hide different model fusion policies."""
    if requested is not None:
        monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", requested)

    def missing(name):
        raise ModuleNotFoundError(name=name)

    _, modules = _make_fake_core([])
    assert gdn_decode.install(importer=modules.__getitem__,
                              aiter_importer=missing, boltops_importer=missing)
    registry = modules[gdn_decode._CUSTOM_OP_MODULE].op_registry_oot
    model = registry[gdn_decode._ATTENTION_CLASS](None, None)
    envs = SimpleNamespace(environment_variables={}, compile_factors=dict)
    environment.register_compile_factors(envs)
    decode = envs.environment_variables["VLLM_HCU_DAS_GDN_DECODE_BACKEND"]
    routing = envs.environment_variables["VLLM_HCU_DAS_GDN_MODEL_ROUTING"]
    fallback_leaf, fallback_model = decode(), routing()
    assert not model.enable_fused_gdn_spec_decode

    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", " TRITON ")
    assert model.enable_fused_gdn_spec_decode
    assert decode() == fallback_leaf
    assert routing() != fallback_model
    core_model = routing()

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", " off ")
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-aiter")
    assert model.enable_fused_gdn_spec_decode
    assert decode() == fallback_leaf
    assert routing() == core_model
