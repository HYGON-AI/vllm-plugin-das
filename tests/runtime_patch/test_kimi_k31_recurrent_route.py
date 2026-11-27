# SPDX-License-Identifier: Apache-2.0
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import _kimi_k3_recurrent as route


def providers(monkeypatch):
    calls = []

    def native(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound,
               initial_state, cu_seqlens, ssm_state_indices,
               num_accepted_tokens=None, out=None, fuse_gate=None):
        calls.append(("native", out))
        return out, initial_state

    def tuned(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound,
              initial_state, cu_seqlens, ssm_state_indices,
              num_accepted_tokens=None, out=None, fuse_gate=None,
              null_state_index=0):
        calls.append(("boltops", null_state_index, out))
        return out, initial_state

    target = ModuleType("vllm.models.kimi_k3.amd.kda")
    target.fused_recurrent_kda = native
    monkeypatch.setattr(route, "importlib", NS(
        import_module=lambda name: NS(fused_recurrent_kda=tuned)))
    return target, calls


def inputs():
    q = NS(is_cuda=True, dtype=torch.bfloat16, ndim=4, shape=(1, 128, 24, 128))
    return dict(q=q, k=q, v=q, raw_g=q, raw_beta=q, A_log=q, dt_bias=q,
                lower_bound=-5.0, initial_state=NS(dtype=torch.float32),
                cu_seqlens=torch.arange(17), ssm_state_indices=NS(ndim=2),
                num_accepted_tokens=q, out=q)


def test_default_selects_boltops(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    target, calls = providers(monkeypatch)
    assert route.install(target)
    target.fused_recurrent_kda(**inputs())
    assert calls[0][0:2] == ("boltops", 0)


def test_explicit_native_keeps_original(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", "native")
    target, _ = providers(monkeypatch)
    original = target.fused_recurrent_kda
    assert route.install(target) is False
    assert target.fused_recurrent_kda is original


def test_master_off_keeps_native_without_loading_provider(monkeypatch):
    monkeypatch.delenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    target, _ = providers(monkeypatch)
    monkeypatch.setattr(route, "importlib", NS(
        import_module=lambda name: pytest.fail("provider loaded")))
    assert route.install(target) is False


@pytest.mark.parametrize("change", [None, "cpu", "heads", "state_dtype", "no_out", "no_accept", "unfused_gate", "plain"])
def test_only_validated_decode_contract_routes(monkeypatch, change):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", "boltops")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    target, calls = providers(monkeypatch)
    assert route.install(target)
    assert not route.install(target)
    kw = inputs()
    if change == "cpu": kw["q"].is_cuda = False
    elif change == "heads": kw["q"].shape = (1, 128, 12, 128)
    elif change == "state_dtype": kw["initial_state"].dtype = torch.bfloat16
    elif change == "no_out": kw["out"] = None
    elif change == "no_accept": kw["num_accepted_tokens"] = None
    elif change == "unfused_gate": kw["fuse_gate"] = False
    elif change == "plain": kw["ssm_state_indices"].ndim = 1
    out, state = target.fused_recurrent_kda(**kw)
    assert out is kw["out"] and state is kw["initial_state"]
    assert calls[0][0] == ("boltops" if change is None else "native")
    if change is None: assert calls[0][1] == 0


def test_signature_drift_fails_before_replacing_target(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", "boltops")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    target, _ = providers(monkeypatch)
    original = target.fused_recurrent_kda
    monkeypatch.setattr(route, "importlib", NS(
        import_module=lambda name: NS(fused_recurrent_kda=lambda *args: None)))
    with pytest.raises(RuntimeError, match="signature"):
        route.install(target)
    assert target.fused_recurrent_kda is original


def test_master_switch_after_install_keeps_eager_native(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", "boltops")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    target, calls = providers(monkeypatch)
    assert route.install(target)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    target.fused_recurrent_kda(**inputs())
    assert calls[0][0] == "native"


def test_kda_adapter_installs_default_recurrent_provider(monkeypatch):
    from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_kda_reference_paths as patch

    monkeypatch.delenv("VLLM_HCU_K3_KDA_RECURRENT_BACKEND", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    target, calls = providers(monkeypatch)
    target.causal_conv1d_fn = target.causal_conv1d_update = lambda *a, **kw: None
    target.chunk_kda_with_fused_gate = lambda **kw: None
    target.KimiK3DeltaAttention = type("Attention", (), {"_forward": lambda *a, **kw: None})
    assert patch.apply_to_module(target)
    assert not patch.apply_to_module(target)
    target.fused_recurrent_kda(**inputs())
    assert calls[0][0:2] == ("boltops", 0)
