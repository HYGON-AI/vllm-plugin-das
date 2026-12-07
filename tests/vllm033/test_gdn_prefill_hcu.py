# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts and HCU numerical checks for GDN prefill FLA routing."""

from __future__ import annotations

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

from hcu_vllm_das import environment, gdn_backend, gdn_prefill


@pytest.fixture(autouse=True)
def reset_gdn_prefill_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_installing", False)
    monkeypatch.setattr(gdn_prefill, "_failure", None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_PREFILL_BACKEND", raising=False)


class _FakeCudaTensor:
    """Minimal tensor double for CPU contract tests without GPU hardware."""

    def __init__(self, shape, dtype=torch.bfloat16, *, is_cuda=True):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._copied = None

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def to(self, dtype):
        return _FakeCudaTensor(self.shape, dtype=dtype, is_cuda=self.is_cuda)

    def __getitem__(self, item):
        return self

    def view(self, *shape):
        return _FakeCudaTensor(shape, dtype=self.dtype, is_cuda=self.is_cuda)

    def copy_(self, other):
        self._copied = other
        return self


def _make_fake_core(calls: list[tuple[str, dict]]):
    def orig_fwd_h(
        k, w, u, g=None, gk=None, initial_state=None, output_final_state=False,
        chunk_size=64, save_new_value=True, cu_seqlens=None, chunk_indices=None,
        chunk_offsets=None, use_exp2=False,
    ):
        calls.append(("triton_fwd_h", {"k": k, "chunk_size": chunk_size}))
        return ("triton_h", "triton_v", "triton_final")

    def orig_chunk_o(
        q, k, v, h, g=None, scale=None, cu_seqlens=None, chunk_indices=None,
        chunk_size=64, core_attn_out=None,
    ):
        calls.append(("triton_chunk_o", {"q": q, "chunk_size": chunk_size}))
        return "triton_o"

    def orig_recompute(k, v, beta, g_cumsum, A, cu_seqlens, chunk_indices=None):
        calls.append(("triton_recompute", {"k": k}))
        return ("triton_w", "triton_u")

    chunk = SimpleNamespace(
        FLA_CHUNK_SIZE=64,
        chunk_gated_delta_rule_fwd_h=orig_fwd_h,
        chunk_fwd_o=orig_chunk_o,
        recompute_w_u_fwd=orig_recompute,
    )
    modules = {
        gdn_prefill._TARGET_MODULE: chunk,
        "vllm.third_party.flash_linear_attention.ops.chunk_delta_h": SimpleNamespace(
            chunk_gated_delta_rule_fwd_h=orig_fwd_h
        ),
        "vllm.third_party.flash_linear_attention.ops.chunk_o": SimpleNamespace(
            chunk_fwd_o=orig_chunk_o
        ),
        "vllm.third_party.flash_linear_attention.ops.wy_fast": SimpleNamespace(
            recompute_w_u_fwd=orig_recompute
        ),
    }
    return chunk, modules


def _make_fake_aiter(calls: list[tuple[str, dict]]):
    def fwd_h(
        k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None,
        output_final_state=True, chunk_size=64, save_new_value=True,
        cu_seqlens=None, chunk_indices=None, chunk_offsets=None, use_exp2=False,
        transpose_state_layout=True, kernel_cfg=None,
    ):
        calls.append(("aiter_fwd_h", {"chunk_offsets_dtype": getattr(chunk_offsets, "dtype", None)}))
        return ("aiter_h", "aiter_v", "aiter_final")

    def chunk_o(
        q, k, v, h, g=None, g_gamma=None, scale=None, cu_seqlens=None,
        chunk_size=64, chunk_indices=None, use_exp2=False,
        transpose_state_layout=True, kernel_cfg=None,
    ):
        calls.append(("aiter_chunk_o", {"scale": scale}))
        return _FakeCudaTensor(v.shape, dtype=v.dtype)

    return SimpleNamespace(
        chunk_gated_delta_rule_fwd_vllm_hip_blockdim64=fwd_h,
        chunk_fwd_o_vllm_hip_blockdim64=chunk_o,
    )


def _make_fake_boltops(calls: list[tuple[str, dict]], *, with_full_chunks: bool = True):
    def fwd_h(
        k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None,
        output_final_state=True, inplace_final_state=False, chunk_size=64,
        save_new_value=True, cu_seqlens=None, chunk_indices=None, use_exp2=False,
        transpose_state_layout=True, null_state_index=-1, kernel_cfg=None,
    ):
        calls.append(("boltops_fwd_h", {"null_state_index": null_state_index}))
        return ("boltops_h", "boltops_v", "boltops_final")

    if with_full_chunks:
        def chunk_o(
            q, k, v, h, g=None, g_gamma=None, scale=None, cu_seqlens=None,
            chunk_size=64, chunk_indices=None, use_exp2=False,
            transpose_state_layout=False, kernel_cfg=None, full_chunks=None,
        ):
            calls.append(("boltops_chunk_o", {"full_chunks": full_chunks}))
            return _FakeCudaTensor(v.shape, dtype=v.dtype)
    else:
        def chunk_o(
            q, k, v, h, g=None, g_gamma=None, scale=None, cu_seqlens=None,
            chunk_size=64, chunk_indices=None, use_exp2=False,
            transpose_state_layout=False, kernel_cfg=None,
        ):
            calls.append(("boltops_chunk_o", {"full_chunks": "legacy"}))
            return _FakeCudaTensor(v.shape, dtype=v.dtype)

    def recompute(k, v, beta, g_cumsum, A, cu_seqlens=None, chunk_indices=None):
        calls.append(("boltops_recompute", {}))
        return ("boltops_w", "boltops_u")

    return SimpleNamespace(
        chunk_gated_delta_rule_fwd_h=fwd_h,
        chunk_fwd_o=chunk_o,
        recompute_w_u_fwd=recompute,
    )


def test_default_routes_aiter_and_recompute_falls_back_to_boltops() -> None:
    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    aiter_mod = _make_fake_aiter(calls)
    boltops_mod = _make_fake_boltops(calls)

    assert gdn_prefill.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: aiter_mod,
        boltops_importer=lambda _: boltops_mod,
    )
    assert gdn_prefill.check_owned()
    gdn_prefill.check_health()

    t = _FakeCudaTensor((1, 64, 16, 128), torch.bfloat16)
    g = _FakeCudaTensor((1, 64, 16), torch.float32)
    s = _FakeCudaTensor((1, 16, 128, 128), torch.float32)
    off = _FakeCudaTensor((2,), torch.int32)

    assert chunk.chunk_gated_delta_rule_fwd_h(t, t, t, g=g, initial_state=s, chunk_offsets=off) == (
        "aiter_h", "aiter_v", "aiter_final"
    )
    assert calls[-1] == ("aiter_fwd_h", {"chunk_offsets_dtype": torch.int64})

    chunk.chunk_fwd_o(t, t, t, t, g=g, scale=0.1)
    assert calls[-1] == ("aiter_chunk_o", {"scale": 0.1})

    # aiter has no standalone recompute_w_u_fwd -> falls back to boltops.
    assert chunk.recompute_w_u_fwd(t, t, g, g, t, None) == ("boltops_w", "boltops_u")
    assert calls[-1][0] == "boltops_recompute"


def test_fallback_chain_aiter_missing_uses_boltops_and_both_missing_uses_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    boltops_mod = _make_fake_boltops(calls, with_full_chunks=True)

    def missing_aiter(name):
        raise ModuleNotFoundError("no aiter", name="aiter")

    assert gdn_prefill.install(
        importer=lambda name: core_mods[name],
        aiter_importer=missing_aiter,
        boltops_importer=lambda _: boltops_mod,
    )
    t = _FakeCudaTensor((1, 64, 16, 128), torch.bfloat16)
    g = _FakeCudaTensor((1, 64, 16), torch.float32)

    chunk.chunk_gated_delta_rule_fwd_h(t, t, t, g=g)
    # Dense prefill state row 0 is valid -> null_state_index MUST be -1.
    assert calls[-1] == ("boltops_fwd_h", {"null_state_index": -1})

    chunk.chunk_fwd_o(t, t, t, t, g=g)
    # Audited newer BoltOPs chunk_fwd_o MUST pin full_chunks=False.
    assert calls[-1] == ("boltops_chunk_o", {"full_chunks": False})

    # Audited official-faster shape (4, 128)/(12, 128) retains official Triton.
    k_small = _FakeCudaTensor((1, 64, 4, 128), torch.bfloat16)
    u_small = _FakeCudaTensor((1, 64, 12, 128), torch.bfloat16)
    chunk.chunk_gated_delta_rule_fwd_h(k_small, u_small, u_small, g=g)
    assert calls[-1][0] == "triton_fwd_h"

    # Both missing -> falls back all the way to official triton.
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    calls2: list[tuple[str, dict]] = []
    chunk2, core_mods2 = _make_fake_core(calls2)

    def missing_boltops(name):
        raise ModuleNotFoundError("no boltops", name="boltops")

    assert gdn_prefill.install(
        importer=lambda name: core_mods2[name],
        aiter_importer=missing_aiter,
        boltops_importer=missing_boltops,
    )
    chunk2.chunk_gated_delta_rule_fwd_h(t, t, t, g=g)
    chunk2.chunk_fwd_o(t, t, t, t, g=g)
    chunk2.recompute_w_u_fwd(t, t, g, g, t, None)
    assert [name for name, _ in calls2] == [
        "triton_fwd_h", "triton_chunk_o", "triton_recompute"
    ]


def test_aiter_input_mismatch_falls_back_to_boltops() -> None:
    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    assert gdn_prefill.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    # Head dim 64 != 128 -> aiter rejects -> falls back to boltops.
    t64 = _FakeCudaTensor((1, 64, 16, 64), torch.bfloat16)
    g = _FakeCudaTensor((1, 64, 16), torch.float32)
    chunk.chunk_gated_delta_rule_fwd_h(t64, t64, t64, g=g)
    assert calls[-1] == ("boltops_fwd_h", {"null_state_index": -1})
    chunk.chunk_fwd_o(t64, t64, t64, t64, g=g)
    assert calls[-1] == ("boltops_chunk_o", {"full_chunks": False})


def test_master_off_or_triton_skips_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert environment.gdn_prefill_backend() == "triton"
    assert gdn_prefill.install(importer=lambda _: (_ for _ in ()).throw(AssertionError())) is False

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "triton")
    assert environment.gdn_prefill_backend() == "triton"
    assert gdn_prefill.install(importer=lambda _: (_ for _ in ()).throw(AssertionError())) is False


def test_abi_drift_fails_preflight_before_publication() -> None:
    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    orig_fwd_h = chunk.chunk_gated_delta_rule_fwd_h

    bad_aiter = SimpleNamespace(
        chunk_gated_delta_rule_fwd_vllm_hip_blockdim64=lambda wrong_arg: None,
        chunk_fwd_o_vllm_hip_blockdim64=None,
    )
    with pytest.raises(gdn_backend.GdnAbiError):
        gdn_prefill.install(
            importer=lambda name: core_mods[name],
            aiter_importer=lambda _: bad_aiter,
            boltops_importer=lambda _: _make_fake_boltops(calls),
        )
    assert chunk.chunk_gated_delta_rule_fwd_h is orig_fwd_h
    assert gdn_prefill._installed is None


def test_foreign_owner_refused_and_health_detects_drift() -> None:
    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    chunk.chunk_fwd_o = lambda *a, **kw: None
    with pytest.raises(gdn_backend.GdnAbiError, match="foreign owner"):
        gdn_prefill.install(
            importer=lambda name: core_mods[name],
            aiter_importer=lambda _: _make_fake_aiter(calls),
            boltops_importer=lambda _: _make_fake_boltops(calls),
        )

    # Fresh clean install then mutate binding -> check_health must fail without repairing.
    chunk2, core_mods2 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core_mods2[name],
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    replacement = lambda *a, **kw: None
    chunk2.chunk_fwd_o = replacement
    assert not gdn_prefill.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_prefill.check_health()
    assert chunk2.chunk_fwd_o is replacement


def test_compile_factor_tracks_gdn_prefill_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs = SimpleNamespace(environment_variables={}, compile_factors=dict)
    environment.register_compile_factors(envs)
    getter = envs.environment_variables["VLLM_HCU_DAS_GDN_PREFILL_BACKEND"]
    assert getter() == "hcu-aiter"
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-boltops")
    assert getter() == "hcu-boltops"
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert getter() == "triton"


@pytest.mark.hcu
@pytest.mark.parametrize("backend", ["hcu-aiter", "hcu-boltops"])
def test_hcu_gdn_prefill_matches_official_triton_with_nonzero_row0_state(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("HCU GPU required")

    from vllm.third_party.flash_linear_attention.ops import chunk as chunk_mod
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    device = torch.device("cuda")
    torch.manual_seed(42)
    # Qwen3.5-35B-A3B TP2 geometry: K_heads=8, V_heads=16, D=128
    # Two varlen sequences (lengths 96 and 80) with NONZERO row-0 initial_state!
    seqlens = [96, 80]
    total = sum(seqlens)
    cu_seqlens = torch.tensor([0, seqlens[0], total], dtype=torch.int32, device=device)
    chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)

    q = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    k = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    v = torch.randn((1, total, 16, 128), dtype=torch.bfloat16, device=device) * 0.2
    g = -torch.rand((1, total, 16), dtype=torch.float32, device=device) * 0.5
    beta = torch.sigmoid(torch.randn((1, total, 16), dtype=torch.bfloat16, device=device))
    init_state = torch.randn((2, 16, 128, 128), dtype=torch.float32, device=device) * 0.1
    assert init_state[0].abs().max().item() > 0.05

    # Reference: official Core FLA Triton (before HCU bindings).
    ref_out, ref_state = chunk_mod.chunk_gated_delta_rule(
        q, k, v, g, beta,
        initial_state=init_state.clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", backend)
    orig_h = chunk_mod.chunk_gated_delta_rule_fwd_h
    orig_o = chunk_mod.chunk_fwd_o
    orig_w = chunk_mod.recompute_w_u_fwd
    try:
        assert gdn_prefill.install()
        cand_out, cand_state = chunk_mod.chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=init_state.clone(),
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_qk_l2norm_in_kernel=True,
        )
    finally:
        chunk_mod.chunk_gated_delta_rule_fwd_h = orig_h
        chunk_mod.chunk_fwd_o = orig_o
        chunk_mod.recompute_w_u_fwd = orig_w
        gdn_prefill._installed = None

    assert cand_out.abs().max().item() > 0.01
    torch.testing.assert_close(cand_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cand_state, ref_state, atol=2e-2, rtol=2e-2)
