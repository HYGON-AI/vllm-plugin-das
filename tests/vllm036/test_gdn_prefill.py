# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for GDN prefill routing."""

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

from hcu_vllm_das import environment, gdn_backend, gdn_prefill


@pytest.fixture(autouse=True)
def reset_gdn_prefill_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_installing", False)
    monkeypatch.setattr(gdn_prefill, "_failure", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    monkeypatch.setattr(gdn_backend, "_captured_config_triton_prefill", None)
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
        checkpoint_state=None, checkpoint_offsets=None,
    ):
        if checkpoint_state is not None or checkpoint_offsets is not None:
            return checkpoint_state, checkpoint_offsets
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
    op_registry_oot: dict[str, type] = {}

    class FakeChunkGatedDeltaRule:
        def __new__(cls, *args, **kwargs):
            target = op_registry_oot.get(cls.__name__, cls)
            return super().__new__(target)

        def __init__(self) -> None:
            self._forward_method = self.forward_native

        @classmethod
        def register_oot(cls, replacement):
            op_registry_oot[cls.__name__] = replacement
            return replacement

        def forward_native(self, t, g):
            return chunk.chunk_gated_delta_rule_fwd_h(t, t, t, g=g)

        def __call__(self, *args, **kwargs):
            return self._forward_method(*args, **kwargs)

    FakeChunkGatedDeltaRule.__name__ = "ChunkGatedDeltaRule"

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
        gdn_prefill._CHUNK_OP_MODULE: SimpleNamespace(
            ChunkGatedDeltaRule=FakeChunkGatedDeltaRule,
            _resolve_gdn_prefill_backend=lambda cfg: (
                str((getattr(cfg, "additional_config", None) or {}).get("gdn_prefill_backend", "auto")).strip().lower(),
                "triton"
                if str((getattr(cfg, "additional_config", None) or {}).get("gdn_prefill_backend", "auto")).strip().lower() == "triton"
                else "aiter_flydsl",
            ),
        ),
        gdn_prefill._CUSTOM_OP_MODULE: SimpleNamespace(
            op_registry={"chunk_gated_delta_rule": FakeChunkGatedDeltaRule},
            op_registry_oot=op_registry_oot,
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


def _checkpoint_fwd_h(
    k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None,
    output_final_state=True, chunk_size=64, save_new_value=True,
    cu_seqlens=None, chunk_indices=None, chunk_offsets=None, use_exp2=False,
    transpose_state_layout=True, kernel_cfg=None, checkpoint_state=None,
    checkpoint_offsets=None, checkpoint_state_indices=None, null_state_index=-1,
):
    assert checkpoint_state is checkpoint_offsets is checkpoint_state_indices is None
    assert null_state_index == -1
    return ("aiter_h", "aiter_v", "aiter_final")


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
    for state, offsets in ((s, off), (s, None), (None, off)):
        assert chunk.chunk_gated_delta_rule_fwd_h(
            t, t, t, g=g, initial_state=s,
            checkpoint_state=state, checkpoint_offsets=offsets,
        ) == (state, offsets)
    assert calls[-1][0] == "aiter_fwd_h"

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

    # Explicit VLLM_HCU_GDN_PREFILL_BACKEND=triton keeps the three FLA leaf
    # functions untouched, but installs the resolver pin so ROCm 'auto' stays
    # on FLA/Triton instead of selecting Core's aiter_flydsl frontend.
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "triton")
    assert environment.gdn_prefill_backend() == "triton"
    chunk, core_mods = _make_fake_core([])
    orig_fwd_h = chunk.chunk_gated_delta_rule_fwd_h
    orig_chunk_o = chunk.chunk_fwd_o
    orig_recompute = chunk.recompute_w_u_fwd
    qwen_mod = core_mods[gdn_prefill._CHUNK_OP_MODULE]
    auto_cfg = SimpleNamespace(additional_config={"gdn_prefill_backend": "auto"})
    assert qwen_mod._resolve_gdn_prefill_backend(auto_cfg) == ("auto", "aiter_flydsl")

    assert gdn_prefill.install(importer=lambda name: core_mods[name]) is True
    assert qwen_mod._resolve_gdn_prefill_backend(auto_cfg) == ("auto", "triton")
    assert chunk.chunk_gated_delta_rule_fwd_h is orig_fwd_h
    assert chunk.chunk_fwd_o is orig_chunk_o
    assert chunk.recompute_w_u_fwd is orig_recompute
    assert core_mods[gdn_prefill._CUSTOM_OP_MODULE].op_registry_oot == {}
    assert gdn_prefill.check_owned()
    gdn_prefill.check_health()

    qwen_mod._resolve_gdn_prefill_backend = lambda cfg: ("auto", "aiter_flydsl")
    assert not gdn_prefill.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_prefill.check_health()


def test_abi_drift_fails_preflight_before_publication() -> None:
    gdn_backend.record_prefill_config(SimpleNamespace(additional_config={}))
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


@pytest.mark.parametrize("drift", [
    "partial", "extra", "name", "keyword_only", "checkpoint_default",
    "null_default", "old_default", "bool_as_int",
])
def test_aiter_checkpoint_abi_rejects_drift(drift):
    parameters = list(inspect.signature(_checkpoint_fwd_h).parameters.values())
    if drift == "partial":
        parameters.pop()
    elif drift == "extra":
        parameters.append(parameters[-1].replace(name="extra"))
    elif drift == "name":
        parameters[-2] = parameters[-2].replace(name="state_indices")
    elif drift == "keyword_only":
        parameters[-1] = parameters[-1].replace(kind=inspect.Parameter.KEYWORD_ONLY)
    else:
        index, value = {
            "checkpoint_default": (-3, 0), "null_default": (-1, 0),
            "old_default": (8, 128), "bool_as_int": (7, 1),
        }[drift]
        parameters[index] = parameters[index].replace(default=value)

    def invalid(*args, **kwargs):
        raise AssertionError("preflight must not execute kernels")

    invalid.__signature__ = inspect.Signature(parameters)
    vendor = SimpleNamespace(chunk_gated_delta_rule_fwd_vllm_hip_blockdim64=invalid)
    resolve = gdn_backend.make_aiter_gdn_resolver(
        "chunk_gated_delta_rule_fwd_h", importer=lambda _: vendor
    )
    with pytest.raises(gdn_backend.GdnAbiError):
        resolve()


@pytest.mark.parametrize("positional_only_count", [1, None], ids=["mixed", "all"])
@pytest.mark.parametrize(
    "provider,attribute,with_full_chunks",
    [
        ("aiter", "chunk_gated_delta_rule_fwd_vllm_hip_blockdim64", True),
        ("aiter", "chunk_fwd_o_vllm_hip_blockdim64", True),
        ("boltops", "chunk_gated_delta_rule_fwd_h", True),
        ("boltops", "chunk_fwd_o", False),
        ("boltops", "chunk_fwd_o", True),
    ],
)
def test_positional_only_vendor_abi_fails_before_publication(
    provider: str,
    attribute: str,
    with_full_chunks: bool,
    positional_only_count: int | None,
) -> None:
    gdn_backend.record_prefill_config(SimpleNamespace(additional_config={}))
    chunk, core_mods = _make_fake_core([])
    originals = {
        name: getattr(chunk, name) for name in gdn_prefill._PREFILL_OPS
    }
    qwen = core_mods[gdn_prefill._CHUNK_OP_MODULE]
    original_resolver = qwen._resolve_gdn_prefill_backend
    aiter_mod = _make_fake_aiter([])
    boltops_mod = _make_fake_boltops([], with_full_chunks=with_full_chunks)
    vendor = aiter_mod if provider == "aiter" else boltops_mod
    signature = inspect.signature(getattr(vendor, attribute))
    parameters = list(signature.parameters.values())
    count = (
        len(parameters) if positional_only_count is None else positional_only_count
    )
    signature = signature.replace(parameters=[
        param.replace(kind=inspect.Parameter.POSITIONAL_ONLY)
        if index < count else param
        for index, param in enumerate(parameters)
    ])
    namespace = {}
    exec(
        f"def kernel{signature}:\n"
        "    raise AssertionError('ABI preflight must not execute the kernel')\n",
        namespace,
    )
    setattr(vendor, attribute, namespace["kernel"])

    with pytest.raises(gdn_backend.GdnAbiError, match=f"target .*{attribute}"):
        gdn_prefill.install(
            importer=lambda name: core_mods[name],
            aiter_importer=lambda _: aiter_mod,
            boltops_importer=lambda _: boltops_mod,
        )

    assert all(
        getattr(chunk, name) is original for name, original in originals.items()
    )
    assert qwen._resolve_gdn_prefill_backend is original_resolver
    assert core_mods[gdn_prefill._CUSTOM_OP_MODULE].op_registry_oot == {}
    assert gdn_prefill._installed is None
    assert gdn_prefill._plan_state is None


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


@pytest.mark.parametrize("owner", ["core_registry", "foreign_oot", "invalid_oot"])
def test_prefill_owner_drift_rejected_before_publication(owner):
    chunk, modules = _make_fake_core([])
    custom_op = modules[gdn_prefill._CUSTOM_OP_MODULE]
    qwen = modules[gdn_prefill._CHUNK_OP_MODULE]
    if owner == "core_registry":
        custom_op.op_registry.clear()
    elif owner == "foreign_oot":
        custom_op.op_registry_oot["ChunkGatedDeltaRule"] = type(
            "Foreign", (), {"_hcu_gdn_prefill_owner": True}
        )
    else:
        custom_op.op_registry_oot["ChunkGatedDeltaRule"] = SimpleNamespace(
            _hcu_gdn_prefill_owner=True
        )
    registry = dict(custom_op.op_registry_oot)
    resolver = qwen._resolve_gdn_prefill_backend
    originals = vars(chunk).copy()
    with pytest.raises(gdn_backend.GdnAbiError, match="foreign"):
        gdn_prefill.install(
            importer=modules.__getitem__, aiter_importer=lambda _: _make_fake_aiter([]),
            boltops_importer=lambda _: _make_fake_boltops([]),
        )
    assert vars(chunk) == originals
    assert custom_op.op_registry_oot == registry
    assert qwen._resolve_gdn_prefill_backend is resolver


@pytest.mark.parametrize("owner", ["core_registry", "core_alias", "oot_registry"])
def test_prefill_health_detects_replaced_owner(owner):
    _, modules = _make_fake_core([])
    assert gdn_prefill.install(
        importer=modules.__getitem__, aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    custom_op = modules[gdn_prefill._CUSTOM_OP_MODULE]
    if owner == "core_registry":
        custom_op.op_registry.clear()
    elif owner == "core_alias":
        modules[gdn_prefill._CHUNK_OP_MODULE].ChunkGatedDeltaRule = object()
    else:
        custom_op.op_registry_oot.clear()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_prefill.check_health()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_prefill.install()


def test_compile_factor_tracks_gdn_prefill_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envs = SimpleNamespace(environment_variables={}, compile_factors=dict)
    environment.register_compile_factors(envs)
    getter = envs.environment_variables["VLLM_HCU_DAS_GDN_PREFILL_BACKEND"]

    def missing(name):
        raise ModuleNotFoundError(name=name)

    # 1) Same requested backend ('hcu-aiter') resolves to distinct compile
    # identities across AITER+BoltOPs vs BoltOPs-only vs Triton-only plans.
    chunk1, core1 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core1[name],
        aiter_importer=lambda _: _make_fake_aiter([]),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    id_aiter_and_boltops = getter()
    assert "hcu-aiter:" in id_aiter_and_boltops
    assert "recompute_w_u_fwd=hcu-boltops:" in id_aiter_and_boltops
    # Equivalent spellings produce the exact same identity.
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", " HCU-AITER ")
    assert getter() == id_aiter_and_boltops
    monkeypatch.delenv("VLLM_HCU_GDN_PREFILL_BACKEND")

    # 2) Missing AITER falls back to BoltOPs -> different compile identity.
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    _, core2 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core2[name],
        aiter_importer=missing,
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    id_boltops_fallback = getter()
    assert id_boltops_fallback != id_aiter_and_boltops
    assert "chunk_gated_delta_rule_fwd_h=hcu-boltops:" in id_boltops_fallback

    # 3) Missing both AITER and BoltOPs falls back to Triton -> distinct identity.
    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    _, core3 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core3[name],
        aiter_importer=missing,
        boltops_importer=missing,
    )
    id_triton_fallback = getter()
    assert id_triton_fallback not in (id_aiter_and_boltops, id_boltops_fallback)
    assert id_triton_fallback.endswith("recompute_w_u_fwd=triton")

    # 4) Source/implementation change for the same resolved provider changes identity.
    def alt_aiter():
        ns = _make_fake_aiter([])
        def fwd_h_v2(
            k, w, u, g=None, gk=None, initial_state=None, initial_state_indices=None,
            output_final_state=True, chunk_size=64, save_new_value=True,
            cu_seqlens=None, chunk_indices=None, chunk_offsets=None, use_exp2=False,
            transpose_state_layout=True, kernel_cfg=None,
        ):
            return ("aiter_h_v2", "aiter_v_v2", "aiter_final_v2")
        ns.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = fwd_h_v2
        return ns

    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    _, core4 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core4[name],
        aiter_importer=lambda _: alt_aiter(),
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    id_aiter_v2 = getter()
    assert id_aiter_v2 != id_aiter_and_boltops

    # 5) BoltOPs chunk_fwd_o with newer full_chunks=None ABI is wrapped via
    # functools.partial; changing the underlying callable MUST change identity.
    def alt_boltops_partial():
        ns = _make_fake_boltops([], with_full_chunks=True)
        def chunk_o_v2(
            q, k, v, h, g=None, g_gamma=None, scale=None, cu_seqlens=None,
            chunk_size=64, chunk_indices=None, use_exp2=False,
            transpose_state_layout=False, kernel_cfg=None, full_chunks=None,
        ):
            return ("boltops_chunk_o_v2", full_chunks)
        ns.chunk_fwd_o = chunk_o_v2
        return ns

    monkeypatch.setattr(gdn_prefill, "_installed", None)
    monkeypatch.setattr(gdn_prefill, "_plan_state", None)
    _, core5 = _make_fake_core([])
    assert gdn_prefill.install(
        importer=lambda name: core5[name],
        aiter_importer=missing,
        boltops_importer=lambda _: alt_boltops_partial(),
    )
    id_boltops_partial_v2 = getter()
    assert id_boltops_partial_v2 != id_boltops_fallback
    assert "chunk_fwd_o=hcu-boltops:" in id_boltops_partial_v2

    # 6) Explicit master OFF produces the Triton compile identity.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert getter() == id_triton_fallback


def test_upstream_prefill_resolver_pinned_to_fla_for_hcu_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict]] = []
    _, core_mods = _make_fake_core(calls)
    qwen_mod = core_mods[gdn_prefill._CHUNK_OP_MODULE]

    # Before install, simulated Core resolver selects 'aiter_flydsl' for auto.
    auto_cfg = SimpleNamespace(additional_config={"gdn_prefill_backend": "auto"})
    assert qwen_mod._resolve_gdn_prefill_backend(auto_cfg) == ("auto", "aiter_flydsl")

    assert gdn_prefill.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )
    # With HCU backend active (default hcu-aiter or hcu-boltops), upstream
    # resolver MUST pin Core's frontend to FLA ('triton').
    assert qwen_mod._resolve_gdn_prefill_backend(auto_cfg) == ("auto", "triton")
    monkeypatch.setenv("VLLM_HCU_GDN_PREFILL_BACKEND", "hcu-boltops")
    assert qwen_mod._resolve_gdn_prefill_backend(auto_cfg) == ("auto", "triton")

    # Explicit model config triton delegates cleanly and captures Triton choice.
    triton_cfg = SimpleNamespace(additional_config={"gdn_prefill_backend": "triton"})
    assert qwen_mod._resolve_gdn_prefill_backend(triton_cfg) == ("triton", "triton")
    assert gdn_backend.requested_backend("prefill") == "triton"

    # Ownership drift on _resolve_gdn_prefill_backend is detected by check_health.
    qwen_mod._resolve_gdn_prefill_backend = lambda cfg: ("auto", "aiter_flydsl")
    assert not gdn_prefill.check_owned()
    with pytest.raises(RuntimeError, match="no longer owned"):
        gdn_prefill.check_health()


@pytest.mark.parametrize("timing", ["current", "captured", "deferred"])
@pytest.mark.parametrize("broken", ["aiter", "boltops"])
def test_core_triton_admission_ignores_unused_vendors(monkeypatch, timing, broken):
    import vllm.config as config

    triton = SimpleNamespace(additional_config={"gdn_prefill_backend": "triton"})
    current = [triton if timing == "current" else None]
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: current[0])
    if timing == "captured":
        gdn_backend.record_prefill_config(triton)
    chunk, modules = _make_fake_core([])
    qwen = modules[gdn_prefill._CHUNK_OP_MODULE]
    aiter, boltops = _make_fake_aiter([]), _make_fake_boltops([])
    if broken == "aiter":
        aiter.chunk_gated_delta_rule_fwd_vllm_hip_blockdim64 = lambda wrong: None
    else:
        boltops.chunk_gated_delta_rule_fwd_h = lambda wrong: None
    imports = []

    def vendor(name):
        imports.append(name)
        return aiter if name == gdn_backend._AITER_MODULE else boltops

    assert gdn_prefill.install(importer=modules.__getitem__, aiter_importer=vendor,
                               boltops_importer=vendor)
    assert not imports
    current[0] = None
    if timing != "deferred":
        assert gdn_prefill.compile_identity().count("=triton") == 3
    assert qwen._resolve_gdn_prefill_backend(triton) == ("triton", "triton")
    layer = qwen.ChunkGatedDeltaRule()
    tensor = _FakeCudaTensor((1, 64, 16, 128))
    assert layer(tensor, None)[0] == "triton_h"
    assert chunk.chunk_gated_delta_rule_fwd_h(tensor, tensor, tensor)[0] == "triton_h"
    assert gdn_prefill.compile_identity().count("=triton") == 3
    assert not imports
    current[0] = SimpleNamespace(additional_config={})
    with pytest.raises(gdn_backend.GdnAbiError, match="incompatible parameters"):
        gdn_prefill.compile_identity()
    with pytest.raises(gdn_backend.GdnAbiError, match="incompatible parameters"):
        qwen._resolve_gdn_prefill_backend(current[0])
    assert imports
    current[0] = None
    attempted = list(imports)
    assert layer(tensor, None)[0] == "triton_h"
    assert chunk.chunk_gated_delta_rule_fwd_h(tensor, tensor, tensor)[0] == "triton_h"
    assert gdn_prefill.compile_identity().count("=triton") == 3
    assert imports == attempted
    gdn_prefill.check_health()


def test_explicit_triton_prefill_config_survives_cleared_vllm_config_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.config as vllm_config_mod

    calls: list[tuple[str, dict]] = []
    chunk, core_mods = _make_fake_core(calls)
    assert gdn_prefill.install(
        importer=lambda name: core_mods[name],
        aiter_importer=lambda _: _make_fake_aiter(calls),
        boltops_importer=lambda _: _make_fake_boltops(calls),
    )

    active_cfg: list[object | None] = [
        SimpleNamespace(additional_config={"gdn_prefill_backend": "triton"})
    ]
    monkeypatch.setattr(
        vllm_config_mod, "get_current_vllm_config_or_none", lambda: active_cfg[0]
    )

    ChunkOp = core_mods[gdn_prefill._CHUNK_OP_MODULE].ChunkGatedDeltaRule
    triton_layer = ChunkOp()
    assert triton_layer._hcu_force_triton is True

    # Simulate vLLM clearing the ambient VllmConfig context after model construction.
    active_cfg[0] = None

    t = _FakeCudaTensor((1, 64, 16, 128), torch.bfloat16)
    g = _FakeCudaTensor((1, 64, 16), torch.float32)

    # Layer execution after context clear MUST stay on Triton.
    assert triton_layer(t, g) == ("triton_h", "triton_v", "triton_final")
    assert calls[-1][0] == "triton_fwd_h"
    # Direct leaf execution (e.g. warmup) and compile identity MUST also see Triton.
    assert chunk.chunk_gated_delta_rule_fwd_h(t, t, t, g=g) == (
        "triton_h", "triton_v", "triton_final"
    )
    assert calls[-1][0] == "triton_fwd_h"
    assert gdn_prefill.compile_identity().endswith("recompute_w_u_fwd=triton")

    # A second layer built with default/auto config routes to hcu-aiter,
    # while triton_layer still keeps its own per-instance Triton override.
    active_cfg[0] = SimpleNamespace(additional_config={"gdn_prefill_backend": "auto"})
    auto_layer = ChunkOp()
    active_cfg[0] = None
    assert auto_layer(t, g) == ("aiter_h", "aiter_v", "aiter_final")
    assert calls[-1][0] == "aiter_fwd_h"
    assert triton_layer(t, g) == ("triton_h", "triton_v", "triton_final")
    assert calls[-1][0] == "triton_fwd_h"


def test_recursive_install_fails_without_deadlock() -> None:
    def reentrant_importer(name: str):
        gdn_prefill.install(importer=reentrant_importer)
        raise AssertionError("unreachable")

    with pytest.raises(RuntimeError, match="recursive HCU GDN prefill activation"):
        gdn_prefill.install(importer=reentrant_importer)
    with pytest.raises(RuntimeError, match="recursive HCU GDN prefill activation"):
        gdn_prefill.check_health()
