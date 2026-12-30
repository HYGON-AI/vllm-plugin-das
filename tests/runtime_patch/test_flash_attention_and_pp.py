# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Runtime contracts for PP partitioning and maintained HCU attention paths."""

from __future__ import annotations

import importlib
import importlib.metadata
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.platform.framework_opt import patch_distributed_utils
from vllm_hcu.patch.worker.op_opt import patch_triton_unified_attention
from vllm_hcu.platforms import envs as hcu_envs


from tests.fixtures.flash_attention import (
    load_hcu_flash_attention_module as _load_hcu_flash_attention_module,
    isolate_flash_attn_backend_imports,
    stub_flash_attn_extensions,
    stub_flash_attn_version_check,
    stub_flash_attn_native_extension,
)


def _load_hcu_fa_utils_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    kv_cache_layout: str,
    missing_layout_on: str | None = None,
    flash_attn_varlen_override=None,
):
    """Load the real HCU FA boundary against observable kernel doubles."""

    isolate_flash_attn_backend_imports(monkeypatch)
    stub_flash_attn_version_check(monkeypatch)
    stub_flash_attn_native_extension(monkeypatch)

    from vllm_hcu.v1.attention import kv_cache_layout as hcu_kv_cache_layout

    monkeypatch.setattr(
        hcu_kv_cache_layout,
        "get_kv_cache_layout",
        lambda: kv_cache_layout,
    )

    hcu_ops = ModuleType("vllm_hcu.hcu_ops")
    hcu_ops.__spec__ = ModuleSpec(hcu_ops.__name__, loader=None)
    monkeypatch.setitem(sys.modules, hcu_ops.__name__, hcu_ops)

    calls: dict[str, list[dict[str, object]]] = {}
    flash_attn_extension = ModuleType("flash_attn")
    flash_attn_extension.__spec__ = ModuleSpec(
        flash_attn_extension.__name__,
        loader=None,
    )

    def make_entrypoint(name: str):
        calls[name] = []
        if name == missing_layout_on:

            def entrypoint(q=None, k=None, v=None, **kwargs):
                calls[name].append(dict(kwargs))

        else:

            def entrypoint(
                q=None,
                k=None,
                v=None,
                *,
                layout="unrouted",
                **kwargs,
            ):
                calls[name].append({"layout": layout, **kwargs})

        return entrypoint

    for symbol in (
        "flash_attn_varlen_func",
        "vllm_flash_attn_varlen_func",
        "hg_flash_attn_varlen_func",
        "varlen_fwd_unified",
    ):
        if (
            symbol == "flash_attn_varlen_func"
            and flash_attn_varlen_override is not None
        ):
            calls[symbol] = []
            setattr(flash_attn_extension, symbol, flash_attn_varlen_override)
        else:
            setattr(flash_attn_extension, symbol, make_entrypoint(symbol))
    monkeypatch.setitem(sys.modules, flash_attn_extension.__name__, flash_attn_extension)
    module = importlib.import_module("vllm_hcu.v1.attention.backends.fa_utils")
    return module, calls


@pytest.mark.parametrize("master", [None, "0", "1"])
@pytest.mark.parametrize("enabled", [None, "0", "1"])
def test_prefill_workspace_respects_live_switches(monkeypatch, master, enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", "1")
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    from vllm_hcu.v1.attention.backends import prefill_workspace

    monkeypatch.setattr(prefill_workspace, "try_prefill_workspace", lambda args: "workspace")
    args = dict(block_table=torch.zeros(1, 1, dtype=torch.int32), max_seqlen_q=16)
    assert fa.flash_attn_varlen_func(**args) == "workspace"
    for key, value in (
        ("VLLM_HCU_USE_CUSTOM_OPS", master),
        ("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", enabled),
    ):
        if value is None:
            monkeypatch.delenv(key)
        else:
            monkeypatch.setenv(key, value)
    result = fa.flash_attn_varlen_func(**args)
    assert result == ("workspace" if master != "0" and enabled == "1" else None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", "1")
    assert fa.flash_attn_varlen_func(**args) == "workspace"


def test_prefill_workspace_ignores_aliased_vendor_entries(monkeypatch):
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    from vllm_hcu.v1.attention.backends import prefill_workspace

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE", "1")
    monkeypatch.setattr(prefill_workspace, "try_prefill_workspace", lambda args: "workspace")

    def vendor(*, layout, **kwargs):
        return "vendor"

    for name in ("flash_attn_varlen_func", "hg_flash_attn_varlen_func", "varlen_fwd_unified"):
        entry = fa._with_kv_cache_layout(vendor, name)
        result = entry(block_table=torch.zeros(1, 1, dtype=torch.int32), max_seqlen_q=16)
        assert result == ("workspace" if name == "flash_attn_varlen_func" else "vendor")


@pytest.mark.parametrize("change", [
    {"max_seqlen_q": 15}, {"causal": False}, {"layout": "bhsd"},
    {"s_aux": torch.ones(16)}, {"softcap": 1.0}, {"return_softmax_lse": True},
    {"window_size": (32, 0)}, {"cp_world_size": 2}, {"fa_version": 3},
    {"k_descale": torch.ones(2)}, {"scheduler_metadata": object()},
    {"max_seqlen_k": 131073}, {"block_table": torch.zeros(2, 1, dtype=torch.int32)},
    {"out": None}, {"v": torch.empty(8, 64, 2, 256, dtype=torch.float16)},
])
def test_prefill_workspace_admission(monkeypatch, change):
    _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    from vllm_hcu.v1.attention.backends.prefill_workspace import _supported

    q = torch.zeros(32, 16, 256, dtype=torch.bfloat16)
    k, v = torch.zeros(8, 2, 64, 2, 256, dtype=q.dtype).unbind(1)
    args = dict(
        q=q, k=k, v=v, out=torch.empty_like(q), layout="bshd", causal=True,
        cu_seqlens_q=torch.tensor([0, 16, 32], dtype=torch.int32),
        seqused_k=torch.tensor([31, 129], dtype=torch.int32),
        block_table=torch.zeros(2, 2049, dtype=torch.int32),
        max_seqlen_q=16, max_seqlen_k=129,
    )
    assert _supported(args)
    assert not _supported(args | change)


@pytest.mark.parametrize("loader", ["backend", "fa_utils"])
def test_cpu_attention_loaders_restore_module_cache(monkeypatch, loader):
    names = (
        "vllm_hcu.v1.attention.backends.flash_attn",
        "vllm_hcu.v1.attention.backends.fa_utils",
    )
    package = importlib.import_module("vllm_hcu.v1.attention.backends")
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)
        monkeypatch.delattr(package, name.rsplit(".", 1)[1], raising=False)

    with pytest.MonkeyPatch.context() as patch:
        if loader == "backend":
            _load_hcu_flash_attention_module(patch)
        else:
            _load_hcu_fa_utils_module(patch, kv_cache_layout="NHD")

    for name in names:
        assert name not in sys.modules
        assert not hasattr(package, name.rsplit(".", 1)[1])


def test_cpu_flash_attention_loader_does_not_query_distribution_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    """The CPU contract loader must not require an installed vendor wheel."""

    real_version = importlib.metadata.version

    def missing_distribution(distribution_name: str):
        if distribution_name == "flash_attn":
            raise AssertionError("CPU kernel doubles must not read vendor distribution metadata")
        return real_version(distribution_name)

    monkeypatch.setattr(importlib.metadata, "version", missing_distribution)
    monkeypatch.delitem(
        sys.modules,
        "vllm_hcu.v1.attention.backends.flash_attn",
        raising=False,
    )
    monkeypatch.delitem(
        sys.modules,
        "vllm_hcu.v1.attention.backends.fa_utils",
        raising=False,
    )

    module = _load_hcu_flash_attention_module(monkeypatch)

    assert module.__name__ == "vllm_hcu.v1.attention.backends.flash_attn"


@pytest.mark.parametrize("load_backend", [False, True])
def test_cpu_attention_loaders_never_import_native_extension(monkeypatch, load_backend):
    class RejectNativeImport:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "flash_attn_2_cuda":
                raise AssertionError("Attempted to import the real FlashAttention binary")
            return None

    # Force a fresh boundary import even if another test already loaded it.
    for name in ("flash_attn_2_cuda", "vllm_hcu.v1.attention.backends.fa_utils",
                 "vllm_hcu.v1.attention.backends.flash_attn"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [RejectNativeImport(), *sys.meta_path])
    if load_backend:
        _load_hcu_flash_attention_module(monkeypatch)
        fa_utils = sys.modules["vllm_hcu.v1.attention.backends.fa_utils"]
    else:
        fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    native = sys.modules["flash_attn_2_cuda"]
    assert fa_utils.flash_attn_2_cuda is native
    assert native.__spec__.loader is None
    with pytest.raises(AssertionError, match="must not execute native FlashAttention"):
        native.varlen_fwd()


@pytest.mark.parametrize(
    ("kv_cache_layout", "expected_fa_layout"),
    [("HND", "bhsd"), ("NHD", "bshd")],
)
@pytest.mark.parametrize(
    "entrypoint_name",
    [
        "flash_attn_varlen_func",
        "hg_flash_attn_varlen_func",
        "varlen_fwd_unified",
    ],
)
def test_hcu_fa_entrypoints_map_kv_cache_layout_to_kernel_layout(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_layout: str,
    expected_fa_layout: str,
    entrypoint_name: str,
) -> None:
    fa_utils, calls = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout=kv_cache_layout,
    )

    getattr(fa_utils, entrypoint_name)(q="q", k="k", v="v")

    assert calls[entrypoint_name] == [{"layout": expected_fa_layout}]


def test_hcu_fa_boundary_rejects_interface_without_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="hg_flash_attn_varlen_func.*layout"):
        _load_hcu_fa_utils_module(
            monkeypatch,
            kv_cache_layout="HND",
            missing_layout_on="hg_flash_attn_varlen_func",
        )


def _require_flash_attn_version(monkeypatch, version):
    from vllm_hcu.v1.attention import _flash_attn_compat

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version",
        lambda name: version if name == "flash_attn" else real_version(name),
    )
    _flash_attn_compat.require_compatible_flash_attn()


def test_fa_utils_keeps_the_distribution_guard(monkeypatch):
    from vllm_hcu.v1.attention import _flash_attn_compat

    real_check = _flash_attn_compat.require_compatible_flash_attn
    stub_flash_attn_extensions(monkeypatch)
    monkeypatch.setattr(_flash_attn_compat, "require_compatible_flash_attn", real_check)
    real_version = importlib.metadata.version

    def missing_distribution(name):
        if name == "flash_attn":
            raise importlib.metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", missing_distribution)
    with pytest.raises(RuntimeError, match="compatible flash_attn release"):
        importlib.import_module("vllm_hcu.v1.attention.backends.fa_utils")


@pytest.mark.parametrize(
    "compatible_version",
    [
        "2.8.4",
        "2.8.4+dtk2604",
        "2.8.4.post1+dtk2610",
        "2.8.5+dtk2610",
        "2.8.40",
    ],
)
def test_hcu_fa_boundary_accepts_compatible_2_8_release(
    monkeypatch: pytest.MonkeyPatch,
    compatible_version: str,
) -> None:
    _require_flash_attn_version(monkeypatch, compatible_version)


@pytest.mark.parametrize(
    "incompatible_version",
    [
        "2.8.3+dtk2604",
        "2.8.4rc1",
        "2.8.4.dev1+dtk2604",
        "2.8.4.post1.dev1",
        "2.8.5rc1",
        "2.8.5.dev1",
        "2.9.0+dtk2604",
    ],
)
def test_hcu_fa_boundary_rejects_incompatible_release(
    monkeypatch: pytest.MonkeyPatch,
    incompatible_version: str,
) -> None:
    with pytest.raises(RuntimeError, match="compatible flash_attn release"):
        _require_flash_attn_version(monkeypatch, incompatible_version)


def test_hcu_fa_boundary_rejects_invalid_distribution_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="Invalid flash_attn distribution version"):
        _require_flash_attn_version(
            monkeypatch, "vendor-build-without-pep440-version"
        )


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e5m2])
@pytest.mark.parametrize("positional", [False, True])
def test_hcu_fa_boundary_exposes_native_page_axes_without_copy(
    monkeypatch, layout, dtype, positional,
):
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch, kv_cache_layout=layout,
    )
    physical_shape = (3, 2, 64, 8) if layout == "HND" else (3, 64, 2, 8)
    physical = torch.linspace(-2, 2, 3072).reshape(physical_shape).to(dtype)
    key = physical.transpose(1, 2) if layout == "HND" else physical
    value = key.clone()
    original_stride = key.stride()

    def vendor(q, k, v, layout="bshd"):
        return k, v, layout

    wrapped = fa_utils._with_kv_cache_layout(vendor, "probe")
    if positional:
        actual_key, actual_value, actual_layout = wrapped(None, key, value, "bshd")
    else:
        actual_key, actual_value, actual_layout = wrapped(q=None, k=key, v=value)

    assert actual_layout == ("bhsd" if layout == "HND" else "bshd")
    assert tuple(actual_key.shape) == physical_shape
    assert tuple(actual_value.shape) == physical_shape
    assert actual_key.data_ptr() == key.data_ptr()
    assert actual_value.data_ptr() == value.data_ptr()
    assert actual_key.dtype == actual_value.dtype == dtype
    torch.testing.assert_close(actual_key.float(), physical.float(), rtol=0, atol=0)
    torch.testing.assert_close(actual_value.float(), physical.float(), rtol=0, atol=0)
    assert tuple(key.shape) == (3, 64, 2, 8)
    assert key.stride() == original_stride


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("max_q", [1, 2, 4, 8, 15])
def test_hcu_fa_paged_decode_materializes_contiguous_pa_views(
    monkeypatch, layout, max_q,
):
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch, kv_cache_layout=layout,
    )
    blocks, heads, page_size, head_size = 3, 2, 64, 8
    native_shape = (
        (heads, page_size, head_size) if layout == "HND"
        else (page_size, heads, head_size)
    )
    backing = torch.arange(
        blocks * 2 * heads * page_size * head_size, dtype=torch.float32,
    ).reshape(blocks, 2, *native_shape)
    logical = backing.permute(0, 1, 3, 2, 4) if layout == "HND" else backing
    key, value = logical.unbind(1)
    output_backing = torch.full(
        (blocks * max_q, heads * 2, head_size), -1.0,
    )
    output = output_backing[:, ::2]
    table_backing = torch.tensor(
        [[0, 0, 1, 0], [1, 0, 2, 0], [2, 0, 0, 0]], dtype=torch.int32,
    )
    block_table = table_backing[:, ::2]
    cuq_backing = torch.arange(2 * (blocks + 1), dtype=torch.int32) * max_q // 2
    cu_seqlens_q = cuq_backing[::2]
    lens_backing = torch.tensor(
        [page_size, 0, 2 * page_size, 0, 2 * page_size], dtype=torch.int32,
    )
    seqused_k = lens_backing[::2]
    seen = {}

    def vendor(
        *, q, k, v, out=None, block_table=None, max_seqlen_q=None,
        layout="bshd", **kwargs,
    ):
        seen.update(
            dict(
                q=q, k=k, v=v, out=out, block_table=block_table,
                max_seqlen_q=max_seqlen_q, layout=layout, **kwargs,
            )
        )
        for tensor in (q, k, v, out, block_table, kwargs["cu_seqlens_q"],
                       kwargs["seqused_k"]):
            assert tensor.is_contiguous()
        out.fill_(7.0)
        return out, torch.zeros(1)

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=torch.zeros(blocks * max_q, heads * 2, head_size)[:, ::2],
        k=key, v=value, out=output,
        cu_seqlens_q=cu_seqlens_q, seqused_k=seqused_k,
        block_table=block_table, max_seqlen_q=max_q,
    )

    assert isinstance(result, tuple)
    assert result[0] is output
    assert len(result) == 2
    torch.testing.assert_close(output, torch.full_like(output, 7.0))
    assert seen["layout"] == ("bhsd" if layout == "HND" else "bshd")
    assert seen["max_seqlen_q"] == max_q
    torch.testing.assert_close(seen["block_table"], block_table.contiguous() * 2)
    assert seen["k"].shape == (blocks * 2 - 1, *native_shape)
    assert seen["v"].shape == seen["k"].shape
    assert seen["k"].data_ptr() == key.data_ptr()
    assert seen["v"].data_ptr() == value.data_ptr()
    native_key = key.transpose(1, 2) if layout == "HND" else key
    native_value = value.transpose(1, 2) if layout == "HND" else value
    torch.testing.assert_close(seen["k"][::2], native_key)
    torch.testing.assert_close(seen["v"][::2], native_value)


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize(
    "max_q,page_size,qheads,total_q,value_dim,expected",
    [
        (1, 64, 16, 2, 8, True),
        (4, 64, 16, 8, 8, True),
        (8, 64, 16, 16, 8, True),
        (9, 64, 16, 18, 8, False),  # exceeds PA's per-KV-head query limit
        (4, 64, 16, 7, 8, False),  # nonuniform/ragged batch
        (16, 64, 2, 32, 8, False),  # native prefill boundary
        (4, 128, 16, 8, 8, False),
        (1, 128, 16, 2, 8, False),
        (4, 64, 16, 8, 4, False),  # mixed head dimensions use another path
    ],
)
def test_hcu_fa_direct_pa_admission_matches_vendor(
    monkeypatch, layout, max_q, page_size, qheads, total_q, value_dim, expected,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    native_shape = (2, page_size) if layout == "bhsd" else (page_size, 2)
    kwargs = dict(
        q=torch.zeros(total_q, qheads, 8),
        k=torch.zeros(3, *native_shape, 8),
        v=torch.zeros(3, *native_shape, value_dim),
        cu_seqlens_q=torch.tensor([0, max_q, total_q], dtype=torch.int32),
        max_seqlen_q=max_q,
        block_table=torch.zeros(2, 2, dtype=torch.int32), layout=layout,
    )
    assert fa_utils._uses_direct_paged_attention(kwargs) is expected
    if not expected:
        seen = {}

        def vendor(**arguments):
            seen.update(arguments)
            return "native"

        assert fa_utils.run_paged_attention(vendor, kwargs) == "native"
        for name, value in kwargs.items():
            assert seen[name] is value


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("max_q", [1, 4, 32])
@pytest.mark.parametrize("quantized_query", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
def test_hcu_fa_e4m3_d256_keeps_strided_cache_and_applies_descales(
    monkeypatch, layout, max_q, quantized_query, with_out,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    blocks, heads, page, dim, batch = 3, 4, 64, 256, 2
    native_shape = (heads, page, dim) if layout == "HND" else (page, heads, dim)
    backing = torch.zeros(blocks, 2, *native_shape).to(torch.float8_e4m3fn)
    logical = backing.permute(0, 1, 3, 2, 4) if layout == "HND" else backing
    key, value = logical.unbind(1)
    qdtype = torch.float8_e4m3fn if quantized_query else torch.bfloat16
    query = torch.zeros(batch * max_q, 24, dim).to(qdtype)
    output = torch.empty(batch * max_q, 24, dim * 2, dtype=torch.bfloat16)[..., ::2]
    if not with_out:
        output = None
    cuq = torch.arange(batch + 1, dtype=torch.int32) * max_q
    lengths = torch.tensor([64, 128], dtype=torch.int32)
    table = torch.tensor([[2, 1], [0, 2]], dtype=torch.int32)
    kscale = torch.tensor([0.5])
    vscale = torch.tensor([0.25])
    seen = {}

    def unified_attention(**arguments):
        seen.update(arguments)
        arguments["out"].fill_(7)

    stub = ModuleType("vllm.v1.attention.ops.triton_unified_attention")
    stub.unified_attention = unified_attention
    monkeypatch.setitem(sys.modules, stub.__name__, stub)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        raise AssertionError("unqualified D256/KV4 E4M3 geometry reached native PA")

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=query, k=key, v=value, out=output,
        cu_seqlens_q=cuq, seqused_k=lengths, block_table=table,
        max_seqlen_q=max_q, max_seqlen_k=128, causal=True,
        q_descale=torch.tensor([1.0]) if quantized_query else None,
        k_descale=kscale.expand(batch, heads),
        v_descale=vscale.expand(batch, heads),
    )
    if with_out:
        assert result is output
    assert result.dtype == torch.bfloat16
    torch.testing.assert_close(result, torch.full_like(result, 7))
    assert seen["k"].stride() == key.stride()
    assert seen["v"].stride() == value.stride()
    assert seen["k"].data_ptr() == key.data_ptr()
    assert seen["v"].data_ptr() == value.data_ptr()
    assert seen["block_table"] is table
    assert seen["max_seqlen_q"] == max_q
    assert seen["kv_quant_mode"] == 1  # FP8_PER_TENSOR
    assert seen["k_descale"].data_ptr() == kscale.data_ptr()
    assert seen["v_descale"].data_ptr() == vscale.data_ptr()
    assert seen["q"].dtype == torch.bfloat16
    if quantized_query:
        assert seen["q_descale"] is None
    assert seen["out"].dtype == torch.bfloat16
    assert seen["out"].is_contiguous()


@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("query_dtype", [
    torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2,
])
def test_hcu_fa_native_pa_folds_scalar_descales_without_cache_copy(
    monkeypatch, cache_dtype, query_dtype,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    storage = torch.zeros(3, 2, 2, 64, 128).to(cache_dtype)
    key, value = storage.unbind(1)
    query = torch.full((2, 4, 128), 0.5).to(query_dtype)
    output = torch.empty(2, 4, 256, dtype=torch.bfloat16)[..., ::2]
    quantized_q = query_dtype != torch.bfloat16
    qscale = torch.tensor([0.75]) if quantized_q else None
    kscale, vscale = torch.tensor([0.5]), torch.tensor([0.25])
    tail = torch.ones(1)

    def vendor(**arguments):
        expected = 0.5 * (0.75 if quantized_q else 1.0) * 0.5
        assert arguments["q"].dtype == torch.bfloat16
        torch.testing.assert_close(arguments["q"],
                                   torch.full_like(arguments["q"], expected))
        for name in ("q_descale", "k_descale", "v_descale"):
            assert arguments[name] is None
        assert arguments["k"].data_ptr() == key.data_ptr()
        assert arguments["v"].data_ptr() == value.data_ptr()
        arguments["out"].fill_(4)
        return arguments["out"], tail

    result = fa_utils.run_paged_attention(vendor, dict(
        q=query, k=key, v=value, out=output,
        block_table=torch.tensor([[2, 1], [1, 0]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_seqlen_q=1, layout="bhsd",
        q_descale=qscale, k_descale=kscale, v_descale=vscale,
    ))
    assert result[0] is output
    assert result[1] is tail
    torch.testing.assert_close(output, torch.ones_like(output))


@pytest.mark.parametrize("device,scale_device", [
    ("cpu", "cpu"),
    pytest.param("cuda", "cuda", marks=pytest.mark.hcu),
    pytest.param("cuda", "cpu", marks=pytest.mark.hcu),
])
@pytest.mark.parametrize("dtype,value,scale", [
    (torch.bfloat16, 1.5, 1.003),
    (torch.float16, 60000.0, 1e-8),
])
def test_hcu_fa_native_pa_preserves_fp32_v_descale(
    monkeypatch, device, scale_device, dtype, value, scale,
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires a device tensor for the native multiplication")
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    key, val = torch.empty(2, 1, 64, 2, 128, dtype=torch.float8_e5m2, device=device).unbind(0)
    query = torch.empty(1, 4, 128, dtype=dtype, device=device)
    output = torch.full_like(query, value)
    vscale = torch.tensor(scale, dtype=torch.float32, device=scale_device)
    expected = (output.float() * vscale).to(dtype)

    def checked_mul(factor):
        # CPU scalar kernels can hide the rounding seen with device tensors.
        assert torch.result_type(output, factor) == torch.float32
        return torch.Tensor.mul_(output, factor)

    def vendor(**kwargs):
        assert kwargs["v_descale"] is None
        return output

    if device == "cpu":
        monkeypatch.setattr(output, "mul_", checked_mul)
    result = fa.run_paged_attention(vendor, dict(
        q=query, k=key, v=val, max_seqlen_q=1, v_descale=vscale,
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=device),
    ))
    assert result is output
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def test_hcu_fa_oversized_virtual_pages_use_stride_aware_fallback(monkeypatch):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    # Meta tensors exercise the real >2-GiB span without allocating GPU/CPU RAM.
    storage = torch.empty(65540, 2, 2, 64, 128, device="meta",
                          dtype=torch.float8_e4m3fn)
    key, value = storage.unbind(1)
    kwargs = dict(
        q=torch.empty(1, 2, 128, device="meta"), k=key, v=value,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        max_seqlen_q=1, layout="bhsd",
    )
    seen = {}

    def fallback(arguments):
        seen.update(arguments)
        return "stride-aware"

    monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention", fallback)

    def vendor(**arguments):
        raise AssertionError("oversized virtual cache reached signed-32-bit PA")

    assert fa_utils.run_paged_attention(vendor, kwargs) == "stride-aware"
    assert seen["k"] is key
    assert seen["v"] is value
    assert seen["block_table"] is kwargs["block_table"]


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("qualified,enabled", [(False, True), (True, False), (True, True)])
def test_qualified_legacy_e5m2_pa_preserves_real_pages(monkeypatch, layout, qualified, enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if enabled:
        monkeypatch.setenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", "1")
    else:
        monkeypatch.delenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", raising=False)
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    shape = (2, 64, 256) if layout == "bhsd" else (64, 2, 256)
    key, value = torch.empty(44055, 2, *shape, device="meta", dtype=torch.float8_e5m2).unbind(1)
    query = torch.empty(2, 16, 256, device="meta", dtype=torch.bfloat16)
    table = torch.tensor([[40007], [40001]], dtype=torch.int32)
    arguments = dict(q=query, k=key, v=value, layout=layout, block_table=table,
                     cu_seqlens_q=torch.arange(3, dtype=torch.int32),
                     seqused_k=torch.empty(2, device="meta", dtype=torch.int32),
                     max_seqlen_q=1, max_seqlen_k=64, causal=True)
    calls = []

    def native(**kwargs):
        assert kwargs["k"] is key and kwargs["v"] is value
        assert kwargs["block_table"] is table
        calls.append("native")
        return query

    monkeypatch.setattr(fa_utils, "_flash_attn_varlen_func", native)
    monkeypatch.setattr(fa_utils, "supports_legacy_strided_e5m2_pa", lambda device: qualified)
    monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention", lambda kwargs: "fallback")
    result = fa_utils.run_paged_attention(native, arguments)
    if qualified and enabled:
        assert result is query
        assert calls == ["native"]
    else:
        assert result == "fallback"
        assert calls == []

    # An LSE consumer must still use the bounded gather composition.
    monkeypatch.setattr(fa_utils, "_run_gathered_paged_attention_with_lse",
                        lambda vendor, kwargs: "gathered-lse")
    assert fa_utils.run_paged_attention(native, dict(arguments, return_softmax_lse=True)) == "gathered-lse"


@pytest.mark.parametrize("version,arch,expected", [
    ("2.8.4+dtk2610.torch2110.2611140208.g38948d", "gfx936:sramecc+:xnack-", True),
    ("2.8.4+dtk2610.torch2110.2611140208.g38948d", "gfx938", False),
    ("2.8.4+dtk2610.torch2110.2611272153.gece162", "gfx936", False),
    ("2.8.4", "gfx936", False),
    (None, "gfx936", False),
])
def test_legacy_pa_capability_is_build_and_arch_specific(monkeypatch, version, arch, expected):
    from vllm_hcu.v1.attention import _flash_attn_compat as compat

    real_version = compat.importlib_metadata.version

    def installed(name):
        if name != "flash_attn":
            return real_version(name)
        if version is None:
            raise compat.importlib_metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(compat.importlib_metadata, "version", installed)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(gcnArchName=arch))
    compat.supports_legacy_strided_e5m2_pa.cache_clear()
    try:
        assert compat.supports_legacy_strided_e5m2_pa(torch.device("cuda:0")) is expected
        assert not compat.supports_legacy_strided_e5m2_pa(torch.device("cpu"))
    finally:
        compat.supports_legacy_strided_e5m2_pa.cache_clear()


@pytest.mark.parametrize("blocks,expected", [(65535, True), (65536, False)])
def test_legacy_pa_keeps_larger_unqualified_spans_guarded(monkeypatch, blocks, expected):
    monkeypatch.setenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    key, value = torch.empty(blocks, 2, 2, 64, 256, device="meta",
                             dtype=torch.float8_e5m2).unbind(1)
    arguments = dict(q=torch.empty(2, 16, 256, device="meta", dtype=torch.bfloat16),
                     k=key, v=value, layout="bhsd", max_seqlen_q=1, causal=True,
                     seqused_k=torch.empty(2, device="meta", dtype=torch.int32))
    monkeypatch.setattr(fa_utils, "supports_legacy_strided_e5m2_pa", lambda device: True)
    assert fa_utils._can_use_legacy_strided_e5m2_pa(
        fa_utils._flash_attn_varlen_func, arguments,
    ) is expected


def test_hcu_fa_boundary_uses_bshd_compat_view_for_hnd_128_pages(monkeypatch):
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch, kv_cache_layout="HND",
    )
    physical = torch.linspace(-2, 2, 3 * 2 * 128 * 8).reshape(3, 2, 128, 8)
    logical = physical.transpose(1, 2)

    def vendor(q, k, v, layout="bshd"):
        return k, v, layout

    actual_key, actual_value, actual_layout = fa_utils._with_kv_cache_layout(
        vendor, "probe"
    )(q=None, k=logical, v=logical)

    assert actual_layout == "bshd"
    assert actual_key.shape == logical.shape
    assert actual_value.shape == logical.shape
    assert actual_key.stride() == logical.stride()
    assert actual_value.stride() == logical.stride()
    assert actual_key.data_ptr() == physical.data_ptr()
    assert actual_value.data_ptr() == physical.data_ptr()


def test_hcu_fa_boundary_supplies_global_descales_for_hnd_128_fp8_cache(
    monkeypatch,
):
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch, kv_cache_layout="HND",
    )
    logical = torch.zeros(
        3, 2, 128, 8, dtype=torch.float8_e5m2
    ).transpose(1, 2)
    k_descale = torch.tensor(0.25).expand(3, 2)
    v_descale = torch.tensor(0.75).expand(3, 2)

    def vendor(
        q,
        k,
        v,
        layout="bshd",
        q_descale=None,
        k_descale=None,
        v_descale=None,
    ):
        return layout, q_descale, k_descale, v_descale

    layout, q_descale, actual_k_descale, actual_v_descale = (
        fa_utils._with_kv_cache_layout(vendor, "probe")(
            q=torch.zeros(1, 4, 8),
            k=logical,
            v=logical,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    )

    assert layout == "bshd"
    torch.testing.assert_close(q_descale, torch.ones(1))
    torch.testing.assert_close(actual_k_descale, torch.tensor([0.25]))
    torch.testing.assert_close(actual_v_descale, torch.tensor([0.75]))
    assert q_descale.numel() == 1
    assert actual_k_descale.numel() == 1
    assert actual_v_descale.numel() == 1
    assert actual_k_descale.untyped_storage().data_ptr() == (
        k_descale.untyped_storage().data_ptr()
    )
    assert actual_v_descale.untyped_storage().data_ptr() == (
        v_descale.untyped_storage().data_ptr()
    )


def test_hcu_fa_boundary_preserves_nonpaged_kv_axes(monkeypatch):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    key = torch.zeros(64, 2, 8)
    value = torch.ones_like(key)

    def vendor(q, k, v, *, layout="bshd"):
        return k, v

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=None, k=key, v=value,
    )
    assert result[0] is key
    assert result[1] is value


def test_hcu_cache_layout_survives_worker_initialization_context(monkeypatch):
    from vllm.config import CacheConfig, set_current_vllm_config
    from vllm_hcu.v1.attention import kv_cache_layout as layouts

    monkeypatch.setattr(layouts, "_worker_kv_cache_layout", None, raising=False)
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "NHD")
    cache = CacheConfig()
    cache.kv_cache_layout = "LBHNC"
    with set_current_vllm_config(SimpleNamespace(cache_config=cache)):
        assert layouts.get_kv_cache_layout() == "HND"
    # Worker forwards and Graph capture do not require a global config context.
    with set_current_vllm_config(None):
        assert layouts.get_kv_cache_layout() == "HND"


def test_hcu_cache_layout_uses_new_resolved_worker_config(monkeypatch):
    from vllm.config import CacheConfig, set_current_vllm_config
    from vllm_hcu.v1.attention import kv_cache_layout as layouts

    monkeypatch.setattr(layouts, "_worker_kv_cache_layout", None, raising=False)
    for resolved, expected in (("LBHNC", "HND"), ("LBNHC", "NHD")):
        cache = CacheConfig()
        cache.kv_cache_layout = resolved
        with set_current_vllm_config(SimpleNamespace(cache_config=cache)):
            assert layouts.get_kv_cache_layout() == expected
        with set_current_vllm_config(None):
            assert layouts.get_kv_cache_layout() == expected


def test_hcu_cache_layout_does_not_latch_an_unresolved_default(monkeypatch):
    from vllm.config import CacheConfig, set_current_vllm_config
    from vllm_hcu.v1.attention import kv_cache_layout as layouts

    monkeypatch.setattr(layouts, "_worker_kv_cache_layout", None, raising=False)
    cache = CacheConfig()
    with set_current_vllm_config(SimpleNamespace(cache_config=cache)):
        assert layouts.get_kv_cache_layout() == "NHD"
        cache.kv_cache_layout = "LBHNC"
        assert layouts.get_kv_cache_layout() == "HND"
    with set_current_vllm_config(SimpleNamespace(cache_config=CacheConfig())):
        assert layouts.get_kv_cache_layout() == "NHD"
    with set_current_vllm_config(None):
        assert layouts.get_kv_cache_layout() == "HND"


def test_pp_size_one_ignores_invalid_manual_partition(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[int, int, int]] = []

    def get_pp_indices(num_hidden_layers: int, pp_rank: int, pp_size: int):
        calls.append((num_hidden_layers, pp_rank, pp_size))
        raise ValueError("invalid VLLM_PP_LAYER_PARTITION")

    module = ModuleType(patch_distributed_utils.TARGET_MODULE)
    module.get_pp_indices = get_pp_indices

    assert patch_distributed_utils.apply_to_module(module) is True
    assert patch_distributed_utils.apply_to_module(module) is False
    assert module.get_pp_indices(61, 0, 1) == (0, 61)
    assert calls == []
    with pytest.raises(ValueError, match="invalid VLLM_PP_LAYER_PARTITION"):
        module.get_pp_indices(61, 0, 2)
    assert calls == [(61, 0, 2)]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (None, "varlen"),
        ("VLLM_HCU_USE_FLASH_ATTN", "classic"),
        ("VLLM_HCU_USE_FLASH_ATTN_UNIFIED", "cutlass"),
        ("VLLM_HCU_USE_FLASH_ATTN_VARLEN", "varlen"),
    ],
)
def test_flash_attention_mode_legacy_priority_and_default(
    monkeypatch: pytest.MonkeyPatch, name: str | None, expected: str
):
    for variable in (
        "VLLM_HCU_USE_FLASH_ATTN",
        "VLLM_HCU_USE_FLASH_ATTN_UNIFIED",
        "VLLM_HCU_USE_FLASH_ATTN_VARLEN",
    ):
        monkeypatch.delenv(variable, raising=False)
    if name is not None:
        monkeypatch.setenv(name, "1")
    assert hcu_envs.resolve_hcu_flash_attn_mode(None) == expected


def test_explicit_flash_attention_mode_wins_over_legacy_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VLLM_HCU_USE_FLASH_ATTN", "1")
    assert hcu_envs.resolve_hcu_flash_attn_mode("unified") == "cutlass"


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({"hcu_flash_attn_mode": 1}, TypeError),
        ({"hcu_flash_attn_mode": "custom"}, ValueError),
        ({"hcu_flash_attn_mode": "future"}, ValueError),
    ],
)
def test_platform_flash_attention_mode_rejects_invalid_sidecar(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
    error: type[Exception],
):
    import torch
    import vllm.config as vllm_config_module

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: type("Properties", (), {"gcnArchName": "gfx936"})(),
    )
    import vllm_hcu.platforms.hcu as hcu_module

    monkeypatch.setattr(
        vllm_config_module,
        "get_current_vllm_config_or_none",
        lambda: {"additional_config": {"hcu": payload}},
    )
    with pytest.raises(error):
        hcu_module.get_hcu_flash_attn_mode()


@pytest.mark.parametrize(
    ("mode", "expected_shape", "expected_block_dim"),
    [
        ("cutlass", (3, 2, 64, 4, 128), 0),
        ("classic", (3, 2, 64, 4, 128), 0),
        ("varlen", (3, 2, 64, 4, 128), 0),
    ],
)
def test_flash_attention_kv_cache_contract_follows_resolved_mode(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_shape: object,
    expected_block_dim: int,
):
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: mode)
    monkeypatch.setattr(flash_attn, "get_kv_cache_layout", lambda: "NHD")
    backend = flash_attn.HcuFlashAttentionBackend

    assert backend.get_kv_cache_shape(3, 64, 4, 128) == expected_shape
    assert backend.get_kv_cache_block_dim(64, 4, 128) == expected_block_dim
    assert backend.get_kv_cache_stride_order() == (0, 1, 2, 3, 4)
    assert backend.get_kv_cache_stride_order(True) == (1, 0, 2, 3, 4, 5)


@pytest.mark.parametrize(
    ("mode", "expected_block_size"),
    [
        ("varlen", 64),
        ("cutlass", 64),
        ("classic", 128),
    ],
)
def test_flash_attention_prefers_vendor_kernel_page_size(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_block_size: int,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    backend = flash_attn.HcuFlashAttentionBackend

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: mode)
    monkeypatch.setattr(
        backend,
        "get_supported_kernel_block_sizes",
        staticmethod(lambda: [16]),
    )

    assert backend.get_preferred_block_size(16) == expected_block_size


@pytest.mark.parametrize("mode", ["varlen", "cutlass", "classic"])
def test_flash_attention_kernel_block_sizes_do_not_require_current_config(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """KV-cache planning queries this outside model-construction context."""

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    backend = flash_attn.HcuFlashAttentionBackend

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: mode)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)

    sizes = backend.get_supported_kernel_block_sizes()

    assert len(sizes) == 1
    if mode in ("varlen", "cutlass"):
        assert sizes == [64]
    else:
        assert isinstance(sizes[0], flash_attn.MultipleOf)
        assert sizes[0].base == 16


@pytest.mark.parametrize(
    ("mode", "expected_kernel_block_size"),
    [("varlen", 64), ("cutlass", 64), ("classic", 128)],
)
def test_hybrid_flash_attention_splits_manager_pages_to_vendor_kernel_size(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_kernel_block_size: int,
) -> None:
    from vllm.v1.worker.utils import select_common_block_size

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    backend = flash_attn.HcuFlashAttentionBackend
    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: mode)
    monkeypatch.setattr(
        flash_attn,
        "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(is_hybrid=True),
            cache_config=SimpleNamespace(
                mamba_ssm_cache_dtype="float32",
                mamba_cache_dtype="float32",
            ),
        ),
    )

    assert select_common_block_size(2176, [backend]) == expected_kernel_block_size


def test_cutlass_block_first_hnd_stride_contract(
    monkeypatch: pytest.MonkeyPatch,
):
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "cutlass")
    monkeypatch.setattr(flash_attn, "get_kv_cache_layout", lambda: "HND")
    backend = flash_attn.HcuFlashAttentionBackend

    assert backend.get_kv_cache_shape(3, 64, 4, 128) == (3, 2, 64, 4, 128)
    assert backend.get_kv_cache_block_dim(64, 4, 128) == 0
    assert backend.get_kv_cache_stride_order() == (0, 1, 3, 2, 4)
    assert backend.get_kv_cache_stride_order(True) == (1, 4, 0, 2, 3, 5)


def test_flash_attention_splits_vendor_and_official_main_kv_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)

    vendor = torch.arange(3 * 2 * 4 * 5 * 8).reshape(3, 2, 4, 5, 8)
    vendor_key, vendor_value = flash_attn._split_kv_cache(vendor, 8)
    assert torch.equal(vendor_key, vendor[:, 0])
    assert torch.equal(vendor_value, vendor[:, 1])

    transitional = torch.arange(2 * 3 * 4 * 5 * 8).reshape(2, 3, 4, 5, 8)
    transitional_key, transitional_value = flash_attn._split_kv_cache(
        transitional, 8
    )
    assert torch.equal(transitional_key, transitional[0])
    assert torch.equal(transitional_value, transitional[1])

    nhd_storage = torch.arange(3 * 5 * 4 * 16).reshape(3, 5, 4, 16)
    official_nhd = nhd_storage.transpose(1, 2)
    nhd_key, nhd_value = flash_attn._split_kv_cache(official_nhd, 8)
    assert torch.equal(nhd_key, nhd_storage[..., :8])
    assert torch.equal(nhd_value, nhd_storage[..., 8:])
    assert nhd_key.stride() == nhd_storage.stride()
    assert nhd_value.stride() == nhd_storage.stride()

    singleton_storage = torch.arange(3 * 5 * 1 * 16).reshape(3, 5, 1, 16)
    singleton_official = singleton_storage.transpose(1, 2)
    singleton_key, singleton_value = flash_attn._split_kv_cache(
        singleton_official, 8
    )
    assert singleton_official.stride(1) == singleton_official.stride(2)
    assert singleton_key.shape == (3, 5, 1, 8)
    assert singleton_value.shape == (3, 5, 1, 8)

    official_hnd = torch.arange(3 * 4 * 5 * 16).reshape(3, 4, 5, 16)
    hnd_key, hnd_value = flash_attn._split_kv_cache(official_hnd, 8)
    assert torch.equal(hnd_key, official_hnd[..., :8].transpose(1, 2))
    assert torch.equal(hnd_value, official_hnd[..., 8:].transpose(1, 2))
    assert hnd_key.shape == (3, 5, 4, 8)
    assert hnd_value.shape == (3, 5, 4, 8)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_flash_cache_writer_dispatches_by_physical_layout(
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    calls: list[tuple[str, tuple[object, ...]]] = []
    aiter_cache_module = ModuleType("aiter.ops.cache")
    aiter_cache_module.reshape_and_cache_flash = (
        lambda *args: calls.append(("aiter", args))
    )
    monkeypatch.setitem(sys.modules, "aiter.ops.cache", aiter_cache_module)

    triton_module_name = (
        "vllm.v1.attention.ops.triton_reshape_and_cache_flash"
    )
    triton_module = ModuleType(triton_module_name)
    triton_module.triton_reshape_and_cache_flash = (
        lambda *args: calls.append(("triton", args))
    )
    monkeypatch.setitem(sys.modules, triton_module_name, triton_module)
    monkeypatch.setattr(
        torch.ops.hcu_ops,
        "reshape_and_cache_flash",
        lambda *args: calls.append(("hcu", args)),
        raising=False,
    )

    key = torch.zeros(2, 1, 8)
    value = torch.ones_like(key)
    if layout == "HND":
        key_cache = torch.empty(3, 2, 4, 8).permute(0, 2, 1, 3)
        value_cache = torch.empty(3, 2, 4, 8).permute(0, 2, 1, 3)
    else:
        key_cache = torch.empty(3, 4, 2, 8)
        value_cache = torch.empty_like(key_cache)
    slots = torch.tensor([0, 5])
    scale = torch.tensor(1.0)
    fa_utils.reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slots,
        "auto",
        scale,
        scale,
    )

    assert len(calls) == 1
    assert calls[0][0] == "hcu"
    assert calls[0][1][:5] == (key, value, key_cache, value_cache, slots)


def test_flash_cache_writer_loads_hcu_extension_before_native_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout="NHD",
    )
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    calls: list[tuple[object, ...]] = []
    loaded_modules: list[str] = []
    hcu_namespace = SimpleNamespace()
    monkeypatch.setattr(
        fa_utils,
        "torch",
        SimpleNamespace(ops=SimpleNamespace(hcu_ops=hcu_namespace)),
    )
    real_import_module = importlib.import_module

    def import_module_for_test(name: str, package: str | None = None):
        if name == "vllm_hcu.hcu_ops":
            loaded_modules.append(name)
            hcu_namespace.reshape_and_cache_flash = (
                lambda *args: calls.append(args)
            )
            return sys.modules[name]
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module_for_test)

    tensor = torch.zeros(1, 1, 8)
    cache = torch.zeros(1, 1, 1, 8)
    slots = torch.tensor([0])
    scale = torch.tensor(1.0)
    fa_utils.reshape_and_cache_flash(
        tensor,
        tensor,
        cache,
        cache,
        slots,
        "auto",
        scale,
        scale,
    )

    assert loaded_modules == ["vllm_hcu.hcu_ops"]
    assert len(calls) == 1


def test_flash_cache_writer_reports_missing_native_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout="NHD",
    )
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(
        fa_utils,
        "torch",
        SimpleNamespace(
            ops=SimpleNamespace(hcu_ops=SimpleNamespace()),
        ),
    )

    tensor = torch.zeros(1, 1, 8)
    cache = torch.zeros(1, 1, 1, 8)
    slots = torch.tensor([0])
    scale = torch.tensor(1.0)
    with pytest.raises(
        RuntimeError,
        match=r"torch\.ops\.hcu_ops\.reshape_and_cache_flash.*rebuild or reinstall",
    ):
        fa_utils.reshape_and_cache_flash(
            tensor,
            tensor,
            cache,
            cache,
            slots,
            "auto",
            scale,
            scale,
        )


def test_flash_cache_writer_uses_triton_when_custom_ops_master_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout="HND",
    )
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.delitem(sys.modules, "vllm_hcu.hcu_ops", raising=False)

    calls: list[tuple[object, ...]] = []

    def reject_native_writer(*args: object) -> None:
        del args
        pytest.fail("custom-op master-off path called the native HCU writer")

    monkeypatch.setattr(
        fa_utils,
        "torch",
        SimpleNamespace(
            ops=SimpleNamespace(
                hcu_ops=SimpleNamespace(
                    reshape_and_cache_flash=reject_native_writer,
                )
            )
        ),
    )
    triton_module_name = (
        "vllm.v1.attention.ops.triton_reshape_and_cache_flash"
    )
    triton_module = ModuleType(triton_module_name)
    triton_module.triton_reshape_and_cache_flash = (
        lambda *args: calls.append(args)
    )
    monkeypatch.setitem(sys.modules, triton_module_name, triton_module)

    tensor = torch.zeros(1, 1, 8)
    cache = torch.zeros(1, 1, 1, 8)
    slots = torch.tensor([0])
    scale = torch.tensor(1.0)
    fa_utils.reshape_and_cache_flash(
        tensor,
        tensor,
        cache,
        cache,
        slots,
        "bfloat16",
        scale,
        scale,
    )

    assert len(calls) == 1
    assert calls[0][5] == "auto"
    assert "vllm_hcu.hcu_ops" not in sys.modules


@pytest.mark.parametrize(
    ("requested_dtype", "operator_dtype"),
    [
        ("bfloat16", "auto"),
        ("float16", "auto"),
        ("fp8_e5m2", "fp8_e5m2"),
    ],
)
def test_flash_cache_writer_normalizes_explicit_unquantized_dtype(
    monkeypatch: pytest.MonkeyPatch,
    requested_dtype: str,
    operator_dtype: str,
) -> None:
    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout="NHD",
    )
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        torch.ops.hcu_ops,
        "reshape_and_cache_flash",
        lambda *args: calls.append(args),
        raising=False,
    )

    tensor = torch.zeros(1, 1, 8)
    cache = torch.zeros(1, 1, 1, 8)
    slots = torch.tensor([0])
    scale = torch.tensor(1.0)
    fa_utils.reshape_and_cache_flash(
        tensor,
        tensor,
        cache,
        cache,
        slots,
        requested_dtype,
        scale,
        scale,
    )

    assert len(calls) == 1
    assert calls[0][5] == operator_dtype


def test_hcu_flash_attention_mm_prefix_is_explicitly_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    backend = flash_attn.HcuFlashAttentionBackend

    assert backend.supports_mm_prefix() is False
    reason = backend.supports_combination(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=64,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=True,
        device_capability=flash_attn.DeviceCapability(9, 0),
    )
    assert reason is not None and "mm_prefix" in reason


def test_hcu_flash_attention_accepts_e5m2_sliding_window_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejecting this contract prevents Step-3.7 from constructing layers."""

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    backend = flash_attn.HcuFlashAttentionBackend

    reasons = backend.validate_configuration(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8_e5m2",
        block_size=None,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=flash_attn.DeviceCapability(9, 0),
        attn_type=flash_attn.AttentionType.DECODER,
        has_sliding_window=True,
    )

    assert reasons == []


def test_hcu_flash_attention_rswa_is_explicitly_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    config = SimpleNamespace(model_config=SimpleNamespace(rswa_window=128))

    with pytest.raises(NotImplementedError, match="R-SWA"):
        flash_attn.FlashAttentionMetadataBuilder(
            None,
            [],
            config,
            torch.device("cpu"),
        )


def _bare_flash_attention_builder(flash_attn, *, sliding_window: int = 32):
    builder = object.__new__(flash_attn.FlashAttentionMetadataBuilder)
    builder.aot_schedule = True
    builder.aot_sliding_window = (sliding_window - 1, 0)
    builder.cache_config = SimpleNamespace(cache_dtype="auto")
    builder.kv_cache_dtype = torch.float16
    builder.num_heads_q = 4
    builder.num_heads_kv = 2
    builder.headdim = 64
    builder.block_size = 64
    builder.dcp_world_size = 1
    builder.use_full_cuda_graph = False
    builder.max_cudagraph_size = None
    builder.max_num_splits = 0
    builder.device = torch.device("cpu")
    builder.kv_cache_spec = SimpleNamespace(sliding_window=sliding_window)
    return builder


def test_gqa_pcp_plan_reaches_flash_attention_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping the per-step plan makes FlashAttention read local-row metadata."""

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    plan = object()

    metadata = builder.build(
        common_prefix_len=0,
        common_attn_metadata=_common_attention_metadata(causal=True),
        pcp_plan=plan,
    )

    assert flash_attn.FlashAttentionImpl.supports_pcp is True
    assert metadata.pcp_plan is plan


def _common_attention_metadata(*, causal: bool | torch.Tensor):
    return SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=4,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_table_tensor=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        causal=causal,
    )


@pytest.mark.parametrize(
    ("causal", "expected_window"),
    [(True, (31, 0)), (False, (31, 31))],
)
def test_hcu_flash_attention_aligns_aot_and_forward_window_semantics(
    monkeypatch: pytest.MonkeyPatch,
    causal: bool,
    expected_window: tuple[int, int],
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    scheduler_calls: list[dict[str, object]] = []

    def get_scheduler_metadata(**kwargs):
        scheduler_calls.append(kwargs)
        return torch.zeros(1, dtype=torch.int32)

    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", get_scheduler_metadata)

    metadata = builder.build(
        0,
        _common_attention_metadata(causal=causal),
    )

    assert scheduler_calls[0]["window_size"] == expected_window
    assert metadata.sliding_window == expected_window


def test_hcu_flash_attention_rejects_per_request_causal_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)

    with pytest.raises(NotImplementedError, match="Per-request causal masks"):
        builder.build(
            0,
            _common_attention_metadata(
                causal=torch.tensor([True], dtype=torch.bool),
            ),
        )


@pytest.mark.parametrize(
    ("metadata_window", "fallback_window", "causal", "expected"),
    [
        (None, (7, 0), True, [7, 0]),
        (None, (7, 0), False, [7, 7]),
        ((31, 31), (7, 0), True, [31, 31]),
        (None, (-1, -1), False, [-1, -1]),
        (None, None, False, None),
    ],
)
def test_hcu_flash_attention_resolves_native_window_for_each_causal_mode(
    monkeypatch: pytest.MonkeyPatch,
    metadata_window: tuple[int, int] | None,
    fallback_window: tuple[int, int] | None,
    causal: bool,
    expected: list[int] | None,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)

    assert (
        flash_attn._get_native_sliding_window(
            metadata_window,
            fallback_window,
            causal,
        )
        == expected
    )


@pytest.mark.parametrize("attn_type_name", ["ENCODER", "ENCODER_ONLY"])
def test_hcu_flash_attention_encoder_window_is_symmetric(
    monkeypatch: pytest.MonkeyPatch,
    attn_type_name: str,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(
        flash_attn,
        "flash_attn_supports_quant_query_input",
        lambda: False,
    )
    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "classic")

    impl = flash_attn.FlashAttentionImpl(
        num_heads=1,
        head_size=64,
        scale=1.0,
        num_kv_heads=1,
        alibi_slopes=None,
        sliding_window=8,
        kv_cache_dtype="auto",
        attn_type=getattr(flash_attn.AttentionType, attn_type_name),
    )

    assert impl.sliding_window == (7, 7)


def test_hcu_flash_attention_backend_rejects_pcp_with_dcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The attention backend must fail closed if config validation is bypassed."""

    from vllm.distributed import parallel_state

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(
        parallel_state,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    monkeypatch.setattr(
        parallel_state,
        "get_dcp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=0),
    )
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(
        flash_attn,
        "flash_attn_supports_quant_query_input",
        lambda: False,
    )
    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "classic")

    with pytest.raises(ValueError, match="does not support decode context"):
        flash_attn.FlashAttentionImpl(
            num_heads=1,
            head_size=64,
            scale=1.0,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
        )


@pytest.mark.parametrize(
    ("metadata_window", "expected_window"),
    [(None, [7, 0]), ((31, 31), [31, 31])],
)
def test_hcu_flash_attention_forward_uses_metadata_window_with_fallback(
    monkeypatch: pytest.MonkeyPatch,
    metadata_window: tuple[int, int] | None,
    expected_window: list[int],
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    impl.vllm_flash_attn_version = 3
    impl.attn_type = flash_attn.AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.num_kv_heads = 1
    impl.supports_quant_query_input = False
    impl.dcp_world_size = 1
    impl.scale = 1.0
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl.sliding_window = (7, 0)

    calls: list[dict[str, object]] = []

    def native_forward(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "classic")
    monkeypatch.setattr(
        flash_attn,
        "canonicalize_singleton_dim_strides",
        lambda tensor: tensor,
    )
    monkeypatch.setattr(flash_attn, "hg_flash_attn_varlen_func", native_forward)

    metadata = SimpleNamespace(
        num_actual_tokens=1,
        use_cascade=False,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        scheduler_metadata=None,
        causal=True,
        sliding_window=metadata_window,
    )
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.0),
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
    )
    query = torch.zeros(1, 1, 2)

    impl.forward(
        layer,
        query,
        query,
        query,
        torch.zeros(1, 2, 1, 1, 2),
        metadata,
        torch.empty_like(query),
    )

    assert calls[0]["window_size"] == expected_window


@pytest.mark.parametrize(
    ("kv_cache_layout", "expected_fa_layout"),
    [("HND", "bhsd"), ("NHD", "bshd")],
)
def test_hcu_flash_attention_varlen_mode_routes_layout_to_native_interface(
    monkeypatch: pytest.MonkeyPatch,
    kv_cache_layout: str,
    expected_fa_layout: str,
) -> None:
    _, calls = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout=kv_cache_layout,
    )
    monkeypatch.delitem(
        sys.modules,
        "vllm_hcu.v1.attention.backends.flash_attn",
        raising=False,
    )
    flash_attn = importlib.import_module(
        "vllm_hcu.v1.attention.backends.flash_attn"
    )
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    impl.vllm_flash_attn_version = 3
    impl.attn_type = flash_attn.AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.num_kv_heads = 1
    impl.supports_quant_query_input = False
    impl.dcp_world_size = 1
    impl.scale = 1.0
    impl.alibi_slopes = None
    impl.logits_soft_cap = 0.0
    impl.sinks = None
    impl.sliding_window = (-1, -1)

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "canonicalize_singleton_dim_strides",
        lambda tensor: tensor,
    )
    metadata = SimpleNamespace(
        num_actual_tokens=1,
        use_cascade=False,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        max_query_len=1,
        max_seq_len=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        scheduler_metadata=None,
        causal=True,
        sliding_window=None,
    )
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.0),
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
    )
    query = torch.zeros(1, 1, 2)

    impl.forward(
        layer,
        query,
        query,
        query,
        torch.zeros(1, 2, 1, 1, 2),
        metadata,
        torch.empty_like(query),
    )

    assert len(calls["flash_attn_varlen_func"]) == 1
    assert calls["flash_attn_varlen_func"][0]["layout"] == expected_fa_layout
    assert calls["hg_flash_attn_varlen_func"] == []
    assert calls["varlen_fwd_unified"] == []


@pytest.mark.parametrize(
    "kernel_result",
    [("out", "lse"), ("out", "lse", "attention-probabilities")],
)
def test_hcu_native_varlen_lse_adapter_accepts_two_or_three_results(
    monkeypatch: pytest.MonkeyPatch,
    kernel_result: tuple[str, ...],
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: lambda **kwargs: kernel_result,
    )

    assert flash_attn._call_select_flash_attn_with_lse(q="query") == (
        "out",
        "lse",
    )


def test_hcu_native_varlen_lse_adapter_requests_nonpaged_lse_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    calls: list[dict[str, object]] = []

    def native(**kwargs):
        calls.append(kwargs)
        if not kwargs.get("return_attn_probs"):
            return "out-only"
        return "out", "lse", "attention-probabilities"

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: native,
    )

    assert flash_attn._call_select_flash_attn_with_lse(
        q="query",
        block_table=None,
        return_softmax_lse=True,
    ) == ("out", "lse")
    assert calls == [
        {
            "q": "query",
            "block_table": None,
            "return_softmax_lse": True,
            "return_attn_probs": True,
        }
    ]


def test_hcu_native_varlen_lse_adapter_bypasses_paged_decode_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    calls: list[dict[str, object]] = []

    def native(**kwargs):
        calls.append(kwargs)
        if kwargs["window_size"] == [-1, -1]:
            return "out-only"
        return "out", "lse"

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: native,
    )

    assert flash_attn._call_select_flash_attn_with_lse(
        q="query",
        block_table="paged-cache",
        max_seqlen_k=128,
        window_size=[-1, -1],
        return_softmax_lse=True,
    ) == ("out", "lse")
    assert calls[0]["window_size"] == [128, -1]


def test_hcu_varlen_cascade_consumes_two_value_lse_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    native_calls: list[dict[str, object]] = []
    merge_calls: list[tuple[object, ...]] = []

    def native(**kwargs):
        native_calls.append(kwargs)
        query = kwargs["q"]
        return torch.zeros_like(query), torch.zeros(
            query.shape[-2], query.shape[0]
        )

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: native,
    )
    monkeypatch.setattr(
        flash_attn,
        "merge_attn_states",
        lambda *args: merge_calls.append(args),
    )
    query = torch.zeros(2, 1, 64)
    output = torch.empty_like(query)
    cache = torch.zeros(4, 64, 1, 64)

    flash_attn.cascade_attention(
        output,
        query,
        cache,
        cache,
        cu_query_lens=torch.tensor([0, 1, 2], dtype=torch.int32),
        max_query_len=1,
        cu_prefix_query_lens=torch.tensor([0, 2], dtype=torch.int32),
        prefix_kv_lens=torch.tensor([128], dtype=torch.int32),
        suffix_kv_lens=torch.tensor([64, 64], dtype=torch.int32),
        max_kv_len=192,
        softmax_scale=1.0,
        alibi_slopes=None,
        sliding_window=(-1, -1),
        logits_soft_cap=0.0,
        block_table=torch.tensor([[0, 1, 2], [0, 1, 3]], dtype=torch.int32),
        common_prefix_len=128,
        max_num_splits=0,
        fa_version=3,
    )

    assert len(native_calls) == 2
    assert [call["window_size"] for call in native_calls] == [
        [128, -1],
        [64, -1],
    ]
    assert len(merge_calls) == 1


@pytest.mark.parametrize("oversized_cache", [False, True])
def test_hcu_varlen_dcp_requests_lse_from_paged_and_nonpaged_calls(
    monkeypatch: pytest.MonkeyPatch, oversized_cache: bool,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    native_calls: list[dict[str, object]] = []
    merge_calls: list[tuple[object, ...]] = []

    def native(**kwargs):
        native_calls.append(kwargs)
        if kwargs.get("block_table") is None:
            assert kwargs["return_attn_probs"] is True
        else:
            assert kwargs["window_size"] == [8, -1]
        query = kwargs["q"]
        return torch.zeros_like(query), torch.zeros(
            query.shape[-2], query.shape[0]
        )

    class _DcpGroup:
        @staticmethod
        def all_gather(tensor, dim):
            assert dim == 1
            return tensor

    class _Workspace:
        @staticmethod
        def get_simultaneous(spec):
            shape, dtype = spec
            return (torch.empty(shape, dtype=dtype),)

    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: native,
    )
    monkeypatch.setattr(flash_attn, "get_dcp_group", lambda: _DcpGroup())
    monkeypatch.setattr(
        flash_attn,
        "current_workspace_manager",
        lambda: _Workspace(),
    )
    monkeypatch.setattr(
        flash_attn,
        "merge_attn_states",
        lambda *args: merge_calls.append(args),
    )
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    impl.vllm_flash_attn_version = 3
    impl.num_heads = 2 if oversized_cache else 1
    impl.dcp_world_size = 1
    impl.head_size = 128 if oversized_cache else 64
    impl._dcp_dtype = torch.float32
    impl.scale = 1.0
    impl.alibi_slopes = None
    impl.sliding_window = (-1, -1)
    impl.logits_soft_cap = 0.0
    impl.dcp_combine = lambda out, lse, group, return_lse: (out, lse)
    query = torch.zeros(1, impl.num_heads, impl.head_size)
    cache = torch.zeros(2, 64, 1, 64)
    gathered_calls = []
    if oversized_cache:
        fa_utils = sys.modules[flash_attn.__package__ + ".fa_utils"]
        storage = torch.empty(65540, 2, 64, 2, 128, device="meta",
                              dtype=torch.float8_e4m3fn)
        cache = storage.unbind(1)[0]

        def gathered(vendor, arguments):
            gathered_calls.append(arguments)
            return native(**arguments)

        monkeypatch.setattr(fa_utils, "_run_gathered_paged_attention_with_lse", gathered, raising=False)
        monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention",
                            lambda kwargs: pytest.fail("DCP reached output-only fallback"))
        monkeypatch.setattr(flash_attn, "_select_flash_attn_varlen_func",
                            lambda: lambda **kwargs: fa_utils.run_paged_attention(native, kwargs))
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        sliding_window=None,
        causal=True,
        dcp_context_kv_lens=torch.tensor([8], dtype=torch.int32),
        max_dcp_context_kv_len=8,
        scheduler_metadata=None,
    )

    impl._forward_with_dcp(
        query,
        query,
        query,
        cache,
        cache,
        torch.empty_like(query),
        metadata,
    )

    assert len(native_calls) == 2
    assert native_calls[0]["block_table"] is metadata.block_table
    assert native_calls[1].get("block_table") is None
    assert len(merge_calls) == 1
    assert len(gathered_calls) == int(oversized_cache)


def test_block_first_kv_update_passes_axis_one_views_to_hcu_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    impl.attn_type = flash_attn.AttentionType.DECODER
    impl.kv_cache_dtype = "auto"

    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "cutlass")
    monkeypatch.setattr(
        flash_attn,
        "reshape_and_cache_flash",
        lambda *args: calls.append(args),
    )

    key = torch.zeros(2, 1, 8)
    value = torch.ones_like(key)
    cache = torch.empty(3, 2, 4, 1, 8)
    slots = torch.tensor([0, 5])
    layer = SimpleNamespace(
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
    )

    impl.do_kv_cache_update(layer, key, value, cache, slots)

    assert len(calls) == 1
    writer_key, writer_value, key_cache, value_cache, writer_slots, *_ = calls[0]
    assert writer_key is key
    assert writer_value is value
    assert writer_slots is slots
    expected_key_cache, expected_value_cache = cache.unbind(1)
    assert key_cache.stride() == expected_key_cache.stride()
    assert value_cache.stride() == expected_value_cache.stride()
    assert key_cache.storage_offset() == expected_key_cache.storage_offset()
    assert value_cache.storage_offset() == expected_value_cache.storage_offset()


def test_pcp_kv_update_does_not_retain_gathered_tokens_without_dcp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DCP=1 writes gathered K/V immediately and must not retain it per layer."""

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    impl = object.__new__(flash_attn.FlashAttentionImpl)
    impl.attn_type = flash_attn.AttentionType.DECODER
    impl.kv_cache_dtype = "auto"
    impl.use_pcp = True
    impl.pcp_world_size = 2
    impl.dcp_world_size = 1
    impl._pcp_kv = {}

    class _PCPGroup:
        @staticmethod
        def all_gather(tensor, dim):
            assert dim == 0
            assert tensor.is_contiguous()
            return torch.cat((tensor, tensor + 10), dim=0)

    writes: list[tuple[object, ...]] = []
    monkeypatch.setattr(flash_attn, "get_pcp_group", lambda: _PCPGroup())
    monkeypatch.setattr(flash_attn, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(
        flash_attn,
        "reshape_and_cache_flash",
        lambda *args: writes.append(args),
    )
    qkv = torch.arange(4, dtype=torch.float32).reshape(2, 2, 1, 1)
    key = qkv[:, 0]
    value = (qkv + 100)[:, 1]
    assert not key.is_contiguous()
    assert not value.is_contiguous()
    cache = torch.empty(4, 2, 1, 1, 1)
    slots = torch.tensor([0, 1, 2, 3])
    layer = SimpleNamespace(
        layer_name="model.layers.0.self_attn",
        _k_scale=torch.tensor(1.0),
        _v_scale=torch.tensor(1.0),
    )

    impl.do_kv_cache_update(layer, key, value, cache, slots)

    gathered_key, gathered_value = writes[0][0], writes[0][1]
    assert gathered_key.flatten().tolist() == [0.0, 2.0, 10.0, 12.0]
    assert gathered_value.flatten().tolist() == [101.0, 103.0, 111.0, 113.0]
    assert layer.layer_name not in impl._pcp_kv


def test_platform_block_copy_and_swap_use_axis_zero():
    from vllm_hcu.platforms.hcu import HCUPlatform

    src = torch.arange(4 * 2 * 3).reshape(4, 2, 3)
    inserted = torch.full_like(src, -1)
    host = torch.full_like(src, -1)
    src_blocks = torch.tensor([3, 1])
    dst_blocks = torch.tensor([0, 2])

    HCUPlatform.insert_blocks_to_device(src, inserted, src_blocks, dst_blocks)
    HCUPlatform.swap_out_blocks_to_host(src, host, src_blocks, dst_blocks)

    torch.testing.assert_close(inserted[dst_blocks], src[src_blocks])
    torch.testing.assert_close(host[dst_blocks], src[src_blocks])
    assert torch.count_nonzero(inserted[[1, 3]] + 1) == 0
    assert torch.count_nonzero(host[[1, 3]] + 1) == 0


class _FakeKernel:
    def __init__(self) -> None:
        self.launches: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    def __getitem__(self, grid: object):
        def launch(*args: object, **kwargs: object):
            self.launches.append((grid, args, kwargs))
            return "launched"

        return launch


def _unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    seq_threshold_3D=None,
    num_par_softmax_segments=None,
    softmax_segm_output=None,
    softmax_segm_max=None,
    softmax_segm_expsum=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    mm_prefix_range=None,
    rswa_prefix_lens=None,
    rswa_window=None,
    use_alibi_sqrt=False,
    kv_quant_mode=None,
    k_scale_cache=None,
    v_scale_cache=None,
    chunk_lookback=-1,
    use_td=False,
    mm_prefix_clamp_sliding_window=False,
):
    del (
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        seq_threshold_3D,
        num_par_softmax_segments,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        mm_prefix_range,
        rswa_prefix_lens,
        rswa_window,
        use_alibi_sqrt,
        kv_quant_mode,
        k_scale_cache,
        v_scale_cache,
        chunk_lookback,
        use_td,
        mm_prefix_clamp_sliding_window,
    )


def test_unified_attention_proxy_forces_single_stage_and_preserves_other_kwargs():
    kernel = _FakeKernel()
    module = ModuleType(patch_triton_unified_attention.TARGET_MODULE)
    module.unified_attention = _unified_attention
    module.kernel_unified_attention = kernel

    assert patch_triton_unified_attention.apply_to_module(module) is True
    assert patch_triton_unified_attention.apply_to_module(module) is False
    launcher = module.kernel_unified_attention[(3, 7)]
    assert launcher("q", num_stages=2, num_warps=8) == "launched"
    assert kernel.launches == [
        ((3, 7), ("q",), {"num_stages": 1, "num_warps": 8})
    ]



@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e5m2])
@pytest.mark.parametrize("with_output", [False, True])
@pytest.mark.parametrize("with_lse", [False, True])
def test_flash_attention_long_chunked_prefill_uses_vendor_paged_gather(
    monkeypatch,
    layout,
    cache_dtype,
    with_output,
    with_lse,
) -> None:
    vendor_calls = []

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        vendor_calls.append({"q": q, "k": k, "v": v, "layout": layout, **kwargs})

    fa_utils, _ = _load_hcu_fa_utils_module(
        monkeypatch,
        kv_cache_layout=layout,
        flash_attn_varlen_override=vendor,
    )

    expected_layout = "bhsd" if layout == "HND" else "bshd"
    monkeypatch.setattr(
        fa_utils,
        "_gather_paged_kv",
        lambda *args, **kwargs: pytest.fail("unexpected plugin KV gather"),
        raising=False,
    )
    query = torch.zeros((37, 8, 128), dtype=torch.bfloat16)
    physical_shape = (
        (144, 2, 64, 256) if layout == "HND" else (144, 64, 2, 256)
    )
    physical_cache = torch.zeros(physical_shape, dtype=cache_dtype)
    packed_cache = (
        physical_cache.transpose(1, 2) if layout == "HND" else physical_cache
    )
    key_cache, value_cache = packed_cache.split(128, dim=-1)
    seq_lens = torch.tensor([8421], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 37], dtype=torch.int32)
    block_table = torch.arange(144, dtype=torch.int32).unsqueeze(0)
    output = torch.empty_like(query) if with_output else None

    result = fa_utils.flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=37,
        max_seqlen_k=8421,
        seqused_k=seq_lens,
        block_table=block_table,
        out=output,
        return_softmax_lse=with_lse,
    )

    assert result is None
    assert len(vendor_calls) == 1
    forwarded = vendor_calls[0]
    assert forwarded["q"] is query
    assert forwarded["block_table"] is block_table
    assert forwarded["seqused_k"] is seq_lens
    assert forwarded["out"] is output
    assert forwarded["return_softmax_lse"] is with_lse
    assert forwarded["layout"] == expected_layout
    for name, original in (("k", key_cache), ("v", value_cache)):
        native = forwarded[name]
        assert (
            native.untyped_storage().data_ptr()
            == original.untyped_storage().data_ptr()
        )
        if layout == "HND":
            assert native.shape == (144, 2, 64, 128)
            assert native.stride() == original.transpose(1, 2).stride()
        else:
            assert native is original


@pytest.mark.parametrize(
    ("cache_dtype", "expected_query_dtype"),
    [("fp8_e5m2", torch.bfloat16), ("fp8_e4m3", torch.float8_e4m3fn)],
)
def test_hcu_flash_attention_e5m2_keeps_compute_dtype_queries(
    monkeypatch: pytest.MonkeyPatch,
    cache_dtype: str,
    expected_query_dtype: torch.dtype,
) -> None:
    from vllm_hcu.model_executor.layers.attention_forward_runtime import attention_forward

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_fp8", lambda: True)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_quant_query_input", lambda: True)
    impl = flash_attn.FlashAttentionImpl(
        num_heads=1, head_size=64, scale=0.125, num_kv_heads=1,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype=cache_dtype,
    )

    def consume(query, key, value, output, layer_name, **kwargs):
        # Vendor E5M2 KV accepts compute-dtype queries, not the E4M3
        # queries produced by the platform-wide upstream quantizer.
        assert query.dtype == expected_query_dtype
        output.copy_(query.to(output.dtype))

    layer = SimpleNamespace(
        impl=impl,
        query_quant=lambda query, scale: (query.to(torch.float8_e4m3fn), scale),
        _q_scale=torch.tensor(1.0),
        num_heads=1, num_kv_heads=1, head_size=64, head_size_v=64,
        layer_name="layer", kv_cache_dtype=cache_dtype,
        attn_backend=SimpleNamespace(forward_includes_kv_cache_update=True),
        kv_sharing_target_layer_name=None, use_direct_call=True,
    )
    upstream = SimpleNamespace(unified_attention_with_output=consume)
    query = torch.full((2, 64), 1.25, dtype=torch.bfloat16)
    output = attention_forward(upstream, layer, query, query, query)
    torch.testing.assert_close(output, query)


def _split_pd_impl(monkeypatch: pytest.MonkeyPatch, flash_attn, head_size=64):
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_fp8", lambda: True)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_quant_query_input", lambda: True)
    return flash_attn.FlashAttentionImpl(
        num_heads=1, head_size=head_size, scale=head_size**-0.5, num_kv_heads=1,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
    )


def _split_pd_inputs(num_actual_tokens: int, num_decode_tokens: int):
    metadata = SimpleNamespace(
        num_actual_tokens=num_actual_tokens,
        num_decode_tokens=num_decode_tokens,
        num_decodes=2,
        decode_query_len=2,
        prefill_max_query_len=3,
        max_query_len=3,
        max_seq_len=100,
        sliding_window=None,
        causal=True,
    )
    query = torch.arange(8, dtype=torch.float32).reshape(8, 1).expand(8, 4).clone()
    return (
        metadata,
        query,
        torch.zeros_like(query),
        torch.tensor([0, 2, 4, 7], dtype=torch.int32),
        torch.tensor([10, 11, 12], dtype=torch.int32),
        torch.arange(12, dtype=torch.int32).reshape(3, 4),
        torch.ones(3, 1),
        torch.ones(3, 1),
    )


def _run_split_pd(monkeypatch: pytest.MonkeyPatch, num_actual_tokens, num_decode_tokens):
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    impl = _split_pd_impl(monkeypatch, flash_attn)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        flash_attn,
        "_select_flash_attn_varlen_func",
        lambda: lambda **kwargs: calls.append(kwargs),
    )
    metadata, query, output, cu, seqused, table, k_descale, v_descale = (
        _split_pd_inputs(num_actual_tokens, num_decode_tokens)
    )
    impl._forward_split_pd(
        query, object(), object(), output, metadata, cu, seqused, table,
        None, k_descale, v_descale,
    )
    return calls, query, cu, seqused, table


def test_split_pd_mixed_batch_runs_decode_then_prefill_with_own_query_len(
    monkeypatch: pytest.MonkeyPatch,
):
    calls, query, cu, seqused, table = _run_split_pd(monkeypatch, 7, 4)

    decode, prefill = calls
    assert decode["max_seqlen_q"] == 2
    assert decode["q"].shape[0] == 4
    torch.testing.assert_close(decode["cu_seqlens_q"], cu[:3])
    torch.testing.assert_close(decode["seqused_k"], seqused[:2])
    torch.testing.assert_close(decode["block_table"], table[:2])
    assert decode["k_descale"].shape[0] == 2

    assert prefill["max_seqlen_q"] == 3
    assert prefill["q"].shape[0] == 3
    torch.testing.assert_close(prefill["q"], query[4:7])
    torch.testing.assert_close(
        prefill["cu_seqlens_q"], torch.tensor([0, 3], dtype=torch.int32)
    )
    torch.testing.assert_close(prefill["seqused_k"], seqused[2:])
    torch.testing.assert_close(prefill["block_table"], table[2:])
    assert prefill["k_descale"].shape[0] == 1


@pytest.mark.parametrize(
    ("num_actual_tokens", "num_decode_tokens"),
    [
        (4, 4),  # uniform decode batch: nothing to split off
        (4, 5),  # DP-padded metadata: decode count exceeds the clamped total
        (7, 0),  # pure prefill
    ],
)
def test_split_pd_without_a_mixed_boundary_issues_one_call(
    monkeypatch: pytest.MonkeyPatch,
    num_actual_tokens: int,
    num_decode_tokens: int,
):
    calls, query, cu, seqused, table = _run_split_pd(
        monkeypatch, num_actual_tokens, num_decode_tokens
    )

    (call,) = calls
    assert call["q"].shape[0] == num_actual_tokens
    assert call["max_seqlen_q"] == 3
    torch.testing.assert_close(call["cu_seqlens_q"], cu)
    torch.testing.assert_close(call["seqused_k"], seqused)
    torch.testing.assert_close(call["block_table"], table)


@pytest.mark.parametrize(
    ("switch", "mode", "pcp", "uniform_only"),
    [
        (False, "varlen", 1, False),
        (True, "varlen", 1, True),
        (True, "cutlass", 1, False),
        (True, "classic", 1, False),
        (True, "varlen", 2, None),
    ],
)
def test_split_pd_only_restricts_graphs_when_it_actually_splits(
    monkeypatch: pytest.MonkeyPatch,
    switch: bool,
    mode: str,
    pcp: int,
    uniform_only: bool | None,
):
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm_hcu.platforms import hcu as hcu_platform

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = flash_attn.FlashAttentionMetadataBuilder
    monkeypatch.setattr(flash_attn, "_SPLIT_PD", switch)
    monkeypatch.setattr(hcu_platform, "get_hcu_flash_attn_mode", lambda config=None: mode)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp)
    )

    support = builder.get_cudagraph_support(vllm_config, None)

    if uniform_only is None:
        assert support is AttentionCGSupport.NEVER
    elif uniform_only:
        assert support is AttentionCGSupport.UNIFORM_BATCH
    else:
        assert support is builder._cudagraph_support


def _padded_draft_metadata(*, num_actual_tokens: int, query_start_loc: list[int]):
    """Draft-decode metadata whose token count was DP-padded past the batch."""

    num_reqs = len(query_start_loc) - 1
    qsl = torch.tensor(query_start_loc, dtype=torch.int32)
    return SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        max_query_len=max(
            (b - a for a, b in zip(query_start_loc, query_start_loc[1:])), default=1
        ),
        max_seq_len=64,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        seq_lens=torch.full((num_reqs,), 8, dtype=torch.int32),
        block_table_tensor=torch.zeros((num_reqs, 1), dtype=torch.int32),
        slot_mapping=torch.arange(num_actual_tokens, dtype=torch.int64),
        causal=True,
    )


@pytest.mark.parametrize(
    ("num_actual_tokens", "query_start_loc", "expected"),
    [
        (4, [0, 1, 2, 3], 3),  # DP padding row: 4 tokens for 3 real ones
        (3, [0, 1, 2, 3], 3),  # already consistent: untouched
        (6, [0, 2, 4, 6], 6),  # uniform MTP verify batch: untouched
    ],
)
def test_build_drops_dp_padding_tokens_beyond_query_start_loc(
    monkeypatch: pytest.MonkeyPatch,
    num_actual_tokens: int,
    query_start_loc: list[int],
    expected: int,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    monkeypatch.setattr(flash_attn, "_SPLIT_PD", False)
    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", lambda **kwargs: None)

    metadata = builder.build(
        0,
        _padded_draft_metadata(
            num_actual_tokens=num_actual_tokens, query_start_loc=query_start_loc
        ),
    )

    assert metadata.num_actual_tokens == expected


def test_build_keeps_padded_token_count_when_pcp_plan_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    monkeypatch.setattr(flash_attn, "_SPLIT_PD", False)
    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", lambda **kwargs: None)

    metadata = builder.build(
        0,
        _padded_draft_metadata(num_actual_tokens=4, query_start_loc=[0, 1, 2, 3]),
        pcp_plan=object(),
    )

    assert metadata.num_actual_tokens == 4


@pytest.mark.parametrize(
    ("threshold", "query_start_loc", "expected"),
    [
        # MTP=3: two verify rows of 4 tokens, then one 3-token extend.
        (4, [0, 4, 8, 11], (2, 8, 4, 3)),
        # No spec decode: a single-token decode row ahead of a prefill.
        (1, [0, 1, 6], (1, 1, 1, 5)),
        # Uniform decode batch: nothing is left for the prefill segment.
        (4, [0, 4, 8], (2, 8, 4, 0)),
        # Pure prefill: no decode prefix.
        (1, [0, 5, 9], (0, 0, 0, 5)),
    ],
)
def test_build_populates_decode_prefill_split_metadata(
    monkeypatch: pytest.MonkeyPatch,
    threshold: int,
    query_start_loc: list[int],
    expected: tuple[int, int, int, int],
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    builder.reorder_batch_threshold = threshold
    monkeypatch.setattr(flash_attn, "_SPLIT_PD", True)
    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", lambda **kwargs: None)

    metadata = builder.build(
        0,
        _padded_draft_metadata(
            num_actual_tokens=query_start_loc[-1], query_start_loc=query_start_loc
        ),
    )

    assert (
        metadata.num_decodes,
        metadata.num_decode_tokens,
        metadata.decode_query_len,
        metadata.prefill_max_query_len,
    ) == expected


def test_build_leaves_split_metadata_empty_when_the_switch_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    builder = _bare_flash_attention_builder(flash_attn)
    monkeypatch.setattr(flash_attn, "_SPLIT_PD", False)
    monkeypatch.setattr(flash_attn, "get_scheduler_metadata", lambda **kwargs: None)

    metadata = builder.build(
        0, _padded_draft_metadata(num_actual_tokens=11, query_start_loc=[0, 4, 8, 11])
    )

    assert (
        metadata.num_decodes,
        metadata.num_decode_tokens,
        metadata.decode_query_len,
        metadata.prefill_max_query_len,
    ) == (0, 0, 0, 0)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("batch", [1, 4, 64])
def test_hcu_fa_paged_descales_are_zero_copy_scalars(
    monkeypatch, layout, page_size, positional, batch,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    # Nonzero offset verifies that the layer's value, not storage[0], is used.
    base = torch.tensor([-99.0, 0.25, 0.5, 0.75])
    scales = [base[i : i + 1].expand(batch, 2) for i in range(1, 4)]
    key = torch.zeros(2, page_size, 2, 8)

    def vendor(
        q, k, v, q_descale=None, k_descale=None, v_descale=None, *, layout="bshd",
    ):
        return q_descale, k_descale, v_descale

    wrapped = fa_utils._with_kv_cache_layout(vendor, "probe")
    if positional:
        actual = wrapped(None, key, key, *scales)
    else:
        actual = wrapped(
            q=None, k=key, v=key, q_descale=scales[0],
            k_descale=scales[1], v_descale=scales[2],
        )
    for source, scalar in zip(scales, actual):
        assert scalar.numel() == 1
        assert scalar.data_ptr() == source.data_ptr()
        assert scalar.storage_offset() == source.storage_offset()
        assert scalar.dtype == source.dtype
        torch.testing.assert_close(scalar, source[0, 0].view(1))
    base[1:].add_(1.0)
    for index, scalar in enumerate(actual, 1):
        torch.testing.assert_close(scalar, base[index].view(1))



@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("kind", ["per_head", "per_sequence", "dense", "empty", "none"])
def test_hcu_fa_boundary_does_not_discard_independent_descales(
    monkeypatch, layout, page_size, kind,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    scale = {
        "per_head": lambda: torch.tensor([0.25, 0.75]).expand(4, 2),
        "per_sequence": lambda: torch.arange(4.0).view(4, 1).expand(4, 2),
        "dense": lambda: torch.ones(4, 2),
        "empty": lambda: torch.empty(0, 2),
        "none": lambda: None,
    }[kind]()
    key = torch.zeros(2, page_size, 2, 8)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        return kwargs["k_descale"]

    assert fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=None, k=key, v=key, k_descale=scale,
    ) is scale


@pytest.mark.parametrize("entrypoint", [
    "flash_attn_varlen_func", "hg_flash_attn_varlen_func", "varlen_fwd_unified",
])
def test_hcu_fa_all_paged_entrypoints_receive_scalar_broadcasts(monkeypatch, entrypoint):
    fa_utils, calls = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    scale = torch.tensor(0.5).expand(64, 1)
    key = torch.zeros(2, 64, 1, 8)
    getattr(fa_utils, entrypoint)(q=None, k=key, v=key, k_descale=scale)
    actual = calls[entrypoint][0]["k_descale"]
    assert actual.numel() == 1
    assert actual.data_ptr() == scale.data_ptr()


def test_hcu_fa_nonpaged_descales_keep_original_shape(monkeypatch):
    fa_utils, calls = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    scale = torch.tensor(0.5).expand(4, 2)
    fa_utils.flash_attn_varlen_func(k=torch.zeros(8, 2, 8), k_descale=scale)
    assert calls["flash_attn_varlen_func"][0]["k_descale"] is scale


@pytest.mark.parametrize("layout", ["bshd", "bhsd"])
@pytest.mark.parametrize("query_len", [1, 2, 4, 8])
@pytest.mark.parametrize("with_lse", [False, True])
def test_paged_attention_sinks_avoid_multiquery_pa28(
    monkeypatch, layout, query_len, with_lse,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    key = torch.zeros((2, 64, 1, 64) if layout == "bshd" else (2, 1, 64, 64))
    sinks = torch.arange(8, dtype=torch.bfloat16)
    kwargs = dict(
        q=torch.zeros(2 * query_len, 8, 64), k=key, v=key,
        cu_seqlens_q=torch.tensor([0, query_len, 2 * query_len], dtype=torch.int32),
        max_seqlen_q=query_len, max_seqlen_k=50,
        seqused_k=torch.tensor([30, 50], dtype=torch.int32),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        s_aux=sinks, layout=layout, causal=True, window_size=(16, 0),
        return_softmax_lse=with_lse,
    )
    calls = []

    def stride_aware(arguments):
        calls.append("stride-aware")
        assert arguments is kwargs and arguments["s_aux"] is sinks
        return "output"

    def gathered(vendor, arguments):
        calls.append("gathered")
        assert arguments is kwargs and arguments["s_aux"] is sinks
        return "output", "lse"

    def vendor(**arguments):
        calls.append("vendor")
        assert arguments["s_aux"] is sinks
        return "output"

    monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention", stride_aware)
    monkeypatch.setattr(fa_utils, "_run_gathered_paged_attention_with_lse", gathered)
    result = fa_utils.run_paged_attention(vendor, kwargs)
    expected_path = "vendor" if query_len == 1 else (
        "gathered" if with_lse else "stride-aware"
    )
    assert calls == [expected_path]
    expected_result = ("output", "lse") if query_len > 1 and with_lse else "output"
    assert result == expected_result


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize("with_lse", [False, True])
@pytest.mark.parametrize("scale", [0.0, 0.125])
def test_strided_b16_decode_uses_native_paged_varlen(
    monkeypatch, layout, query_len, with_lse, scale,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    physical = torch.zeros(
        (3, 2, 64, 2, 128) if layout == "NHD" else (3, 2, 2, 64, 128),
        dtype=torch.bfloat16,
    )
    cache = physical if layout == "NHD" else physical.transpose(2, 3)
    key, value = cache.unbind(1)
    query = torch.zeros(2 * query_len, 4, 256, dtype=torch.bfloat16)[..., ::2]
    backing = torch.full_like(query, -7).repeat_interleave(2, dim=-1)
    output = backing[..., ::2]
    cu = torch.tensor([0, query_len, 2 * query_len], dtype=torch.int32)
    seq = torch.tensor([11, 13], dtype=torch.int32)
    table = torch.tensor([[0], [2]], dtype=torch.int32)
    sink = torch.ones(4, dtype=torch.bfloat16)
    slopes = torch.ones(4)
    native_calls = []
    lse = torch.tensor([19.0])
    probabilities = torch.tensor([23.0])

    def native(*args):
        native_calls.append(args)
        assert args[0].is_contiguous()
        assert args[1] is key
        assert args[2] is value
        assert args[3].is_contiguous()
        assert args[3] is not output
        assert args[4] is cu
        assert args[6] is seq
        assert args[8] is table
        assert args[9] is slopes
        assert args[10:20] == (
            query_len, 13, 0.0, scale, False, True, 7, 0, 0.0, False,
        )
        assert args[24] is sink
        args[3].fill_(5)
        return args[3], None, None, None, None, lse, probabilities, None

    monkeypatch.setattr(fa_utils.flash_attn_2_cuda, "varlen_fwd", native)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("strided K/V must not reach the direct PA ABI")

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=query, k=key, v=value, out=output, cu_seqlens_q=cu,
        max_seqlen_q=query_len, max_seqlen_k=13, seqused_k=seq,
        block_table=table, softmax_scale=scale, causal=True,
        window_size=[7, 0], softcap=0.0, alibi_slopes=slopes,
        s_aux=sink, return_softmax_lse=with_lse,
    )
    assert len(native_calls) == 1
    assert (result[0] if with_lse else result) is output
    if with_lse:
        assert result[1] is lse
        assert result[2] is probabilities
    torch.testing.assert_close(output, torch.full_like(output, 5))
    torch.testing.assert_close(backing[..., 1::2], torch.full_like(output, -7))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize("softcap", [0.0, 2.0])
def test_strided_b16_paged_softcap_respects_native_abi(
    monkeypatch, dtype, layout, query_len, softcap,
):
    from vllm.v1.attention.ops import triton_unified_attention

    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    physical = torch.zeros(
        (3, 2, 64, 2, 128) if layout == "NHD" else (3, 2, 2, 64, 128),
        dtype=dtype,
    )
    key, value = (physical if layout == "NHD" else physical.transpose(2, 3)).unbind(1)
    query = torch.zeros(2 * query_len, 4, 128, dtype=dtype)
    backing = torch.full((2 * query_len, 4, 256), -7, dtype=dtype)
    output = backing[..., ::2]
    cu = torch.tensor([0, query_len, 2 * query_len], dtype=torch.int32)
    seq = torch.tensor([11, 13], dtype=torch.int32)
    table = torch.tensor([[0], [2]], dtype=torch.int32)
    calls = []

    def native(*args):
        # Preserve flash_api.cpp's real paged softcap admission constraint.
        if args[8] is not None and args[18] > 0:
            raise RuntimeError("mha_varlen_fwd: page attention (block_table) does not support softcap")
        calls.append("native")
        args[3].fill_(5)
        return args[3], None, None, None, None, None, None, None

    def triton(**kwargs):
        calls.append("triton")
        assert kwargs["softcap"] == 2.0
        assert kwargs["softmax_scale"] == 0.125
        assert kwargs["causal"] is True
        assert kwargs["window_size"] == (-1, -1)
        assert kwargs["k"] is key and kwargs["v"] is value
        assert kwargs["block_table"] is table
        assert kwargs["seqused_k"] is seq
        kwargs["out"].fill_(7)

    monkeypatch.setattr(fa_utils.flash_attn_2_cuda, "varlen_fwd", native)
    monkeypatch.setattr(triton_unified_attention, "unified_attention", triton)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("direct PA ignores softcap and rejects strided caches")

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=query, k=key, v=value, out=output, cu_seqlens_q=cu,
        max_seqlen_q=query_len, max_seqlen_k=13, seqused_k=seq,
        block_table=table, softmax_scale=0.125, causal=True,
        window_size=(-1, -1), softcap=softcap,
    )
    assert result is output
    assert calls == (["triton"] if softcap > 0 else ["native"])
    torch.testing.assert_close(output, torch.full_like(output, 7 if softcap > 0 else 5))
    torch.testing.assert_close(backing[..., 1::2], torch.full_like(output, -7))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("query_len", [1, 3])
def test_positive_softcap_does_not_reach_direct_pa_with_contiguous_inputs(
    monkeypatch, dtype, query_len,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    q = torch.zeros(query_len, 4, 128, dtype=dtype)
    k = torch.zeros(1, 64, 2, 128, dtype=dtype)
    out = torch.empty_like(q)
    calls = []
    monkeypatch.setattr(
        fa_utils, "_softcap_b16_paged_fwd",
        lambda params: calls.append(params["softcap"]) or params["out"],
    )

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("direct PA silently ignores positive softcap")

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=q, k=k, v=k, out=out, cu_seqlens_q=torch.tensor([0, query_len]),
        max_seqlen_q=query_len, max_seqlen_k=13, seqused_k=torch.tensor([13]),
        block_table=torch.tensor([[0]]), causal=True, softcap=2.0,
    )
    assert result is out and calls == [2.0]


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("query_len", [1, 3])
def test_strided_d256_decode_uses_stride_aware_triton(monkeypatch, layout, query_len):
    from vllm.v1.attention.ops import triton_unified_attention

    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    physical = torch.zeros(
        (3, 2, 64, 2, 256) if layout == "NHD" else (3, 2, 2, 64, 256),
        dtype=torch.bfloat16,
    )
    key, value = (physical if layout == "NHD" else physical.transpose(2, 3)).unbind(1)
    query = torch.zeros(2 * query_len, 4, 256, dtype=torch.bfloat16)
    backing = torch.zeros(2 * query_len, 4, 512, dtype=torch.bfloat16)
    output = backing[..., ::2]
    calls = []

    def triton(**kwargs):
        calls.append(kwargs)
        assert kwargs["k"] is key and kwargs["v"] is value
        assert kwargs["softcap"] == 0.0
        kwargs["out"].fill_(7)

    monkeypatch.setattr(triton_unified_attention, "unified_attention", triton)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("D256 strided cache must not reach the contiguous PA ABI")

    result = fa_utils._with_kv_cache_layout(vendor, "probe")(
        q=query, k=key, v=value, out=output,
        cu_seqlens_q=torch.tensor([0, query_len, 2 * query_len]),
        max_seqlen_q=query_len, max_seqlen_k=13, seqused_k=torch.tensor([11, 13]),
        block_table=torch.tensor([[0], [2]]), causal=True,
    )
    assert result is output and len(calls) == 1
    torch.testing.assert_close(output, torch.full_like(output, 7))
    assert torch.count_nonzero(backing[..., 1::2]) == 0


@pytest.mark.parametrize("options,message", [
    ({"dropout_p": 0.1}, "dropout"),
    ({"return_softmax_lse": True}, "LSE"),
    ({"causal": False, "window_size": (7, 2)}, "right window"),
])
def test_paged_softcap_fallback_rejects_unsupported_semantics(
    monkeypatch, options, message,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    with pytest.raises(NotImplementedError, match=message):
        fa_utils._softcap_b16_paged_fwd({"softcap": 2.0, **options})


@pytest.mark.parametrize("options,message", [
    ({"return_attn_probs": True}, "probabilities"),
    ({"cp_world_size": 2}, "context parallel"),
    ({"q_v": object()}, "q_v"),
])
def test_positive_softcap_rejects_unsupported_options_before_vendor_dispatch(
    monkeypatch, options, message,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    q = torch.zeros(1, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 64, 2, 128, dtype=torch.bfloat16)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("positive softcap must not bypass explicit admission")

    with pytest.raises(NotImplementedError, match=message):
        fa_utils._with_kv_cache_layout(vendor, "probe")(
            q=q, k=k, v=k, out=torch.empty_like(q),
            cu_seqlens_q=torch.tensor([0, 1]), max_seqlen_q=1,
            max_seqlen_k=13, seqused_k=torch.tensor([13]),
            block_table=torch.tensor([[0]]), causal=True, softcap=2.0, **options,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("query_len", [1, 3])
@pytest.mark.parametrize("causal,window,allowed", [
    (False, (0, -1), False),
    (False, (3, -1), False),
    (False, (-1, 0), False),
    (False, (-1, 3), False),
    (False, (0, 0), False),
    (False, (3, 3), False),
    (False, (2, 5), False),
    (False, (-1, -1), True),
    (True, (0, -1), True),
    (True, (3, 0), True),
])
def test_paged_softcap_window_admission_preserves_mask_semantics(
    monkeypatch, dtype, query_len, causal, window, allowed,
):
    from vllm.v1.attention.ops import triton_unified_attention

    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    q = torch.zeros(query_len, 4, 128, dtype=dtype)
    k = torch.zeros(1, 64, 2, 128, dtype=dtype)
    out = torch.empty_like(q)
    calls = []

    def triton(**kwargs):
        assert allowed, "unsupported window reached a kernel with different mask semantics"
        assert kwargs["window_size"] == window
        assert kwargs["causal"] == causal
        calls.append(True)
        kwargs["out"].fill_(7)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("positive softcap must not reach the vendor direct PA path")

    monkeypatch.setattr(triton_unified_attention, "unified_attention", triton)
    wrapped = fa_utils._with_kv_cache_layout(vendor, "probe")
    kwargs = dict(
        q=q, k=k, v=k, out=out,
        cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32),
        max_seqlen_q=query_len, max_seqlen_k=13,
        seqused_k=torch.tensor([13], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        causal=causal, window_size=window, softcap=2.0,
    )
    if allowed:
        assert wrapped(**kwargs) is out
        assert calls == [True]
    else:
        with pytest.raises(NotImplementedError, match="noncausal.*window"):
            wrapped(**kwargs)
        assert not calls


@pytest.mark.parametrize("cache_dtype,dim,kv_heads,allowed", [
    ("fp8_e4m3", 256, 4, False),
    ("fp8", 256, 4, False),
    ("fp8_e5m2", 256, 4, True),
    ("auto", 256, 4, True),
    ("fp8_e4m3", 128, 4, True),
    ("fp8_e4m3", 256, 8, True),
])
def test_fp8_cascade_admission_and_metadata_for_shared_mtp_prefix(
    monkeypatch, cache_dtype, dim, kv_heads, allowed,
):
    """The heuristic accepts 8 x Q4 / prefix256, but LSE capability wins."""
    import numpy as np

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)

    def forbidden_device_query(*args, **kwargs):
        pytest.fail("AOT-disabled CPU metadata must not query CUDA devices")

    monkeypatch.setattr(torch.cuda, "get_device_properties", forbidden_device_query)
    builder = _bare_flash_attention_builder(flash_attn)
    builder.aot_schedule = False
    builder.cache_config.cache_dtype = cache_dtype
    builder.headdim = dim
    builder.num_heads_q = 24
    builder.num_heads_kv = kv_heads
    builder.kv_cache_spec = SimpleNamespace(sliding_window=None)
    query_lens = np.full(8, 4, dtype=np.int32)
    selection = dict(
        common_prefix_len=256, query_lens=query_lens,
        num_query_heads=24, num_kv_heads=kv_heads,
        use_alibi=False, use_sliding_window=False,
        use_local_attention=False, num_sms=120, dcp_world_size=1,
    )
    assert flash_attn.use_cascade_attention(**selection)
    assert builder.use_cascade_attention(**selection) is allowed
    assert builder.use_cascade_attention(*selection.values()) is allowed
    cuq = torch.arange(9, dtype=torch.int32) * 4
    common = SimpleNamespace(
        num_reqs=8, num_actual_tokens=32, max_query_len=4, max_seq_len=260,
        query_start_loc=cuq, query_start_loc_cpu=cuq,
        seq_lens=torch.full((8,), 260, dtype=torch.int32),
        block_table_tensor=torch.zeros((8, 5), dtype=torch.int32),
        slot_mapping=torch.arange(32), causal=True,
    )
    # A caller supplying a nonzero prefix directly cannot bypass admission.
    metadata = builder.build(256, common)
    assert metadata.use_cascade is allowed
    assert metadata.common_prefix_len == (256 if allowed else 0)
    assert (metadata.prefix_kv_lens is not None) is allowed
    if not allowed:
        assert metadata.cu_prefix_query_lens is None
        assert metadata.suffix_kv_lens is None
        torch.testing.assert_close(metadata.seq_lens, common.seq_lens)
        assert metadata.block_table is common.block_table_tensor


@pytest.mark.parametrize("cache_dtype,dim,kv_heads,allowed", [
    ("fp8_e4m3", 256, 4, False),
    ("fp8", 256, 4, False),
    ("fp8_e5m2", 256, 4, True),
    ("auto", 256, 4, True),
    ("fp8_e4m3", 128, 4, True),
    ("fp8_e4m3", 256, 8, True),
])
@pytest.mark.parametrize("backend", ["a2a", "ag_rs"])
@pytest.mark.parametrize("group_size", [1, 2])
def test_fp8_dcp_lse_admission_before_forward(
    monkeypatch, cache_dtype, dim, kv_heads, allowed, backend, group_size,
):
    from vllm.distributed import parallel_state

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(parallel_state, "get_dcp_group", lambda: SimpleNamespace(
        world_size=group_size, rank_in_group=0,
    ))
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: SimpleNamespace(
        world_size=1, rank_in_group=0,
    ))
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_fp8", lambda: True)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_quant_query_input", lambda: False)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2, dcp_comm_backend=backend,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: config)
    arguments = dict(
        num_heads=24, head_size=dim, scale=dim ** -0.5, num_kv_heads=kv_heads,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype=cache_dtype,
    )
    if allowed:
        impl = flash_attn.FlashAttentionImpl(**arguments)
        assert impl.can_return_lse_for_decode
    else:
        with pytest.raises(ValueError, match="D256/KV4 E4M3.*DCP.*LSE"):
            flash_attn.FlashAttentionImpl(**arguments)
        # Metadata construction must reject before allocating DCP buffers too.
        config.cache_config = SimpleNamespace(cache_dtype=cache_dtype)
        with pytest.raises(ValueError, match="D256/KV4 E4M3.*DCP.*LSE"):
            flash_attn.FlashAttentionMetadataBuilder(
                SimpleNamespace(head_size=dim, num_kv_heads=kv_heads),
                ["layer"], config, torch.device("cpu"),
            )


def test_fp8_dcp_group_cannot_bypass_lse_admission(monkeypatch):
    from vllm.distributed import parallel_state

    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(parallel_state, "get_dcp_group", lambda: SimpleNamespace(
        world_size=2, rank_in_group=0,
    ))
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_fp8", lambda: True)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_quant_query_input", lambda: False)
    with pytest.raises(ValueError, match="D256/KV4 E4M3.*DCP.*LSE"):
        flash_attn.FlashAttentionImpl(
            num_heads=24, head_size=256, scale=256 ** -0.5, num_kv_heads=4,
            alibi_slopes=None, sliding_window=None, kv_cache_dtype="fp8_e4m3",
        )


@pytest.mark.parametrize("cache_dtype,expected", [
    ("fp8_e4m3", False), ("fp8", False), ("fp8_e5m2", True), ("auto", True),
])
def test_fp8_local_decode_lse_capability(monkeypatch, cache_dtype, expected):
    flash_attn = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(flash_attn, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 3)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_fp8", lambda: True)
    monkeypatch.setattr(flash_attn, "flash_attn_supports_quant_query_input", lambda: False)
    impl = flash_attn.FlashAttentionImpl(
        num_heads=24, head_size=256, scale=256 ** -0.5, num_kv_heads=4,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype=cache_dtype,
    )
    assert impl.dcp_world_size == 1
    assert impl.can_return_lse_for_decode is expected


@pytest.mark.parametrize("blocks,needs_gather", [(65536, False), (65537, True)])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("max_q", [1, 32])
def test_hcu_pa_lse_virtual_span_boundary(monkeypatch, blocks, needs_gather, layout, max_q):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    shape = (2, 64, 128) if layout == "bhsd" else (64, 2, 128)
    key, value = torch.empty(blocks, 2, *shape, device="meta",
                             dtype=torch.float8_e4m3fn).unbind(1)
    arguments = dict(
        q=torch.empty(max_q, 4, 128, device="meta"), k=key, v=value,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, max_q], dtype=torch.int32),
        max_seqlen_q=max_q, max_seqlen_k=64, layout=layout,
        return_softmax_lse=True,
    )
    seen = []

    def gather(vendor, kwargs):
        assert kwargs is arguments
        assert kwargs["k"] is key and kwargs["v"] is value
        seen.append("gather")
        return "output", "lse"

    monkeypatch.setattr(fa_utils, "_run_gathered_paged_attention_with_lse", gather, raising=False)
    monkeypatch.setattr(fa_utils, "_run_stride_aware_paged_attention",
                        lambda kwargs: pytest.fail("LSE reached output-only fallback"))

    def vendor(**kwargs):
        seen.append("vendor")
        return "output", "lse"

    assert fa_utils.run_paged_attention(vendor, arguments) == ("output", "lse")
    assert seen == (["gather"] if needs_gather else ["vendor"])


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("quantized_query", [False, True])
@pytest.mark.parametrize("empty_context", [False, True])
def test_hcu_gathered_lse_scales_padding_and_aliases(
    monkeypatch, layout, causal, quantized_query, empty_context,
):
    fa_utils, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    torch.manual_seed(553)
    shape = (2, 64, 128) if layout == "bhsd" else (64, 2, 128)
    storage = (torch.randn(8, 2, *shape) * 0.3).to(torch.float8_e4m3fn)
    key, value = storage.unbind(1)
    qdtype = torch.float8_e4m3fn if quantized_query else torch.bfloat16
    q = (torch.randn(8, 4, 128) * 0.2).to(qdtype)
    output = torch.full((8, 4, 256), 9.0, dtype=torch.bfloat16)[..., ::2]
    # Query compaction must use device offsets, not static per-request slices.
    cuq = torch.tensor([0, 2, 6], dtype=torch.int32)
    lengths = torch.tensor([0 if empty_context else 63, 129], dtype=torch.int32)
    table = torch.tensor([[7, -1234, -1234], [6, 4, 3]], dtype=torch.int32)
    qscale = torch.tensor([0.75 if quantized_query else 1.0])
    kscale, vscale = torch.tensor([0.5]), torch.tensor([0.25])
    native_calls = []

    def native(**kwargs):
        native_calls.append(kwargs)
        assert "block_table" not in kwargs and "seqused_k" not in kwargs
        assert "return_softmax_lse" not in kwargs
        assert kwargs["return_attn_probs"] is True
        assert kwargs["layout"] == "bshd"
        assert kwargs["k_descale"] is None and kwargs["v_descale"] is None
        length = int(kwargs["cu_seqlens_k"][-1])
        qlength = int(kwargs["cu_seqlens_q"][-1])
        # Includes initialized masked V lanes, including unused FP8 pages.
        assert torch.count_nonzero(kwargs["v"][length:]) == 0
        assert kwargs["k"].shape[0] == 256
        nq = kwargs["q"][:qlength].float()
        nk = kwargs["k"][:length].float().repeat_interleave(2, dim=1)
        nv = kwargs["v"][:length].float().repeat_interleave(2, dim=1)
        logits = torch.einsum("qhd,khd->hqk", nq, nk) * 128 ** -0.5
        if causal:
            mask = torch.arange(length)[None, :] > (
                length - qlength + torch.arange(qlength)
            )[:, None]
            logits.masked_fill_(mask[None], float("-inf"))
        out = torch.zeros_like(kwargs["q"])
        lse = torch.full((4, kwargs["q"].shape[0]), float("-inf"))
        if length:
            out[:qlength] = torch.einsum("hqk,khd->qhd", logits.softmax(-1), nv).to(out.dtype)
            lse[:, :qlength] = logits.logsumexp(-1)
        else:
            lse.fill_(float("inf"))  # native fully-masked-row sentinel
        return out, lse, torch.empty(0)

    result = fa_utils._run_gathered_paged_attention_with_lse(native, dict(
        q=q, k=key, v=value, out=output, layout=layout,
        cu_seqlens_q=cuq, seqused_k=lengths, block_table=table,
        max_seqlen_q=4, max_seqlen_k=192, causal=causal,
        return_softmax_lse=True, q_descale=qscale if quantized_query else None,
        k_descale=kscale, v_descale=vscale, softmax_scale=128 ** -0.5,
    ))
    assert result[0] is output and result[2].numel() == 0
    assert len(native_calls) == 2
    logical_key = key.transpose(1, 2) if layout == "bhsd" else key
    logical_value = value.transpose(1, 2) if layout == "bhsd" else value
    for sequence in range(2):
        begin, end = int(cuq[sequence]), int(cuq[sequence + 1])
        length = int(lengths[sequence])
        if not length:
            assert torch.count_nonzero(output[begin:end]) == 0
            assert torch.isneginf(result[1][:, begin:end]).all()
            continue
        ids = table[sequence, : (length + 63) // 64].long()
        k = logical_key.index_select(0, ids).float().flatten(0, 1)[:length] * kscale
        v = logical_value.index_select(0, ids).float().flatten(0, 1)[:length] * vscale
        k, v = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
        logits = torch.einsum("qhd,khd->hqk", q[begin:end].float() * qscale, k) * 128 ** -0.5
        if causal:
            mask = torch.arange(length)[None, :] > (
                length - (end - begin) + torch.arange(end - begin)
            )[:, None]
            logits.masked_fill_(mask[None], float("-inf"))
        expected = torch.einsum("hqk,khd->qhd", logits.softmax(-1), v)
        torch.testing.assert_close(output[begin:end].float(), expected, atol=0.002, rtol=0.04)
        torch.testing.assert_close(result[1][:, begin:end], logits.logsumexp(-1), atol=0.003, rtol=0.003)
    assert torch.all(output[6:] == 9)  # caller-owned padded tail is untouched


@pytest.mark.parametrize("result_kind", ["new", "tuple", "out", "none"])
def test_encoder_attention_consumes_returned_output(monkeypatch, result_kind):
    module = _load_hcu_flash_attention_module(monkeypatch)
    query = torch.randn(53, 16, 64, dtype=torch.bfloat16)
    output = torch.full_like(query, float("nan"))
    expected = torch.ones_like(query)

    def attention(**kwargs):
        assert kwargs["causal"] is False
        assert kwargs["out"] is output
        if result_kind in ("out", "none"):
            output.copy_(expected)
            return output if result_kind == "out" else None
        return (expected, None) if result_kind == "tuple" else expected

    monkeypatch.setattr(module, "_select_flash_attn_varlen_func", lambda: attention)
    owner = SimpleNamespace(
        vllm_flash_attn_version=2, kv_cache_dtype="auto", num_kv_heads=16,
        scale=0.125, sliding_window=None, alibi_slopes=None, logits_soft_cap=0,
    )
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 10, 53]), max_query_len=43,
        sliding_window=None,
    )
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1.), _k_scale=torch.tensor(1.),
        _v_scale=torch.tensor(1.),
    )
    result = module.FlashAttentionImpl._forward_encoder_attention(
        owner, query, query, query, output, metadata, layer,
    )
    assert result is output
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize(
    "setting",
    ["off", "enabled", "classic", "cutlass", "spec", "dcp", "fp8", "window",
     "d128", "invariant"],
)
def test_mixed_pd_graph_policy(monkeypatch, setting):
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm_hcu.platforms import hcu

    monkeypatch.delenv("VLLM_HCU_DISABLE_QSA", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", raising=False)
    if setting != "off":
        monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", "1")
    fa = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(fa.envs, "VLLM_BATCH_INVARIANT", setting == "invariant")
    mode = setting if setting in ("classic", "cutlass") else "varlen"
    monkeypatch.setattr(hcu, "get_hcu_flash_attn_mode", lambda config: mode)
    config = SimpleNamespace(
        speculative_config=object() if setting == "spec" else None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=2 if setting == "dcp" else 1,
        ),
    )
    spec = SimpleNamespace(
        head_size=128 if setting == "d128" else 256,
        dtype=torch.uint8 if setting == "fp8" else torch.bfloat16,
        sliding_window=32 if setting == "window" else None,
    )
    builder = fa.FlashAttentionMetadataBuilder
    assert not fa._SPLIT_PD
    assert fa._use_mixed_pd(config, spec) == (setting == "enabled")
    expected = (
        AttentionCGSupport.UNIFORM_BATCH
        if setting == "enabled" else builder._cudagraph_support
    )
    assert builder.get_cudagraph_support(config, spec) is expected
    group = SimpleNamespace(kv_cache_specs={"other": object(), "attention": spec})
    assert builder.get_cudagraph_support(config, group) is expected


@pytest.mark.parametrize(
    "master,split,legacy,expected",
    [
        (None, "0", False, [5]),
        (None, "1", False, [1, 5]),
        ("0", "0", False, [5]),
        ("0", "1", False, [5]),
        ("1", "0", False, [5]),
        ("1", "1", False, [1, 5]),
        ("0", "1", True, [1, 5]),  # The original QSA policy stays independent.
        ("1", "1", True, [1, 5]),
    ],
)
def test_mixed_pd_switches(monkeypatch, master, split, legacy, expected):
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm_hcu.platforms import hcu

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    if master is not None:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_FLASH_ATTN_SPLIT_PD", split)
    monkeypatch.delenv("VLLM_HCU_DISABLE_QSA", raising=False)
    if legacy:
        monkeypatch.setenv("VLLM_HCU_DISABLE_QSA", "1")
    fa = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(fa.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(hcu, "get_hcu_flash_attn_mode", lambda config=None: "varlen")
    cls = fa.FlashAttentionMetadataBuilder
    monkeypatch.setattr(cls, "_cudagraph_support", AttentionCGSupport.ALWAYS)
    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=1,
        ),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 1, get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 256,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(has_full_cudagraphs=lambda: False),
            max_cudagraph_capture_size=None,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(),
    )
    spec = SimpleNamespace(
        head_size=256, num_kv_heads=1, dtype=torch.bfloat16, block_size=64,
        sliding_window=None,
    )
    builder = cls(spec, ["layer"], config, torch.device("cpu"))
    splits = len(expected) == 2
    assert builder._mixed_pd is (splits and not legacy)
    assert builder.reorder_batch_threshold == (1 if splits else None)
    support = AttentionCGSupport.UNIFORM_BATCH if splits else AttentionCGSupport.ALWAYS
    assert cls.get_cudagraph_support(config, spec) is support
    group = SimpleNamespace(kv_cache_specs={"layer": spec})
    assert cls.get_cudagraph_support(config, group) is support
    _check_mixed_pd_forward(monkeypatch, fa, builder, [0, 1, 6], "switch", expected)


@pytest.mark.parametrize(
    "starts,case,expected",
    [
        ([0, 1, 2, 7, 10], "mixed", [1, 5]),
        ([0, 1, 6], "shared", [1, 5]),
        ([0, 1, 6], "off", [5]),
        ([0, 1, 6], "noncausal", [5]),
        ([0, 1, 6], "sinks", [5]),
        ([0, 1, 6], "softcap", [5]),
        ([0, 1, 6], "alibi", [5]),
        ([0, 1, 6], "scheduler", [5]),
        ([0, 1, 6], "late_scheduler", [5]),
        ([0, 1, 6], "large_page", [5]),
        ([0, 1, 6], "pcp", [5]),
        ([0, 1, 2], "decode", [1]),
        ([0, 5, 8], "prefill", [5]),
        ([0, 1, 6, 7], "interleaved", [5]),
        ([0, 1, 6, 6], "empty", [5]),
    ],
)
def test_mixed_pd_forward_uses_real_paged_rows(monkeypatch, starts, case, expected):
    fa = _load_hcu_flash_attention_module(monkeypatch)
    monkeypatch.setattr(fa, "_SPLIT_PD", False)
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(fa.envs, "VLLM_BATCH_INVARIANT", False)
    builder = _bare_flash_attention_builder(fa)
    builder.aot_schedule = case == "scheduler"
    if builder.aot_schedule:
        monkeypatch.setattr(fa, "get_scheduler_metadata", lambda **kw: torch.tensor([1]))
    builder.kv_cache_spec.sliding_window = None
    builder._mixed_pd = case != "off"
    _check_mixed_pd_forward(monkeypatch, fa, builder, starts, case, expected)


def _check_mixed_pd_forward(monkeypatch, fa, builder, starts, case, expected):
    total = starts[-1]
    common = _padded_draft_metadata(num_actual_tokens=total, query_start_loc=starts)
    common.causal = case != "noncausal"
    if case == "mixed":
        # Graph buffers can extend past the last real request.
        common.query_start_loc = common.query_start_loc_cpu = torch.tensor(
            starts + [total + 64], dtype=torch.int32
        )
        common.seq_lens = torch.tensor([8, 9, 10, 11, 0], dtype=torch.int32)
        common.block_table_tensor = torch.arange(5, dtype=torch.int32)[:, None]
    meta = builder.build(0, common, pcp_plan=object() if case == "pcp" else None)
    assert common.query_start_loc[: common.num_reqs + 1].tolist() == starts
    if case == "scheduler":
        assert meta.split_num_reqs == 0
    if case == "late_scheduler":
        meta.scheduler_metadata = torch.tensor([1])
    if not meta.split_num_reqs:
        assert meta.prefill_query_start_loc is None
    impl = _split_pd_impl(monkeypatch, fa, head_size=256)
    impl.dcp_world_size = 1
    impl.kv_sharing_target_layer_name = "producer" if case == "shared" else None
    impl.sinks = torch.zeros(1) if case == "sinks" else None
    impl.logits_soft_cap = 1.0 if case == "softcap" else 0.0
    impl.alibi_slopes = torch.ones(1) if case == "alibi" else None
    scale = torch.ones(1)
    layer = SimpleNamespace(_q_scale=scale, _k_scale=scale, _v_scale=scale)
    q = torch.zeros(total + 2, 1, 256, dtype=torch.bfloat16)
    out = torch.full_like(q, -1)
    page_size = 128 if case == "large_page" else 64
    cache = torch.zeros(5, 2, page_size, 1, 256, dtype=q.dtype)
    calls = []

    def record(**kw):
        calls.append(kw)
        assert kw["k"].data_ptr() == cache[:, 0].data_ptr()
        assert kw["v"].data_ptr() == cache[:, 1].data_ptr()
        assert kw["s_aux"] is impl.sinks
        kw["out"].fill_(len(calls))

    monkeypatch.setattr(fa, "_select_flash_attn_varlen_func", lambda: record)
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert [kw["max_seqlen_q"] for kw in calls] == expected
    assert torch.all(out[total:] == -1)
    if len(calls) == 1:
        assert "scheduler_metadata" in calls[0]
        return
    if builder._mixed_pd:
        assert calls[1]["cu_seqlens_q"] is meta.prefill_query_start_loc
    boundary = meta.num_decodes
    assert torch.all(out[:boundary] == 1) and torch.all(out[boundary:total] == 2)
    for kw, lo, hi in ((calls[0], 0, boundary), (calls[1], boundary, common.num_reqs)):
        assert kw["cu_seqlens_q"].tolist() == [v - starts[lo] for v in starts[lo:hi + 1]]
        torch.testing.assert_close(kw["block_table"], common.block_table_tensor[lo:hi])
        torch.testing.assert_close(kw["seqused_k"], common.seq_lens[lo:hi])
        assert kw["k_descale"].shape == kw["v_descale"].shape == (hi - lo, 1)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e5m2])
@pytest.mark.parametrize("qlens", [(1, 1), (1, 72)])
def test_qwen3_fa_bi_preserves_public_pages(monkeypatch, cache_dtype, qlens, capsys):
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    monkeypatch.setattr(fa, "_public_fa_bi_enabled", lambda: True)
    monkeypatch.setattr(fa, "_BI_PROBE", "a" * 32)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    # vLLM passes logical BSHD views of interleaved BHSD pages.
    physical = torch.zeros((4, 2, 4, 64, 128), dtype=cache_dtype)
    key, value = physical.transpose(2, 3).unbind(1)
    q = torch.empty(sum(qlens), 32, 128, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    scale = torch.tensor([0.5])

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        assert layout == "bhsd"
        assert k.shape == v.shape == (4, 4, 64, 128)
        assert k.data_ptr() == key.data_ptr() and v.data_ptr() == value.data_ptr()
        assert kwargs["block_table"] is table
        assert kwargs["k_descale"].item() == kwargs["v_descale"].item() == 0.5
        return kwargs["out"].fill_(7)

    wrapped = fa._with_kv_cache_layout(vendor, "flash_attn_varlen_func")
    result = wrapped(
        q,
        key,
        value,
        out=out,
        causal=True,
        block_table=table,
        max_seqlen_q=max(qlens),
        max_seqlen_k=128,
        cu_seqlens_q=torch.tensor([0, 1, sum(qlens)], dtype=torch.int32),
        seqused_k=torch.tensor([128, 72], dtype=torch.int32),
        k_descale=scale.expand(2, 4),
        v_descale=scale.expand(2, 4),
    )
    assert result is out and torch.all(out == 7)
    assert f"public FA BI {fa._BI_PROBE} {cache_dtype} rank=1" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["k", "v"])
def test_qwen3_fa_bi_rejects_malformed_cache_without_raising(monkeypatch, missing):
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    parameters = {
        "q": torch.empty(1, 32, 128, dtype=torch.bfloat16),
        "k": torch.empty(4, 64, 4, 128, dtype=torch.bfloat16),
        "v": torch.empty(4, 64, 4, 128, dtype=torch.bfloat16),
        "causal": True,
        "block_table": torch.zeros(1, 1, dtype=torch.int32),
        "seqused_k": torch.ones(1, dtype=torch.int32),
        "cu_seqlens_q": torch.tensor([0, 1], dtype=torch.int32),
    }
    parameters[missing] = None
    assert fa._supports_public_fa_bi(parameters) is False


@pytest.mark.parametrize(
    "enabled, layout, heads, lse",
    [
        (False, "HND", 32, False),
        (True, "NHD", 32, False),
        (True, "HND", 16, False),
        (True, "HND", 32, True),
    ],
)
def test_qwen3_fa_bi_keeps_strided_fallback(monkeypatch, enabled, layout, heads, lse, capsys):
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout=layout)
    monkeypatch.setattr(fa, "_BI_PROBE", "a" * 32)
    monkeypatch.setattr(fa, "_public_fa_bi_enabled", lambda: enabled)
    monkeypatch.setattr(fa, "_strided_b16_paged_fwd", lambda params: "strided")
    physical = torch.empty(4, 2, 4, 64, 128, dtype=torch.bfloat16)
    key, value = physical.transpose(2, 3).unbind(1)

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        pytest.fail("unexpected public FA routing")

    wrapped = fa._with_kv_cache_layout(vendor, "flash_attn_varlen_func")
    result = wrapped(
        q=torch.empty(2, heads, 128, dtype=torch.bfloat16),
        k=key,
        v=value,
        causal=True,
        return_softmax_lse=lse,
        max_seqlen_q=1,
        max_seqlen_k=128,
        cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        seqused_k=torch.tensor([128, 72], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )
    assert result == "strided"
    assert "public FA BI" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "vllm_bi, fa_bi, arch, expected",
    [
        (False, True, "gfx936", False),
        (True, False, "gfx936", False),
        (True, None, "gfx936", False),
        (True, "0", "gfx936", False),
        (True, "1", "gfx936", True),
        (True, True, "gfx938", False),
        (True, True, "gfx936", True),
    ],
)
def test_qwen3_fa_bi_switches(monkeypatch, vllm_bi, fa_bi, arch, expected):
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="HND")
    interface = SimpleNamespace()
    if fa_bi is not None:
        interface.FA_BATCH_INVARIANCE_ENABLE = fa_bi
    monkeypatch.setattr(
        sys.modules["flash_attn"], "flash_attn_interface", interface, raising=False
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(envs=SimpleNamespace(VLLM_BATCH_INVARIANT=vllm_bi)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_hcu.platforms.hcu",
        SimpleNamespace(_get_gcn_arch_name=lambda: arch),
    )
    assert fa._public_fa_bi_enabled() is expected


@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
@pytest.mark.parametrize("rank", [0, 1, 4])
@pytest.mark.parametrize("kscale,host_proof,master,native_expected", [
    (.75, True, True, False), (1., False, True, False),
    (1., True, False, False), (1., True, True, True),
])
def test_legacy_large_cache_scale_cancellation_and_master(
    monkeypatch, layout, rank, kscale, host_proof, master, native_expected,
):
    monkeypatch.setenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", "1")
    from vllm_hcu.v1.attention._legacy_pa_scale import with_legacy_unit_k_scale
    fa, _ = _load_hcu_fa_utils_module(monkeypatch, kv_cache_layout="NHD")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(int(master)))
    monkeypatch.setattr(fa, "supports_legacy_strided_e5m2_pa", lambda _: True)
    shape = (2, 64, 256) if layout == "bhsd" else (64, 2, 256)
    key, value = torch.empty(32769, 2, *shape, device="meta", dtype=torch.float8_e5m2).unbind(1)
    query = torch.tensor([1.015625, 1.5234375], dtype=torch.bfloat16).repeat(128).expand(1, 16, 256).contiguous()
    scalar_shape = () if rank == 0 else (1,) * rank
    kscale_tensor = torch.full(scalar_shape, kscale)
    vscale_tensor = torch.full(scalar_shape, .25)
    calls = []
    keys = torch.tensor([3., -2.]).repeat(128)
    keys = torch.stack((keys, -keys))

    def native(**a):
        calls.append("native")
        assert a['q'].shape == query.shape
        scores = (a['q'].float() @ keys.T) / 16
        return (scores.softmax(-1)[..., 0] - scores.softmax(-1)[..., 1])[..., None].expand_as(query).bfloat16().clone()

    def core(**a):
        calls.append("core")
        assert a['k_descale'].ndim == a['v_descale'].ndim == 0
        # Same K-side dequantization/rounding as the stride-aware Core route.
        k = (keys * a['k_descale']).bfloat16().float()
        scores = (a['q'].float() @ k.T) / 16
        result = (scores.softmax(-1)[..., 0] - scores.softmax(-1)[..., 1]) * a['v_descale']
        a['out'].copy_(result[..., None].expand_as(query))

    stub = ModuleType('vllm.v1.attention.ops.triton_unified_attention')
    stub.unified_attention = core
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(fa, '_flash_attn_varlen_func', native)

    @with_legacy_unit_k_scale
    def call(_, layer):
        return fa.run_paged_attention(native, dict(q=query, k=key, v=value, layout=layout,
            block_table=torch.tensor([[32768]], dtype=torch.int32),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
            seqused_k=torch.tensor([2], dtype=torch.int32), max_seqlen_q=1,
            max_seqlen_k=2, causal=True, softmax_scale=1/16,
            k_descale=kscale_tensor, v_descale=vscale_tensor))
    result = call(None, SimpleNamespace(_k_scale_float=kscale if host_proof else None))
    assert calls == ['native' if native_expected else 'core']
    assert result.shape == query.shape
    torch.testing.assert_close(result, torch.zeros_like(result), atol=.003, rtol=0)
    # This is the actual previous BF16-Q scaling counterexample, not a tolerance change.
    if kscale == .75:
        old_scores = (query.float().mul(kscale).bfloat16().float() @ keys.T) / 16
        assert (old_scores.softmax(-1)[..., 0] - old_scores.softmax(-1)[..., 1]).abs().max() > .003


def test_legacy_host_scale_scope_restores_on_exception(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_QWEN_LEGACY_E5M2_PA", "1")
    from vllm_hcu.v1.attention._legacy_pa_scale import legacy_k_scale_unit, with_legacy_unit_k_scale
    @with_legacy_unit_k_scale
    def run(_, layer):
        assert legacy_k_scale_unit.get()
        raise ValueError('original failure')
    assert not legacy_k_scale_unit.get()
    with pytest.raises(ValueError, match='original failure'):
        run(None, SimpleNamespace(_k_scale_float=1.))
    assert not legacy_k_scale_unit.get()
