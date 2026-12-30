# SPDX-License-Identifier: Apache-2.0
"""Host contracts for mixed prefill, independent of device kernel execution."""

import functools
import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.fixtures.flash_attention import stub_flash_attn_extensions
from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries
from vllm_hcu.gfx936_fusions import _install_flash_geometry
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator, OptionalPatchUnavailable
from vllm_hcu.patch.runtime_state import PatchRegistry, PatchStatus


def _postprocess(original):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        return original(*args, **kwargs).add_(7)

    return wrapped


@pytest.fixture
def runtime(monkeypatch, request):
    stub_flash_attn_extensions(monkeypatch)
    stub_fusion_binaries(monkeypatch)

    def flash_attn_varlen_func(q, k, v, *, layout, **kwargs):
        return kwargs["out"].fill_(2).add_(kwargs.get("softcap", 0))

    vendor = FunctionType(flash_attn_varlen_func.__code__,
                          {"__name__": "flash_attn.flash_attn_interface"})
    target = getattr(request, "param", None)
    if target == "vendor":
        vendor = _postprocess(vendor)
    monkeypatch.setattr(sys.modules["flash_attn"], "flash_attn_varlen_func", vendor)
    from vllm_hcu.v1.attention.backends import fa_utils

    dispatch = load_provider(monkeypatch, "attention.dispatch")
    path = Path(dispatch.__file__).parents[1] / "policy" / "attention.json"
    cells = json.loads(path.read_text())["cells"]
    routes = []
    record = dispatch.record
    monkeypatch.setattr(dispatch, "load_policy", lambda: cells)
    monkeypatch.setattr(dispatch, "record", lambda cell, name, count: routes.append(name))
    monkeypatch.setattr(dispatch, "eager", lambda query: True)
    monkeypatch.setattr(fa_utils, "_flash_attn_layout", lambda: "bhsd")

    class Builder:
        vllm_config = SimpleNamespace(speculative_config=None)

        def build(self, prefix, meta):
            return meta

    backend = SimpleNamespace(FlashAttentionMetadataBuilder=Builder)
    dispatch.install_hcu_metadata(backend)
    return SimpleNamespace(backend=backend, utils=fa_utils, routes=routes, builder=Builder(),
                           dispatch=dispatch, record=record, target=target)


def _batch(runtime, suffix, blocks=64, interleaved=True, device="meta", *,
           lead=2, prompts=1, padding=0):
    batch = lead + prompts
    count = lead + prompts * suffix
    sizes = [0] + [1] * lead + [suffix] * prompts + [64] * padding
    starts = torch.tensor(sizes).cumsum(0, dtype=torch.int32)
    lengths = torch.full((batch + padding,), 4096, dtype=torch.int32)
    # Last physical page, with a non-contiguous row stride.
    table = torch.full((batch + padding, 68), blocks - 1, dtype=torch.int32, device=device)[:, :64]
    meta = runtime.builder.build(0, SimpleNamespace(
        num_reqs=batch, num_actual_tokens=count, max_query_len=suffix, max_seq_len=4096,
        query_start_loc_cpu=starts, query_start_loc=starts.to(device),
        seq_lens_cpu_upper_bound=lengths, seq_lens=lengths.to(device), block_table=table,
        causal=True, use_cascade=False, scheduler_metadata=None, sliding_window=None,
        num_decodes=lead, num_decode_tokens=lead, decode_query_len=1, prefill_max_query_len=suffix,
    ))
    axes = (blocks, 2) if interleaved else (2, blocks)
    cache = torch.empty(*axes, 2, 64, 256, dtype=torch.float8_e5m2, device=device)
    k, v = cache.transpose(-2, -3).unbind(int(interleaved))
    query = torch.empty(count + padding, 16, 256, dtype=torch.bfloat16, device=device)
    impl = SimpleNamespace(
        batch_invariant_enabled=False, supports_quant_query_input=False,
        scale=0.0625, alibi_slopes=None,
        logits_soft_cap=0.0, sinks=None, sliding_window=(-1, -1),
        num_kv_heads=2, dcp_world_size=1, kv_cache_dtype="fp8_e5m2", vllm_flash_attn_version=2,
    )
    unit = torch.ones(1, device=device)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0, _k_scale=unit, _v_scale=unit)
    return impl, layer, query, k, v, torch.empty_like(query), meta, [-1, -1]


@pytest.mark.parametrize("lead,suffix,blocks,route", [
    (0, 512, 64, "compact_8"), (1, 512, 64, "compact_8_fixed"),
    (1, 17, 64, "grouped_4"), (0, 512, 32769, "compact_64bit"),
    (1, 512, 32769, "stride_aware"),
])
def test_batch_invariance_keeps_native_prefill(runtime, monkeypatch, lead, suffix, blocks, route):
    args = _batch(runtime, suffix, blocks, lead=lead)
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    grouped = load_provider(monkeypatch, "attention.grouped_rows")
    monkeypatch.setattr(compact, "compact", lambda *args: None)
    monkeypatch.setattr(grouped, "grouped", lambda *args: None)
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention", lambda p: None)

    args[0].batch_invariant_enabled = True
    assert not runtime.backend._gfx936_prefill(*args)
    assert not runtime.routes
    args[0].batch_invariant_enabled = False
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == [route]


@pytest.mark.parametrize("lead,suffix", [(1, 5), (2, 5), (2, 129), (2, 2049)])
@pytest.mark.parametrize("interleaved,limit", [(False, 65535), (True, 32768)])
def test_page_span_checked_before_any_subcall(runtime, monkeypatch, lead, suffix, interleaved, limit):
    calls = []
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention", calls.append)
    args = _batch(runtime, suffix, limit + 1, interleaved, lead=lead)
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == ["stride_aware"]
    (params,) = calls
    assert params["q"].size(0) == lead + suffix
    assert params["block_table"] is args[6].block_table
    assert params["k"].stride(0) == 32768 * (2 if interleaved else 1)
    small = _batch(runtime, suffix, limit, interleaved)
    k, v = small[3:5]
    pages = runtime.utils.prepare_native_pa_pages(
        k.transpose(1, 2), v.transpose(1, 2), small[6].block_table)
    assert pages[0].size(0) == 65535


class Launch:
    def __init__(self, fn, kernel_hash=None):
        self.run = fn
        self.hash = kernel_hash

    def __getitem__(self, grid):
        return self.run


@pytest.mark.parametrize("suffix,route", [(5, "grouped_4"), (129, "compact_8_fixed"),
                                          (2049, "compact_16")])
def test_interleaved_pages_and_partial_group(runtime, monkeypatch, suffix, route):
    args = _batch(runtime, suffix, device="cpu")
    args[6].block_table[1].fill_(31)
    args[6].block_table[2].fill_(7)
    native = sys.modules["flash_attn_2_cuda"]
    calls = []

    def group(cu, lens, table, pages, *rest, **kwargs):
        assert table.is_contiguous()
        assert table[:, 0].tolist() == [126, 62, 14]
        pages.copy_(table[-1].expand_as(pages))

    def pack(key, value, lens, table, cu, kbuf, vbuf, ck, *rest, **kwargs):
        assert key.stride(0) == value.stride(0) == 65536
        assert table[:, 0].tolist() == [63, 31, 7]
        ck[0], ck[1] = 0, lens[-1]

    def pa(out, q, k, v, scale, table, *rest):
        assert k.is_contiguous() and v.is_contiguous() and table.is_contiguous()
        assert k.size(0) == v.size(0) == 127
        assert k.data_ptr() == args[3].data_ptr() and v.data_ptr() == args[4].data_ptr()
        assert table[:, 0].tolist() == ([126, 62] if q.size(1) == 1 else [14, 14])
        calls.append(tuple(q.shape[:2]))

    grouped = load_provider(monkeypatch, "attention.grouped_rows")
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    monkeypatch.setattr(grouped, "_group_meta", Launch(group))
    monkeypatch.setattr(grouped, "_copy_rows", Launch(lambda *a, **kw: None))
    monkeypatch.setattr(compact, "_pack", Launch(pack))
    native.paged_attention = pa
    native.fwd = lambda *a: calls.append("fixed")
    native.varlen_fwd = lambda *a: calls.append("varlen")
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == [route]
    assert calls == [(2, 1), {5: (2, 4), 129: "fixed", 2049: "varlen"}[suffix]]


def test_pack_only_falls_back_for_qualified_pure_prompt_misses(runtime, monkeypatch):
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    binary, fallback = Mock(), Mock()
    monkeypatch.setattr(compact, "_pack", Launch(binary, compact._PACK_ABI))
    monkeypatch.setitem(sys.modules, "vllm_hcu.ops.qwen_prompt_pack",
                        SimpleNamespace(pack_prompt={(17, 2, 1): fallback}))
    _, _, _, k, v, _, meta, _ = _batch(runtime, 129, lead=0)
    p = dict(k=k.transpose(1, 2), v=v.transpose(1, 2), seqused_k=meta.seq_lens,
             block_table=meta.block_table, cu_seqlens_q=meta.query_start_loc)
    ck, cq = torch.empty((2, 2), dtype=torch.int32).unbind()

    def launch(lead=0):
        compact._pack_kv(p, None, None, ck, cq, lead, 8, 129)

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    launch()
    binary.assert_called_once()
    binary.side_effect = ValueError("bad launch")
    with pytest.raises(ValueError, match="bad launch"):
        launch()
    binary.side_effect = compact.BinaryUnavailable()
    with pytest.raises(compact.BinaryUnavailable):
        launch(lead=1)
    compact._pack.hash = "unknown"
    with pytest.raises(compact.BinaryUnavailable):
        launch()
    compact._pack.hash = compact._PACK_ABI
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(compact.BinaryUnavailable):
        launch()
    fallback.assert_not_called()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    launch()
    assert len(binary.call_args.args) == 20
    fallback.assert_called_once_with(*binary.call_args.args, num_warps=4)
    # Large page offsets must never reach the binary, even on a cache hit.
    binary.reset_mock()
    binary.side_effect = None
    fallback.reset_mock()
    compact._pack_kv(p, None, None, ck, cq, 0, 8, 129, wide=True)
    binary.assert_not_called()
    fallback.assert_called_once()
    fallback.reset_mock()
    compact._pack_kv(p, None, None, ck, cq, 0, 8, 129, stride=544)
    binary.assert_not_called()
    assert fallback.call_args.args[-1] == 544
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    with pytest.raises(compact.BinaryUnavailable):
        compact._pack_kv(p, None, None, ck, cq, 0, 8, 129, stride=544)


@pytest.mark.parametrize("live", [129, 4095])
def test_compact_varlen_clears_masked_tile_after_prompt_pack(runtime, monkeypatch, live):
    args = _batch(runtime, 129, device="cpu", lead=0)
    args[6].seq_lens.fill_(live)  # The builder recorded a 4096-token upper bound.
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    missing = runtime.dispatch.BinaryUnavailable

    def miss(*args, **kwargs):
        raise missing("no matching pack binary")

    def pack(k, v, lens, table, cu, kbuf, vbuf, ck, cq, *args, **kwargs):
        ck[0], ck[1] = 0, lens[0]
        cq.copy_(cu)
        for buf in (kbuf, vbuf):
            buf.fill_(float("nan"))
            buf[:live].fill_(1)

    def varlen(q, k, v, out, *args):
        for buf in (k, v):
            assert (buf[:live] == 1).all()
            assert buf.size(0) >= live + 256
            assert (buf[live:live + 256] == 0).all()
        out.fill_(1)

    grid = (512, 2, 1)
    source = SimpleNamespace(pack_prompt={grid: pack})
    monkeypatch.setitem(sys.modules, "vllm_hcu.ops.qwen_prompt_pack", source)
    monkeypatch.setattr(compact, "_pack", Launch(miss, compact._PACK_ABI))
    monkeypatch.setattr(compact.native, "varlen_fwd", varlen)
    args[5].zero_()
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == ["compact_8"] and (args[5] == 1).all()


@pytest.mark.parametrize("name", ["_k_scale_float", "_v_scale_float"])
def test_prefill_requires_host_unit_scale(runtime, name):
    args = _batch(runtime, 129, lead=0)
    setattr(args[1], name, torch.ones(1, device="meta"))
    assert not runtime.backend._gfx936_prefill(*args)
    assert not runtime.routes


@pytest.mark.parametrize("field", ["query_start_loc", "seq_lens", "block_table"])
def test_sliced_metadata_cannot_use_parent_geometry(runtime, field):
    args = _batch(runtime, 5)
    meta = args[6]
    setattr(meta, field, getattr(meta, field)[1:])
    assert not runtime.backend._gfx936_prefill(*args)
    assert not runtime.routes


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("suffix,route", [(5, "grouped_4"), (129, "compact_8_fixed"),
                                          (2049, "compact_16")])
def test_full_batch_selected_before_split_pd(runtime, monkeypatch, split, suffix, route):
    from vllm_hcu.v1.attention.backends import flash_attn as fa

    grouped = load_provider(monkeypatch, "attention.grouped_rows")
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    monkeypatch.setattr(grouped, "grouped", lambda *args: None)
    monkeypatch.setattr(compact, "compact", lambda *args: None)
    monkeypatch.setattr(fa, "_gfx936_prefill", runtime.backend._gfx936_prefill)
    monkeypatch.setattr(fa, "_SPLIT_PD", split)
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")
    native = []

    def trace_native(kwargs):
        # Trace below the public entry so custom dispatch still gets considered.
        native.append(kwargs["q"].size(0))
        return False

    monkeypatch.setattr(runtime.utils, "_uses_direct_paged_attention", trace_native)
    cfg, layer, q, k, v, out, meta, _ = _batch(runtime, suffix)
    impl = object.__new__(fa.FlashAttentionImpl)
    vars(impl).update(vars(cfg), attn_type=fa.AttentionType.DECODER)
    cache = torch.stack((k, v), dim=1).transpose(2, 3).contiguous().transpose(2, 3)
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert runtime.routes == [route]
    assert not native
    # A batch built before the switch changed must also go native.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not hasattr(_batch(runtime, suffix)[6], "_gfx936_attention_geometry")
    assert not runtime.backend._gfx936_prefill(impl, layer, q, k, v, out, meta, None)
    with monkeypatch.context() as disabled:
        disabled.setattr(fa, "_gfx936_prefill", lambda *args: pytest.fail("entered prefill"))
        assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert native == ([2, suffix] if split else [2 + suffix])
    assert runtime.routes == [route]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    native.clear()
    layer._k_scale_float = 2.0
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert native == ([2, suffix] if split else [2 + suffix])


@pytest.mark.parametrize("runtime", [
    "vendor", "entry", "selector", "paged", "class", "instance", "rebound",
    "vendor_code", "entry_code", "selector_code", "paged_code", "split_code",
], indirect=True)
def test_prefill_preserves_varlen_postprocessing(runtime, monkeypatch):
    from vllm_hcu.v1.attention.backends import flash_attn as fa

    target = runtime.target
    cfg, layer, q, k, v, out, meta, _ = _batch(runtime, 5, device="cpu")
    impl = object.__new__(fa.FlashAttentionImpl)
    vars(impl).update(vars(cfg), attn_type=fa.AttentionType.DECODER)
    cache = torch.stack((k, v), dim=1).transpose(2, 3).contiguous().transpose(2, 3)
    grouped = load_provider(monkeypatch, "attention.grouped_rows")
    monkeypatch.setattr(grouped, "grouped", lambda p, *args: p["out"].fill_(2))
    monkeypatch.setattr(fa, "_gfx936_prefill", runtime.backend._gfx936_prefill)
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")
    monkeypatch.setattr(fa, "_SPLIT_PD", target in ("class", "instance", "rebound", "split_code"))
    monkeypatch.setattr(runtime.utils, "_uses_direct_paged_attention", lambda _: False)

    with monkeypatch.context() as patch:
        expected = 9
        if target == "entry":
            patch.setattr(fa, "flash_attn_varlen_func", _postprocess(fa.flash_attn_varlen_func))
        elif target == "selector":
            patch.setattr(fa, "_select_flash_attn_varlen_func",
                          lambda: _postprocess(fa.flash_attn_varlen_func))
        elif target == "paged":
            patch.setattr(runtime.utils, "run_paged_attention",
                          _postprocess(runtime.utils.run_paged_attention))
        elif target in ("class", "instance"):
            owner = type(impl) if target == "class" else impl
            patch.setattr(owner, "_forward_split_pd", _postprocess(owner._forward_split_pd))
        elif target == "rebound":
            other = object.__new__(type(impl))
            vars(other).update(vars(impl), logits_soft_cap=7)
            patch.setattr(impl, "_forward_split_pd", other._forward_split_pd)
        elif target == "vendor_code":
            def replacement(q, k, v, *, layout, **kwargs):
                return kwargs["out"].fill_(2).add_(7)

            patch.setattr(runtime.utils._flash_attn_varlen_func, "__code__", replacement.__code__)
        elif target.endswith("_code"):
            # Even a cloned code object invalidates the original dispatch contract.
            fn = {
                "entry_code": fa.flash_attn_varlen_func,
                "paged_code": runtime.utils.run_paged_attention,
                "split_code": type(impl)._forward_split_pd,
                "selector_code": fa._select_flash_attn_varlen_func,
            }[target]
            patch.setattr(fn, "__code__", fn.__code__.replace())
            expected = 2
        assert impl.forward(layer, q, q, q, cache, meta, out) is out
        assert (out == expected).all() and not runtime.routes

    if target != "vendor":  # The preinstalled wrapper lives inside the adapter.
        assert impl.forward(layer, q, q, q, cache, meta, out) is out
        assert (out == 2).all() and runtime.routes == ["grouped_4"]


@pytest.mark.parametrize("last,speculative", [(1, False), (3, True)])
def test_large_cache_keeps_mixed_suffix_on_stride_aware(runtime, monkeypatch, last, speculative):
    runtime.builder.vllm_config = SimpleNamespace(speculative_config=object() if speculative else None)
    args = _batch(runtime, 129, 65537, lead=0, prompts=2)
    meta = args[6]
    meta.num_actual_tokens = 129 + last
    meta.query_start_loc_cpu[-1] = meta.num_actual_tokens
    meta.query_start_loc = meta.query_start_loc_cpu.to(meta.seq_lens.device)
    runtime.builder.build(0, meta)
    calls = []
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention", calls.append)
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == ["stride_aware"]
    assert calls[0]["q"].size(0) == meta.num_actual_tokens


@pytest.mark.parametrize("prompts", [1, 2])
@pytest.mark.parametrize("interleaved,blocks,expected", [
    (False, 65535, "compact_8"), (False, 65536, "compact_64bit"),
    (True, 32768, "compact_8"), (True, 32769, "compact_64bit"),
    (True, 65537, "compact_64bit"),
])
def test_pure_prompt_checks_span_before_pack(
    runtime, monkeypatch, prompts, interleaved, blocks, expected,
):
    args = _batch(runtime, 129, blocks, interleaved, lead=0, prompts=prompts)
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    calls = []

    def pack(params, lead, *rest):
        assert lead == 0
        pages = rest[-1]
        assert pages is None or pages[2] is None  # no PA table for pure prefill
        calls.append(("compact_64bit" if pages is None else "compact_8", params))

    monkeypatch.setattr(compact, "compact", pack)
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention",
                        lambda params: calls.append(("stride_aware", params)))
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == [expected]
    ((route, params),) = calls
    assert route == expected
    assert params["q"].size(0) == 129 * prompts
    assert params["block_table"] is args[6].block_table
    for name in ("k", "v"):
        cache = params[name]
        assert cache.size(0) == blocks
        assert cache.stride(0) == (65536 if interleaved else 32768)
        if blocks == 65537:
            assert (blocks - 1) * cache.stride(0) * cache.element_size() == 2**32


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
def test_padded_mixed_batch_only_writes_real_tokens(runtime, monkeypatch, split, overflow):
    from vllm_hcu.v1.attention.backends import flash_attn as fa

    # Small CPU buffers let us check output sentinels on both dispatch paths.
    cfg, layer, q, k, v, out, meta, _ = _batch(runtime, 5, device="cpu", padding=2)
    meta.split_num_reqs = 0 if split else 3
    out.fill_(-1)
    impl = object.__new__(fa.FlashAttentionImpl)
    vars(impl).update(vars(cfg), attn_type=fa.AttentionType.DECODER)
    cache = torch.stack((k, v), dim=1).transpose(2, 3).contiguous().transpose(2, 3)
    if overflow:
        monkeypatch.setattr(runtime.utils, "prepare_native_pa_pages", lambda *a: None)

    def consume(p, *args):
        assert p["cu_seqlens_q"].tolist() == [0, 1, 2, 7]
        assert p["seqused_k"].numel() == p["block_table"].size(0) == 3
        assert p["q"].size(0) == 7
        p["out"].fill_(1)

    grouped = load_provider(monkeypatch, "attention.grouped_rows")
    monkeypatch.setattr(grouped, "grouped", consume)
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention", consume)
    monkeypatch.setattr(fa, "_gfx936_prefill", runtime.backend._gfx936_prefill)
    monkeypatch.setattr(fa, "_SPLIT_PD", split)
    monkeypatch.setattr(fa, "_get_flash_attn_mode", lambda: "varlen")
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert runtime.routes == ["stride_aware" if overflow else "grouped_4"]
    assert (out[:7] == 1).all() and (out[7:] == -1).all()
    assert meta.query_start_loc.numel() == 6 and meta.block_table.size(0) == 5


@pytest.mark.parametrize("binary", ["matched", "different", "unreadable", "no_path"])
def test_backend_import_requires_verified_binary(monkeypatch, tmp_path, caplog, binary):
    stub_flash_attn_extensions(monkeypatch)
    stub_fusion_binaries(monkeypatch)
    dispatch = load_provider(monkeypatch, "attention.dispatch")
    path = tmp_path / "backend.so"
    if binary in ("matched", "different"):
        path.write_bytes(binary.encode())
    if binary != "no_path":
        sys.modules["flash_attn_2_cuda"].__file__ = str(path)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "backend_sha256": hashlib.sha256(b"matched").hexdigest(), "cells": {},
    }))
    monkeypatch.setattr(dispatch, "_POLICY_PATH", policy)
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    name = "vllm_hcu.v1.attention.backends.flash_attn"
    original = []

    def install(module):
        original.append((module.FlashAttentionMetadataBuilder.build, module._gfx936_prefill))
        _install_flash_geometry(module)

    try:
        coordinator.install()
        coordinator.register_callback("test.gfx936", name, install)
        backend = importlib.import_module(name)
        assert importlib.import_module(name) is backend
        ((build, hook),) = original
        if binary == "matched":
            assert registry.get("test.gfx936").status is PatchStatus.APPLIED
            assert backend.FlashAttentionMetadataBuilder.build.__wrapped__ is build
            assert callable(backend._gfx936_prefill)
            assert "Skipping gfx936 prefill" not in caplog.text
        else:
            assert registry.get("test.gfx936").status is PatchStatus.SKIPPED
            with pytest.raises(OptionalPatchUnavailable):
                _install_flash_geometry(backend)
            assert backend.FlashAttentionMetadataBuilder.build is build
            assert backend._gfx936_prefill is hook is None
            assert caplog.text.count("Skipping gfx936 prefill") == 1
    finally:
        coordinator.uninstall()


@pytest.mark.parametrize("failure", ["directory", "write"])
def test_route_audit_never_replays_attention(runtime, tmp_path, monkeypatch, caplog, failure):
    import os
    from unittest.mock import Mock

    folder = tmp_path / "audit"
    monkeypatch.setenv("VLLM_HCU_GFX936_ATTN_AUDIT", str(folder))
    monkeypatch.delenv("VLLM_HCU_GFX936_AUDIT_AFTER", raising=False)
    monkeypatch.setattr(runtime.dispatch, "record", runtime.record)
    if failure == "directory":
        folder.touch()
    else:
        stream = Mock()
        stream.write.side_effect = OSError("disk full")
        runtime.dispatch._route_audit(os.getpid()).log = stream
    args = _batch(runtime, 129, lead=0, device="cpu")
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    calls = []

    def consume(params, *rest):
        calls.append(1)
        params["out"].fill_(len(calls))

    monkeypatch.setattr(compact, "compact", consume)
    for expected in (1, 2):
        assert runtime.backend._gfx936_prefill(*args)
        assert len(calls) == expected
        assert torch.all(args[5] == expected)
    assert caplog.text.count("Disabling gfx936 audit") == 1
    if failure == "write":
        stream.close.assert_called_once()


def test_master_off_after_install_skips_gdn_join(monkeypatch):
    stub_fusion_binaries(monkeypatch)
    gdn = load_provider(monkeypatch, "gdn")
    monkeypatch.setattr(gdn, "eager", lambda x: True)
    policy = SimpleNamespace(config=lambda *a: {"native_cat": True}, observe=lambda *a: None)
    join = gdn.Gdn(policy).join
    decode, prefill = torch.ones(1, 1, 2, 4), torch.zeros(1, 4, 2, 4)
    expected = torch.cat((decode, prefill), dim=1)
    for enabled in (True, False, True):
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", str(enabled))
        out = torch.full((5, 2, 4), -1.)
        value, joined = join(decode, prefill, out, 5, None)
        assert joined is enabled
        torch.testing.assert_close(value, expected)
        if not enabled:
            assert torch.all(out == -1)


@pytest.mark.parametrize("enabled,capacity,max_q,expected", [
    (False, 8192, 4096, 512),
    (True, 8191, 4096, 512),
    (True, 8192, 1087, 512),
    (True, 8192, 1088, 544),
    (True, 40960, 4096, 544),
    (True, 40961, 4096, 512),
])
def test_prompt_pack_stride(runtime, monkeypatch, enabled, capacity, max_q, expected):
    compact = load_provider(monkeypatch, "attention.compact_prefill")
    monkeypatch.setattr(compact, "_PAD_PROMPT", enabled)
    p = dict(q=torch.empty(max_q, 1), out=torch.empty(max_q, 1),
             cu_seqlens_q=torch.tensor([0, max_q]), max_seqlen_q=max_q,
             softmax_scale=.0625)

    def pack(params, k, v, ck, cq, lead, rows, max_k, wide, stride):
        assert stride == expected == k.stride(0) == v.stride(0)
        ck.copy_(torch.tensor([0, max_q]))
        k[max_q:max_q + 256].fill_(1)
        v[max_q:max_q + 256].fill_(1)

    def check(q, k, v, *args):
        assert not k[max_q:max_q + 256].count_nonzero()
        assert not v[max_q:max_q + 256].count_nonzero()

    monkeypatch.setattr(compact, "_pack_kv", pack)
    compact.native.varlen_fwd = check
    compact.compact(p, 0, 8, capacity, capacity, False, None)
