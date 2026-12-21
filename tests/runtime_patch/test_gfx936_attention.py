# SPDX-License-Identifier: Apache-2.0
"""Host contracts for mixed prefill, independent of device kernel execution."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.fixtures.flash_attention import stub_flash_attn_extensions
from tests.fixtures.gfx936 import load_provider, stub_fusion_binaries


@pytest.fixture
def runtime(monkeypatch):
    stub_flash_attn_extensions(monkeypatch)
    stub_fusion_binaries(monkeypatch)
    from vllm_hcu.v1.attention.backends import fa_utils

    dispatch = load_provider(monkeypatch, "attention.dispatch")
    path = Path(dispatch.__file__).parents[1] / "policy" / "attention.json"
    cells = json.loads(path.read_text())["cells"]
    routes = []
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
    return SimpleNamespace(backend=backend, utils=fa_utils, routes=routes, builder=Builder())


def _batch(runtime, suffix, blocks=64, interleaved=True, device="meta"):
    starts = torch.tensor([0, 1, 2, 2 + suffix], dtype=torch.int32)
    lengths = torch.full((3,), 4096, dtype=torch.int32)
    # Last physical page, with a non-contiguous row stride.
    table = torch.full((3, 68), blocks - 1, dtype=torch.int32, device=device)[:, :64]
    meta = runtime.builder.build(0, SimpleNamespace(
        num_reqs=3, num_actual_tokens=2 + suffix, max_query_len=suffix, max_seq_len=4096,
        query_start_loc_cpu=starts, query_start_loc=starts.to(device),
        seq_lens_cpu_upper_bound=lengths, seq_lens=lengths.to(device), block_table=table,
        causal=True, use_cascade=False, scheduler_metadata=None, sliding_window=None,
        num_decodes=2, num_decode_tokens=2, decode_query_len=1, prefill_max_query_len=suffix,
    ))
    axes = (blocks, 2) if interleaved else (2, blocks)
    cache = torch.empty(*axes, 2, 64, 256, dtype=torch.float8_e5m2, device=device)
    k, v = cache.transpose(-2, -3).unbind(int(interleaved))
    query = torch.empty(2 + suffix, 16, 256, dtype=torch.bfloat16, device=device)
    impl = SimpleNamespace(
        supports_quant_query_input=False, scale=0.0625, alibi_slopes=None,
        logits_soft_cap=0.0, sinks=None, sliding_window=(-1, -1),
        num_kv_heads=2, dcp_world_size=1, kv_cache_dtype="fp8_e5m2", vllm_flash_attn_version=2,
    )
    unit = torch.ones(1, device=device)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0, _k_scale=unit, _v_scale=unit)
    return impl, layer, query, k, v, torch.empty_like(query), meta, [-1, -1]


@pytest.mark.parametrize("suffix", [5, 129, 2049])
@pytest.mark.parametrize("interleaved,limit", [(False, 65535), (True, 32768)])
def test_page_span_checked_before_any_subcall(runtime, monkeypatch, suffix, interleaved, limit):
    calls = []
    monkeypatch.setattr(runtime.utils, "_run_stride_aware_paged_attention", calls.append)
    args = _batch(runtime, suffix, limit + 1, interleaved)
    assert runtime.backend._gfx936_prefill(*args)
    assert runtime.routes == ["stride_aware"]
    (params,) = calls
    assert params["q"].size(0) == 2 + suffix
    assert params["block_table"] is args[6].block_table
    assert params["k"].stride(0) == 32768 * (2 if interleaved else 1)
    small = _batch(runtime, suffix, limit, interleaved)
    k, v = small[3:5]
    pages = runtime.utils.prepare_native_pa_pages(
        k.transpose(1, 2), v.transpose(1, 2), small[6].block_table)
    assert pages[0].size(0) == 65535


@pytest.mark.parametrize("suffix,route", [(5, "grouped_4"), (129, "compact_8_fixed"),
                                          (2049, "compact_16")])
def test_interleaved_pages_and_partial_group(runtime, monkeypatch, suffix, route):
    args = _batch(runtime, suffix, device="cpu")
    args[6].block_table[1].fill_(31)
    args[6].block_table[2].fill_(7)
    native = sys.modules["flash_attn_2_cuda"]
    calls = []

    class Launch:
        def __init__(self, fn):
            self.run = fn

        def __getitem__(self, grid):
            return self.run

    def group(cu, lens, table, pages, *rest, **kwargs):
        assert table.is_contiguous()
        assert table[:, 0].tolist() == [126, 62, 14]
        pages.copy_(table[-1].expand_as(pages))

    def pack(key, value, lens, table, *rest, **kwargs):
        assert key.stride(0) == value.stride(0) == 65536
        assert table[:, 0].tolist() == [63, 31, 7]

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
    monkeypatch.setattr(fa, "flash_attn_varlen_func", lambda **kw: native.append(kw["q"].size(0)))
    cfg, layer, q, k, v, out, meta, _ = _batch(runtime, suffix)
    impl = object.__new__(fa.FlashAttentionImpl)
    vars(impl).update(vars(cfg), attn_type=fa.AttentionType.DECODER)
    cache = torch.stack((k, v), dim=1).transpose(2, 3).contiguous().transpose(2, 3)
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert runtime.routes == [route]
    assert not native
    layer._k_scale_float = 2.0
    assert impl.forward(layer, q, q, q, cache, meta, out) is out
    assert native == ([2, suffix] if split else [2 + suffix])
