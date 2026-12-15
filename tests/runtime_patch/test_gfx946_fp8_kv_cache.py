# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""The gfx946 FP8 prefix ABI must retain quantized Q and all descales."""
import importlib
import sys

import pytest
import torch

from tests.fixtures.flash_attention import stub_flash_attn_extensions


@pytest.mark.parametrize("entrypoint", [
    "hg_flash_attn_varlen_func", "flash_attn_varlen_func", "varlen_fwd_unified",
])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("query_len", [1, 4, 17])
def test_gfx946_fp8_prefix_keeps_homogeneous_inputs_and_nonunit_scales(
    monkeypatch, entrypoint, layout, page_size, query_len,
):
    stub_flash_attn_extensions(monkeypatch)
    from vllm_hcu.v1.attention import kv_cache_layout
    monkeypatch.setattr(kv_cache_layout, "get_kv_cache_layout", lambda: layout)
    calls = []

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        # The new gfx946 wheel dispatches its FP8 prefix kernel from Q dtype.
        assert q.dtype == k.dtype == v.dtype == torch.float8_e4m3fn
        assert all(kwargs.get(name) is not None for name in (
            "q_descale", "k_descale", "v_descale",
        ))
        calls.append(dict(q=q, k=k, v=v, layout=layout, **kwargs))
        return kwargs["out"]

    for name in ("hg_flash_attn_varlen_func", "flash_attn_varlen_func", "varlen_fwd_unified"):
        monkeypatch.setattr(sys.modules["flash_attn"], name, vendor)
    module = importlib.import_module("vllm_hcu.v1.attention.backends.fa_utils")
    monkeypatch.setattr(module, "_device_arch", lambda: "gfx946")
    native = sys.modules["flash_attn_2_cuda"]
    monkeypatch.setattr(native, "fp8_prefix_prefill_varlen_fwd", lambda: None, raising=False)
    monkeypatch.setattr(native, "fp8_prefix_decode_varlen_fwd", lambda: None, raising=False)
    physical = (6, 2, page_size, 2, 128) if layout == "NHD" else (6, 2, 2, page_size, 128)
    storage = torch.zeros(physical, dtype=torch.float8_e4m3fn)
    k, v = storage.unbind(1)
    if layout == "HND":
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    q = torch.ones(query_len, 8, 128).to(torch.float8_e4m3fn)
    out = torch.empty(query_len, 8, 128, dtype=torch.bfloat16)
    scales = [torch.tensor(x).expand(1, 2) for x in (.25, .5, .75)]
    table = torch.tensor([[4, 1]], dtype=torch.int32)
    seq_len = page_size + 5
    result = getattr(module, entrypoint)(
        q=q, k=k, v=v, out=out, cu_seqlens_q=torch.tensor([0, query_len], dtype=torch.int32),
        max_seqlen_q=query_len, max_seqlen_k=seq_len,
        seqused_k=torch.tensor([seq_len], dtype=torch.int32), block_table=table,
        causal=True, q_descale=scales[0], k_descale=scales[1], v_descale=scales[2],
    )
    assert result is out
    assert len(calls) == 1
    call = calls[0]
    torch.testing.assert_close(call["q"].float(), q.float())
    for name, value in zip(("q_descale", "k_descale", "v_descale"), (.25, .5, .75)):
        torch.testing.assert_close(call[name], torch.tensor([value]))
    if page_size == 64 or query_len <= 16:
        assert call["block_table"] is table
        assert call["k"].untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()


@pytest.mark.parametrize("arch,missing", [
    ("gfx938", None),
    ("gfx946", "fp8_prefix_prefill_varlen_fwd"),
    ("gfx946", "fp8_prefix_decode_varlen_fwd"),
])
def test_older_paged_abi_keeps_scale_folding(monkeypatch, arch, missing):
    stub_flash_attn_extensions(monkeypatch)
    from vllm_hcu.v1.attention import kv_cache_layout
    monkeypatch.setattr(kv_cache_layout, "get_kv_cache_layout", lambda: "NHD")
    calls = []

    def vendor(q, k, v, *, layout="bshd", **kwargs):
        calls.append((q, kwargs))
        kwargs["out"].fill_(2)
        return kwargs["out"]

    monkeypatch.setattr(sys.modules["flash_attn"], "hg_flash_attn_varlen_func", vendor)
    module = importlib.import_module("vllm_hcu.v1.attention.backends.fa_utils")
    monkeypatch.setattr(module, "_device_arch", lambda: arch)
    for name in ("fp8_prefix_prefill_varlen_fwd", "fp8_prefix_decode_varlen_fwd"):
        if name != missing:
            monkeypatch.setattr(sys.modules["flash_attn_2_cuda"], name, lambda: None, raising=False)
    k, v = torch.zeros(6, 2, 64, 2, 128, dtype=torch.float8_e4m3fn).unbind(1)
    q = torch.ones(1, 8, 128).to(torch.float8_e4m3fn)
    out = torch.empty(1, 8, 128, dtype=torch.bfloat16)
    result = module.hg_flash_attn_varlen_func(
        q=q, k=k, v=v, out=out, cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32),
        max_seqlen_q=1, max_seqlen_k=69, seqused_k=torch.tensor([69], dtype=torch.int32),
        block_table=torch.tensor([[4, 1]], dtype=torch.int32), causal=True,
        q_descale=torch.tensor(.25).expand(1, 2), k_descale=torch.tensor(.5).expand(1, 2),
        v_descale=torch.tensor(.75).expand(1, 2),
    )
    assert result is out
    assert len(calls) == 1
    query, kwargs = calls[0]
    assert query.dtype == torch.bfloat16
    torch.testing.assert_close(query, torch.full_like(query, .125))
    assert all(kwargs[name] is None for name in ("q_descale", "k_descale", "v_descale"))
    torch.testing.assert_close(out, torch.full_like(out, 1.5))
