# SPDX-License-Identifier: Apache-2.0
"""Portable CPU contracts for curated vLLM 0.36 cross-branch HCU optimizations."""
from __future__ import annotations
from types import SimpleNamespace

import os
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from tests.vllm036.test_flash_attention import load_flash_attention, make_impl, metadata


@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("case", ["softcap", "window", "both"])
def test_flash_softcap_and_window_delegate_to_core_unified_attention(
    monkeypatch, layout, case
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout=layout)
    captured = []

    ops_pkg = ModuleType("vllm.v1.attention.ops")
    triton_mod = ModuleType("vllm.v1.attention.ops.triton_unified_attention")

    def fake_unified(**kwargs):
        captured.append(kwargs)
        kwargs["out"].fill_(1.5)
        return kwargs["out"]

    triton_mod.unified_attention = fake_unified
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.ops", ops_pkg)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.attention.ops.triton_unified_attention", triton_mod
    )

    kwargs = {}
    if case in ("softcap", "both"):
        kwargs["logits_soft_cap"] = 30.0
    if case in ("window", "both"):
        kwargs["sliding_window"] = 64
    impl = make_impl(flash, head_size=128, num_kv_heads=2, **kwargs)
    assert impl.sliding_window == ((-1, -1) if case == "softcap" else (63, 0))

    q = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    cache = (torch.zeros(2, 64, 2, 256, dtype=torch.bfloat16).transpose(1, 2) if layout == "LBNHC" else torch.zeros(2, 2, 64, 256, dtype=torch.bfloat16))
    meta = metadata(tokens=4)
    meta.query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    meta.seq_lens = torch.tensor([5, 7], dtype=torch.int32)
    meta.max_query_len = 2
    meta.max_seq_len = 7
    meta.block_table = torch.zeros(2, 2, dtype=torch.int32)
    layer = NS(_k_scale=torch.ones(1), _v_scale=torch.ones(1))

    assert impl.forward(layer, q, None, None, cache, meta, out) is out
    assert len(captured) == 1
    call = captured[0]
    assert call["softcap"] == (30.0 if case in ("softcap", "both") else 0.0)
    assert call["window_size"] == ((-1, -1) if case == "softcap" else (63, 0))
    assert call["causal"] is True
    assert call["k"].shape[1] == 64 and call["k"].shape[2] == 2
    assert (out == 1.5).all()


@pytest.mark.parametrize("kv_dtype", ["fp8_e4m3", "fp8_e5m2"])
def test_flash_softcap_fp8_scalar_descales_use_core_zero_stride_views(
    monkeypatch, kv_dtype
):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LBNHC")
    captured = []

    ops_pkg = ModuleType("vllm.v1.attention.ops")
    triton_mod = ModuleType("vllm.v1.attention.ops.triton_unified_attention")
    triton_mod.unified_attention = lambda **kw: (captured.append(kw), kw["out"])[1]
    kv_iface = ModuleType("vllm.v1.kv_cache_interface")
    kv_iface.KVQuantMode = NS(FP8_PER_TOKEN_HEAD="FP8_PER_TOKEN_HEAD")
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.ops", ops_pkg)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.attention.ops.triton_unified_attention", triton_mod
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", kv_iface)

    impl = make_impl(
        flash, head_size=128, num_kv_heads=2, kv_cache_dtype=kv_dtype, sliding_window=32
    )
    q = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    out = torch.zeros_like(q)
    cache = torch.zeros(2, 64, 2, 256, dtype=torch.uint8).transpose(1, 2)
    meta = metadata(tokens=4)
    meta.query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    meta.seq_lens = torch.tensor([5, 7], dtype=torch.int32)
    meta.max_query_len = 2
    meta.max_seq_len = 7
    meta.block_table = torch.zeros(2, 2, dtype=torch.int32)
    k_scale = torch.tensor([0.5], dtype=torch.float32)
    v_scale = torch.tensor([0.25], dtype=torch.float32)
    layer = NS(_k_scale=k_scale, _v_scale=v_scale)

    impl.forward(layer, q, None, None, cache, meta, out)
    assert len(captured) == 1
    call = captured[0]
    expected_fp8 = torch.float8_e4m3fn if kv_dtype == "fp8_e4m3" else torch.float8_e5m2
    assert call["k"].dtype == expected_fp8 and call["v"].dtype == expected_fp8
    assert call["kv_quant_mode"] == "FP8_PER_TOKEN_HEAD"
    assert call["k_scale_cache"].stride() == (0, 0, 0)
    assert call["v_scale_cache"].stride() == (0, 0, 0)
    assert call["k_scale_cache"].data_ptr() == k_scale.data_ptr()
    assert call["v_scale_cache"].data_ptr() == v_scale.data_ptr()


def test_flash_fp16_e4m3_write_upcasts_to_fp32(monkeypatch):
    flash = load_flash_attention(monkeypatch, kv_cache_layout="LBNHC")
    seen = []
    custom_ops = ModuleType("vllm._custom_ops")
    custom_ops.reshape_and_cache_flash = lambda k, v, *rest: seen.append((k.dtype, v.dtype))
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", custom_ops)

    impl = make_impl(flash, head_size=64, num_kv_heads=2, kv_cache_dtype="fp8_e4m3")
    cache = torch.zeros(2, 64, 2, 128, dtype=torch.uint8).transpose(1, 2)
    layer = NS(_k_scale=torch.ones(1), _v_scale=torch.ones(1))
    slots = torch.arange(4, dtype=torch.int64)

    impl.do_kv_cache_update(
        layer,
        torch.randn(4, 2, 64, dtype=torch.float16),
        torch.randn(4, 2, 64, dtype=torch.float16),
        cache,
        slots,
    )
    impl.do_kv_cache_update(
        layer,
        torch.randn(4, 2, 64, dtype=torch.bfloat16),
        torch.randn(4, 2, 64, dtype=torch.bfloat16),
        cache,
        slots,
    )
    assert seen == [(torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16)]


def test_flash_encoder_masks_unused_prefix_and_accepts_enum(monkeypatch):
    flash = load_flash_attention(monkeypatch)
    fake_enum = NS(value="encoder")
    assert flash.HcuFlashAttentionBackend.supports_attn_type(fake_enum) is True
    impl = make_impl(flash, attn_type=fake_enum)
    assert impl.attn_type == "encoder"

    q = torch.randn(6, 4, 64, dtype=torch.bfloat16)
    k = torch.ones(6, 4, 64, dtype=torch.bfloat16) * 3.0
    v = torch.ones(6, 4, 64, dtype=torch.bfloat16) * 5.0
    out = torch.full_like(q, -7.0)
    meta = metadata(tokens=6)
    # Valid tokens end at 4; rows 4 and 5 are graph-padding unused rows.
    meta.query_start_loc = torch.tensor([0, 2, 4], dtype=torch.int32)
    meta.max_query_len = 2
    meta.causal = False

    calls = []
    monkeypatch.setattr(
        flash,
        "_vendor_varlen_func",
        lambda: lambda **kw: (calls.append(kw), kw["out"].copy_(kw["v"][: kw["out"].shape[0]]))[1],
    )
    impl.forward(None, q, k, v, None, meta, out)
    assert len(calls) == 1
    call = calls[0]
    assert (call["k"][:4] == 3.0).all()
    assert (call["k"][4:] == 0.0).all()
    assert (call["v"][:4] == 5.0).all()
    assert (call["v"][4:] == 0.0).all()


def test_v41_target_engram_allows_graph_mode():
    from hcu_vllm_das import v41_target_engram as mod

    cfg = NS(
        parallel_config=NS(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
            enable_eplb=False,
            enable_elastic_ep=False,
            enable_dbo=False,
        ),
        engram_config=NS(cpu_offload=True, dp_shared_memory=False, use_thp=False),
        model_config=NS(enforce_eager=False),
        lora_config=None,
    )
    with patch.object(mod, "uses_gpu_model_runner", return_value=True):
        mod.validate_host_config(cfg)
        cfg.model_config.enforce_eager = True
        mod.validate_host_config(cfg)
    with patch.object(mod, "uses_gpu_model_runner", return_value=False):
        with pytest.raises(ValueError, match="MRV2"):
            mod.validate_host_config(cfg)


def test_hyv4_swa_reuses_compact_logical_window_across_layers():
    from hcu_vllm_das.models.hy_v4_flash import swa

    starts = torch.tensor([0, 3, 5], dtype=torch.int32)
    lengths = torch.tensor([4, 10], dtype=torch.int32)
    meta = NS(query_start_loc=starts, seq_lens=lengths, num_actual_tokens=5)
    ctx = NS(additional_kwargs={})

    first = swa._logical_window(ctx, meta, 6, 4)
    second = swa._logical_window(ctx, meta, 6, 4)
    assert first is second
    assert first.shape == (6, 4)
    assert (first[5] == -1).all()
    assert first[0].tolist() == [-1, -1, 0, 1]
    assert first[4].tolist() == [6, 7, 8, 9]

    meta2 = NS(query_start_loc=starts, seq_lens=lengths, num_actual_tokens=4)
    third = swa._logical_window(ctx, meta2, 6, 4)
    assert third is not first
    assert (third[4:] == -1).all()


def test_hyv4_fp8_ds_mla_pcp_encoded_gather_uses_core_helper():
    from hcu_vllm_das.models.hy_v4_flash import fp8_ds_mla_cache as mod

    seen = []
    pcp_mod = ModuleType("vllm.v1.attention.ops.pcp")

    def fake_gather(scratch, slots, num_decode_tokens, *, use_pcp, pcp_shard_decode_requests=False):
        seen.append((scratch.shape, slots.shape, num_decode_tokens, use_pcp, pcp_shard_decode_requests))
        gathered = torch.cat([scratch, scratch], dim=0)
        return gathered, slots

    pcp_mod.maybe_gather_indexer_k = fake_gather

    lightop_pkg = ModuleType("lightop")
    lightop_kv = ModuleType("lightop.kvcache")
    lightop_kv.fused_quantize_and_store_mla_kv_cache = lambda *a: seen.append(("encode", a[0].shape))

    scatter_calls = []

    class FakeScatter:
        def __getitem__(self, grid):
            return lambda *a, **kw: scatter_calls.append((grid, a[0].shape, a[1].shape))

    class _FakeCuda(NS):
        def __getitem__(self, s):
            return getattr(self, "_slice_target", self)

    k_nope = _FakeCuda(shape=(3, 512), ndim=2, dtype=torch.bfloat16, is_cuda=True, device="cuda:0",
                       stride=lambda i: (512, 1)[i])
    k_rope = _FakeCuda(shape=(3, 1, 64), ndim=3, dtype=torch.bfloat16, is_cuda=True, device="cuda:0",
                       stride=lambda i: (64, 64, 1)[i])
    cache = _FakeCuda(shape=(8, 64, 656), ndim=3, dtype=torch.uint8, is_cuda=True, device="cuda:0",
                      stride=lambda i: (64 * 656, 656, 1)[i])
    slots_local = _FakeCuda(shape=(3,), ndim=1, dtype=torch.int64, is_cuda=True, device="cuda:0",
                            stride=lambda i: 1, is_contiguous=lambda: True)
    slots_full = _FakeCuda(shape=(6,), ndim=1, dtype=torch.int64, is_cuda=True, device="cuda:0",
                           stride=lambda i: 1, is_contiguous=lambda: True, _slice_target=slots_local)

    real_arange = torch.arange
    with patch.dict(sys.modules, {
        "vllm.v1.attention.ops.pcp": pcp_mod,
        "lightop": lightop_pkg,
        "lightop.kvcache": lightop_kv,
    }), patch.object(mod, "_scatter_656", FakeScatter()), \
        patch.object(torch, "empty", lambda shape, dtype, device: torch.zeros(shape, dtype=dtype)), \
        patch.object(torch, "arange", lambda n, dtype, device: real_arange(n, dtype=dtype)):
        mod.write_fp8_ds_mla_cache(
            k_nope, k_rope, cache, slots_full,
            pcp_num_decode_tokens=1, pcp_shard_decode_requests=True,
        )

    assert seen[0] == ("encode", (3, 512))
    assert seen[1] == ((3, 1, 656), (6,), 1, True, True)
    assert scatter_calls == [((6,), (6, 1, 656), (6,))]


@pytest.mark.parametrize("requests", [1, 2, 4, 5, 6])
def test_minimax31_verify8_small_batches_require_flash_mla(monkeypatch, requests):
    from hcu_vllm_das.parallel.minimax31_decode_ops import attention_expanded as mod

    kwargs = dict(
        index_native=None,
        decode_native=None,
        page_native=None,
        requests=requests,
        fake_zero_history=True,
    )
    with pytest.raises(ValueError, match="FlashMLA"):
        mod.Verify8Runtime(**kwargs, msa_selector="stock")

    monkeypatch.setenv("M31_VERIFY8_ATTN_IMPL", "direct_spans")
    monkeypatch.setenv("M31_FUSE_ATTN_OUTPUT_QUANT", "1")
    fake_flash = ModuleType("flash_mla")
    fake_cuda = ModuleType("flash_mla.cuda")
    fake_cuda.Verify8PageSelector = object()
    fake_cuda.msa128_verify8_spans_int8 = object()
    fake_flash.cuda = fake_cuda
    monkeypatch.setitem(sys.modules, "flash_mla", fake_flash)
    monkeypatch.setitem(sys.modules, "flash_mla.cuda", fake_cuda)

    # Passes request-count validation and reaches cache capacity guard.
    with pytest.raises(ValueError, match="cache capacity"):
        mod.Verify8Runtime(**kwargs, host_slots=0, main_slots=0, msa_selector="flash_mla")


@pytest.mark.parametrize("bad_requests", [0, 3, 7, 9, True])
def test_minimax31_verify8_rejects_invalid_request_counts(bad_requests):
    from hcu_vllm_das.parallel.minimax31_decode_ops import attention_expanded as mod

    with pytest.raises(ValueError, match="unsupported Verify8 request count"):
        mod.Verify8Runtime(
            index_native=None,
            decode_native=None,
            page_native=None,
            requests=bad_requests,
            fake_zero_history=True,
            msa_selector="stock",
        )


def test_hyv4_encoded_pcp_mla_mixin_uses_core_forward_context():
    import vllm.forward_context as fc
    from hcu_vllm_das.models.hy_v4_flash import attention as attn_mod
    from hcu_vllm_das.models.hy_v4_flash import fp8_ds_mla_cache as cache_mod

    assert attn_mod.in_piecewise_cudagraph is fc.in_piecewise_cudagraph

    super_calls = []
    writer_calls = []

    class BaseMLA:
        def update_kv_cache(self, *args):
            super_calls.append(args)
            return "super"

    class DummyMLA(attn_mod._EncodedPcpMlaMixin, BaseMLA):
        def __init__(self, use_pcp):
            self.use_pcp = use_pcp
            self.impl = NS(_hcu_fp8_ds_mla_writer=True)
            self.hisparse_cache = None
            self.pcp_shard_decode_requests = False

    kv_c = torch.zeros((2, 512), dtype=torch.bfloat16)
    k_pe = torch.zeros((2, 1, 64), dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, 64, 656), dtype=torch.uint8)
    slots = torch.arange(4, dtype=torch.int64)
    meta = NS(num_decode_tokens=0)

    # Non-PCP falls through to super().update_kv_cache without failing.
    assert DummyMLA(False).update_kv_cache(kv_c, k_pe, kv_cache, slots, meta, "fp8_ds_mla", None) == "super"
    assert len(super_calls) == 1

    # PCP + not in piecewise cudagraph dispatches to encoded 656B writer.
    with patch.object(attn_mod, "in_piecewise_cudagraph", return_value=False),         patch.object(cache_mod, "write_fp8_ds_mla_cache", side_effect=lambda *a, **kw: writer_calls.append(kw) or "encoded"):
        assert DummyMLA(True).update_kv_cache(kv_c, k_pe, kv_cache, slots, meta, "fp8_ds_mla", None) == "encoded"
    assert writer_calls == [{"pcp_num_decode_tokens": 0, "pcp_shard_decode_requests": False}]

    # PCP + in piecewise cudagraph falls back to super().update_kv_cache.
    with patch.object(attn_mod, "in_piecewise_cudagraph", return_value=True):
        assert DummyMLA(True).update_kv_cache(kv_c, k_pe, kv_cache, slots, meta, "fp8_ds_mla", None) == "super"
    assert len(super_calls) == 2


def test_gdn_ck_prefill_plan_groups_and_packed_cu_reuse():
    from hcu_vllm_das import gdn_ck_prefill as ck

    assert ck.plan_groups([0, 100, 250], block=128) == (
        ((0, 0, 100),),
        ((1, 100, 228),),
        ((1, 228, 250),),
    )
    assert ck.plan_groups([0, 64, 128, 192], block=128) == (
        ((0, 0, 64), (1, 64, 128)),
        ((2, 128, 192),),
    )

    cu32 = torch.tensor([0, 64, 192], dtype=torch.int32)
    snap1 = (0, 64, 192)
    p1 = ck._packed_cu(cu32, snap1)
    p2 = ck._packed_cu(cu32, snap1)
    assert p1 is p2
    assert p1.dtype == torch.int64
    assert p1.tolist() == [0, 64, 192]

    snap2 = tuple([0, 64, 192])  # distinct tuple identity invalidates cache
    p3 = ck._packed_cu(cu32, snap2)
    assert p3 is not p1

    cu64 = torch.tensor([0, 64, 192], dtype=torch.int64)
    assert ck._packed_cu(cu64, snap1) is cu64


def test_gdn_ck_prefill_cpu_metadata_snapshot_and_grouped_carry():
    from hcu_vllm_das import gdn_ck_prefill as ck

    class FakeBuilder:
        def _build_chunk_metadata(self, prefill_query_start_loc, prefill_query_start_loc_cpu, device):
            return ("idx", "off")

    wrapped = ck.build_cpu_metadata_wrapper(FakeBuilder, lambda: True)
    assert wrapped is not None
    FakeBuilder._build_chunk_metadata = wrapped

    cu = torch.tensor([0, 32, 96], dtype=torch.int32)
    cu_cpu = torch.tensor([0, 32, 96], dtype=torch.int32)
    assert FakeBuilder()._build_chunk_metadata(cu, cu_cpu, torch.device("cpu")) == ("idx", "off")
    assert ck._host_bounds(cu) == (0, 32, 96)

    ck._invalidate_bounds(cu, mark_graph_writable=True)
    assert ck._host_bounds(cu) is None
    assert FakeBuilder()._build_chunk_metadata(cu, cu_cpu, torch.device("cpu")) == ("idx", "off")
    assert ck._host_bounds(cu) is None

    # Verify grouped_prefill carries per-sequence state across chunks for arbitrary Hv (e.g. 8).
    seen = []
    def fake_kernel(q, k, v, g, beta, ws, *, initial_state, cu_seqlens, scale, **flags):
        seen.append((q.shape[0], None if cu_seqlens is None else cu_seqlens.tolist(),
                     None if initial_state is None else tuple(initial_state.shape)))
        n_seqs = 1 if cu_seqlens is None else cu_seqlens.numel() - 1
        out = v + 1.0
        state = torch.full((n_seqs, v.shape[1], 128, 128), float(len(seen)), dtype=torch.float32)
        return out, state

    q = torch.zeros((1, 200, 4, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, 200, 4, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 200, 8, 128), dtype=torch.bfloat16)
    g = torch.zeros((1, 200, 8), dtype=torch.float32)
    beta = torch.zeros((1, 200, 8), dtype=torch.float32)
    out, final = ck.grouped_prefill(
        q, k, v, g, beta, None, [0, 150, 200], fake_kernel, {}, block=128
    )
    assert out.shape == (200, 8, 128)
    assert final.shape == (2, 8, 128, 128)
    assert seen == [
        (128, None, None),
        (72, [0, 22, 72], (2, 8, 128, 128)),
    ]


def test_prefill_gather_pads_d256_512_width_to_stride_544(monkeypatch):
    from hcu_vllm_das.attention import prefill_gather as gather

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    buf_512 = gather._alloc_gather_buffer(16, 2, 256, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert buf_512.shape == (16, 2, 256)
    assert buf_512.stride() == (544, 256, 1)
    assert buf_512[:, 0, :].stride() == (544, 1)

    buf_other = gather._alloc_gather_buffer(16, 4, 128, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert buf_other.stride() == (544, 128, 1)

    buf_small = gather._alloc_gather_buffer(16, 2, 64, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert buf_small.stride() == (128, 64, 1)

    # Master switch off disables stride-544 padding cleanly.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    buf_off = gather._alloc_gather_buffer(16, 2, 256, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert buf_off.stride() == (512, 256, 1)


def test_qwen_vision_rotary_install_and_strided_dispatch(monkeypatch):
    from hcu_vllm_das import qwen_vision_rotary as vr

    calls = []

    class ApplyRotaryEmb:
        def __init__(self, *, is_neox_style=True, enable_fp32_compute=False, flash=True):
            self.is_neox_style = is_neox_style
            self.enable_fp32_compute = enable_fp32_compute
            self.apply_rotary_emb_flash_attn = (lambda *a, **kw: None) if flash else None
            self._forward_hooks = {}
            self._forward_pre_hooks = {}

        def __call__(self, x, cos, sin):
            calls.append(("fallback_rotary", x.is_contiguous()))
            return x

    class FakeAttn:
        def __init__(self, rotary):
            self.training = False
            self.num_attention_heads_per_partition = 16
            self.hidden_size_per_attention_head = 72
            self.apply_rotary_emb = rotary
            self.qkv = lambda x: (torch.zeros((x.shape[0], x.shape[1], 3 * 16 * 72), dtype=x.dtype), None)
            self.attn = lambda **kw: kw["query"]
            self.proj = lambda x: (x, None)

        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
            calls.append(("original",))
            return x

    mod = ModuleType("fake_qwen3_vl")
    mod.Qwen2_5_VisionAttention = FakeAttn
    assert vr.install(mod) is True
    assert vr.install(mod) is False  # idempotent

    strided_seen = []
    def fake_rotary_strided_qk(qk, cos, sin):
        strided_seen.append((tuple(qk.shape), qk.is_contiguous()))
        return torch.ones(qk.shape, dtype=qk.dtype)

    monkeypatch.setattr(vr, "rotary_strided_qk", fake_rotary_strided_qk)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

    x = torch.zeros((12, 1, 1152), dtype=torch.bfloat16)
    cos = torch.ones((12, 36), dtype=torch.bfloat16)
    sin = torch.zeros((12, 36), dtype=torch.bfloat16)

    with torch.no_grad():
        # Default-ON under master switch uses strided rotary without copying qk.
        attn = FakeAttn(ApplyRotaryEmb())
        out = attn.forward(x, None, cos, sin, 12, None)
        assert out.shape == (12, 1, 1152)
        assert strided_seen == [((2, 12, 16, 72), False)]
        assert calls == []

        # Master switch off rolls back cleanly to original forward.
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        attn.forward(x, None, cos, sin, 12, None)
        assert calls == [("original",)]
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)

        # fp32_compute=True falls back cleanly to original forward.
        attn_fp32 = FakeAttn(ApplyRotaryEmb(enable_fp32_compute=True))
        attn_fp32.forward(x, None, cos, sin, 12, None)
        assert calls == [("original",), ("original",)]


def test_hyv4_swa_graph_capture_honors_master_switch(monkeypatch):
    from types import SimpleNamespace
    from hcu_vllm_das.models.hy_v4_flash import swa, swa_graph

    class _FakeCudaBuffer:
        """Minimal tensor proxy that reports is_cuda=True on CPU-only test runners."""

        def __init__(self, tensor: torch.Tensor):
            self._t = tensor

        @property
        def is_cuda(self) -> bool:
            return True

        @property
        def shape(self):
            return self._t.shape

        def __getitem__(self, idx):
            return _FakeCudaBuffer(self._t[idx])

        def copy_(self, other):
            self._t.copy_(other)
            return self

        def fill_(self, val):
            self._t.fill_(val)
            return self

    meta = SimpleNamespace(
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([2, 2], dtype=torch.int32),
    )
    ctx = SimpleNamespace(
        attn_metadata={"layer.0": meta},
        additional_kwargs={},
    )
    graph_calls = []

    def _fake_write_window(output, m, window):
        graph_calls.append(window)
        output._t.fill_(99)
        return True

    monkeypatch.setattr(swa, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(swa, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(swa.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(swa.torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(swa_graph, "write_window", _fake_write_window)

    # Master switch OFF: FlashWindowIndexer must bypass swa_graph.write_window
    # during capture and fall through to the Torch window path.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    raw_off = torch.full((4, 8), -7, dtype=torch.int32)
    idx_off = swa.FlashWindowIndexer(4, _FakeCudaBuffer(raw_off), "layer.0")
    assert idx_off._use_window_rows is False
    idx_off.forward(torch.empty((4, 1)), None, None)
    assert graph_calls == []
    expected = swa._logical_window(ctx, meta, 4, 4)
    assert torch.equal(raw_off[:, :4], expected)
    assert torch.equal(raw_off[:, 4:], torch.full((4, 4), -1, dtype=torch.int32))

    # Master switch ON (default): capture dispatches to swa_graph.write_window.
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    raw_on = torch.full((4, 8), -7, dtype=torch.int32)
    idx_on = swa.FlashWindowIndexer(4, _FakeCudaBuffer(raw_on), "layer.0")
    assert idx_on._use_window_rows is True
    idx_on.forward(torch.empty((4, 1)), None, None)
    assert graph_calls == [4]
    assert torch.equal(raw_on, torch.full((4, 8), 99, dtype=torch.int32))


def test_gdn_mtp_fused_routing_master_switch_and_fallback(monkeypatch):
    from hcu_vllm_das import gdn_decode, gdn_mtp_fused
    from tests.vllm036.test_gdn_decode import (
        _make_fake_aiter,
        _make_fake_boltops,
        _make_fake_core,
    )

    monkeypatch.setattr(gdn_decode, "_installed", None)
    monkeypatch.setattr(gdn_decode, "_installing", False)
    monkeypatch.setattr(gdn_decode, "_failure", None)
    monkeypatch.setattr(gdn_decode, "_plan_state", None)
    monkeypatch.setattr(gdn_decode, "_fused_mtp_kernel", None)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_GDN_DECODE_KERNEL", raising=False)

    fused_calls = []

    def fake_fused_mtp(**kwargs):
        fused_calls.append(kwargs)
        return kwargs["out"]

    qwen, modules = _make_fake_core([])
    core_spec_calls = []
    fallback_core_calls = []
    fallback_norm_calls = []
    orig_cls = qwen.QwenGatedDeltaNetAttention
    orig_cls._forward_core_decode_spec_fused_norm = (
        lambda self, **kw: core_spec_calls.append(kw)
    )
    orig_cls._forward_core = lambda self, *a, **kw: fallback_core_calls.append((a, kw))
    orig_cls._rms_norm_gated_cuda = lambda self, *a: fallback_norm_calls.append(a)

    fake_aiter = _make_fake_aiter([])
    fake_aiter.fused_gdn_conv_ssm_mtp_decode = fake_fused_mtp

    assert gdn_decode.install(
        importer=modules.__getitem__,
        aiter_importer=lambda _: fake_aiter,
        boltops_importer=lambda _: _make_fake_boltops([]),
    )
    assert gdn_decode.compile_identity().endswith("|fused-mtp=aiter")

    oot_cls = modules[gdn_decode._CUSTOM_OP_MODULE].op_registry_oot[
        gdn_decode._ATTENTION_CLASS
    ]
    layer = oot_cls(None, None)
    assert layer.enable_fused_gdn_spec_decode is True
    assert layer._can_use_fused_gdn_mtp_decode(SimpleNamespace()) is True

    # ReplaySSM layers stay off the non-replay fused MTP path.
    layer.use_replayssm = True
    assert layer.enable_fused_gdn_spec_decode is False
    layer.use_replayssm = False

    # Runtime ABI mismatch (e.g. non-CUDA tensors) falls back to _forward_core + gated norm.
    meta = SimpleNamespace(num_actual_tokens=4)
    dummy = torch.zeros(4, 8)
    layer._forward_core_decode_spec_fused_norm(dummy, dummy, dummy, dummy, dummy, meta)
    assert len(fallback_core_calls) == 1
    assert len(fallback_norm_calls) == 1
    assert not core_spec_calls

    # Eligible call dispatches through gdn_mtp_fused.try_forward.
    monkeypatch.setattr(
        gdn_mtp_fused,
        "try_forward",
        lambda kernel, *args: (fused_calls.append(kernel), True)[1],
    )
    layer._forward_core_decode_spec_fused_norm(dummy, dummy, dummy, dummy, dummy, meta)
    assert fused_calls == [fake_fused_mtp]

    # BoltOPs backend disables AITER fused MTP; master OFF restores Core Triton path.
    monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", "hcu-boltops")
    assert layer.enable_fused_gdn_spec_decode is False
    assert "|fused-mtp=aiter" not in gdn_decode.compile_identity()

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    assert layer.enable_fused_gdn_spec_decode is True
    layer._forward_core_decode_spec_fused_norm(dummy, dummy, dummy, dummy, dummy, meta)
    assert len(core_spec_calls) == 1


def test_gdn_conv1d_prefill_metadata_and_eligibility(monkeypatch):
    from hcu_vllm_das import gdn_conv1d_prefill as mod

    meta = SimpleNamespace(
        num_prefills=2,
        num_decodes=0,
        num_spec_decodes=0,
        num_prefill_tokens=1024,
        num_actual_tokens=1024,
        spec_sequence_masks=None,
    )
    common = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 256, 1024], dtype=torch.int32)
    )
    assert mod.max_length(meta, common) == 768

    # Reject short sequence < 3, mixed decode, over-10240 tokens, or batch > 8.
    short_common = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 2, 1024], dtype=torch.int32)
    )
    assert mod.max_length(meta, short_common) is None
    assert mod.max_length(SimpleNamespace(**{**vars(meta), "num_decodes": 1}), common) is None
    assert mod.max_length(
        SimpleNamespace(**{**vars(meta), "num_prefill_tokens": 10241, "num_actual_tokens": 10241}),
        common,
    ) is None

    # Metadata builder wrapper clears hint during graph capture.
    class FakeBuilder:
        def build(self, common_prefix_len, common_attn_metadata):
            return SimpleNamespace(**vars(meta))

    FakeBuilder.build = mod.wrap_metadata_builder(FakeBuilder.build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    eager_meta = FakeBuilder().build(0, common)
    assert eager_meta._hcu_conv_max_length == 768

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    cap_meta = FakeBuilder().build(0, common)
    assert cap_meta._hcu_conv_max_length is None

    # Master switch OFF blocks dispatch before inspecting tensors.
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    hit, out = mod.try_run(
        torch.zeros(8192, 512),
        torch.zeros(8192, 4),
        None,
        None,
        None,
        None,
        None,
        "silu",
        eager_meta,
    )
    assert (hit, out) == (False, None)


def test_qwen4_hc_combine_norm_boltops_threshold_and_master_switch(monkeypatch):
    from hcu_vllm_das.qwen4 import hc_combine_norm as mod

    calls = []

    def fake_core(res, bo, inj, nw, eps, hc):
        calls.append(("core", res.shape[0]))
        return res + 1, res + 2

    def fake_row_split(res, bo, inj, nw, eps, hc):
        calls.append(("boltops", res.shape[0]))
        return res + 3, res + 4

    fake_boltops = SimpleNamespace(
        _hc_combine_norm_row_split=fake_row_split,
        _MIN_ROW_TOKENS=256,
        _split_supported=lambda h: h == 2048,
    )
    import vllm.models.qwen4_exp.amd.hyperconnection as fake_conn
    import vllm.models.qwen4_exp.amd.ops.hc as fake_hc

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.setattr(mod, "_load_boltops_module", lambda: fake_boltops)
    monkeypatch.setattr(mod, "_CORE_ORIG", None)
    monkeypatch.setattr(mod, "_BOLTOPS_MOD", None)
    monkeypatch.setattr(fake_hc, "hc_combine_norm", fake_core)
    monkeypatch.setattr(fake_conn, "hc_combine_norm", fake_core)

    assert mod.install() is True
    assert fake_hc.hc_combine_norm is fake_conn.hc_combine_norm

    class _FakeCuda(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def is_cuda(self):
            return True

    small = _FakeCuda(torch.zeros(256, 8192))
    large = _FakeCuda(torch.zeros(512, 8192))
    bo = _FakeCuda(torch.zeros(512, 2048))
    inj = _FakeCuda(torch.zeros(512, 4))
    nw = _FakeCuda(torch.zeros(8192))

    # Below 512 rows stays on Core; >= 512 hits BoltOPs; master OFF reverts to Core.
    fake_conn.hc_combine_norm(small, bo[:256], inj[:256], nw, 1e-6, 4)
    fake_conn.hc_combine_norm(large, bo, inj, nw, 1e-6, 4)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    fake_conn.hc_combine_norm(large, bo, inj, nw, 1e-6, 4)
    assert calls == [("core", 256), ("boltops", 512), ("core", 512)]


def test_skinny_lm_head_policy_invariance_and_master_switch(monkeypatch):
    from hcu_vllm_das import skinny_lm_head as mod

    # Verify strictly measured-faster selection matrix.
    assert mod.select_gemm_mode("gfx938", 1, 248320, 2048) == "skinny"
    assert mod.select_gemm_mode("gfx938", 2, 248320, 5120) == "skinny"
    assert mod.select_gemm_mode("gfx938", 4, 248320, 2048) is None
    assert mod.select_gemm_mode("gfx938", 128, 124160, 2048) == "skinny"
    assert mod.select_gemm_mode("gfx938", 64, 62080, 5120) == "skinny"
    assert mod.select_gemm_mode("gfx938", 16, 151936, 4096) is None

    assert mod.select_gemm_mode("gfx936", 1, 248320, 2048) is None
    assert mod.select_gemm_mode("gfx936", 24, 248320, 2048) == "skinny"
    assert mod.select_gemm_mode("gfx936", 32, 248320, 2048) is None
    assert mod.select_gemm_mode("gfx936", 48, 248320, 5120) == "skinny"
    assert mod.select_gemm_mode("gfx936", 64, 248320, 2048) == "grouped_bmm"
    assert mod.select_argmax_mode("gfx936", 64, 248320, 2048) is None
    assert mod.select_argmax_mode("gfx936", 24, 248320, 2048) == "skinny"

    # Eligibility rejects VLLM_BATCH_INVARIANT, master OFF, bias, fp32 head_dtype, or grad.
    class _Unquant:
        pass

    class _FakeCuda(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def is_cuda(self):
            return True

    proc = SimpleNamespace(head_dtype=None)
    head = SimpleNamespace(
        weight=_FakeCuda(torch.zeros(124160, 2048, dtype=torch.bfloat16)),
        quant_method=_Unquant(),
    )
    hs = _FakeCuda(torch.zeros(4, 2048, dtype=torch.bfloat16))
    envs_ok = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    envs_inv = SimpleNamespace(VLLM_BATCH_INVARIANT=True)

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    with torch.no_grad():
        assert mod._is_eligible_bf16_lm_head(proc, head, hs, None, (_Unquant,), envs_ok)
        assert not mod._is_eligible_bf16_lm_head(proc, head, hs, None, (_Unquant,), envs_inv)
        assert not mod._is_eligible_bf16_lm_head(proc, head, hs, hs, (_Unquant,), envs_ok)
        assert not mod._is_eligible_bf16_lm_head(
            SimpleNamespace(head_dtype=torch.float32), head, hs, None, (_Unquant,), envs_ok
        )
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        assert not mod._is_eligible_bf16_lm_head(proc, head, hs, None, (_Unquant,), envs_ok)


def test_qwen3_next_fused_qk_rope_eligibility_and_controls(monkeypatch):
    from hcu_vllm_das import qwen3_next_qk_rope as mod

    hcu = SimpleNamespace(is_rocm=lambda: True, device_name="hcu")
    non_hcu = SimpleNamespace(is_rocm=lambda: False, device_name="cuda")
    envs_ok = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    envs_inv = SimpleNamespace(VLLM_BATCH_INVARIANT=True)

    def _layer(**overrides):
        base = dict(
            use_fused_qk_norm_rope_gate=False,
            supports_fused_qk_norm_rope_gate=True,
            head_dim=256,
            q_norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(256, dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(256, dtype=torch.bfloat16)),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert mod._is_eligible(_layer(), envs_mod=envs_ok, platform=hcu) is True
    assert mod._is_eligible(_layer(), envs_mod=envs_inv, platform=hcu) is False
    assert mod._is_eligible(_layer(), envs_mod=envs_ok, platform=non_hcu) is False
    assert mod._is_eligible(_layer(supports_fused_qk_norm_rope_gate=False), envs_mod=envs_ok, platform=hcu) is False
    assert mod._is_eligible(_layer(use_fused_qk_norm_rope_gate=True), envs_mod=envs_ok, platform=hcu) is False
    assert mod._is_eligible(
        _layer(k_norm=SimpleNamespace(variance_epsilon=1e-5, weight=torch.ones(256, dtype=torch.bfloat16))),
        envs_mod=envs_ok,
        platform=hcu,
    ) is False
    assert mod._is_eligible(
        _layer(q_norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(256, dtype=torch.float32))),
        envs_mod=envs_ok,
        platform=hcu,
    ) is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._is_eligible(_layer(), envs_mod=envs_ok, platform=hcu) is False


def test_shared_experts_stream_default_and_overrides(monkeypatch):
    from hcu_vllm_das import shared_experts_stream as mod

    hcu = SimpleNamespace(is_rocm=lambda: True, device_name="hcu")
    non_hcu = SimpleNamespace(is_rocm=lambda: False, device_name="cuda")

    def _fresh_envs():
        orig = lambda: os.environ.get("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0") == "1"
        return SimpleNamespace(
            environment_variables={"VLLM_DISABLE_SHARED_EXPERTS_STREAM": orig}
        )

    # Non-HCU platform must not touch environment or envs registry.
    monkeypatch.delenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    envs_non = _fresh_envs()
    assert mod.install(platform=non_hcu, envs_mod=envs_non) is False
    assert "VLLM_DISABLE_SHARED_EXPERTS_STREAM" not in os.environ
    assert envs_non.environment_variables["VLLM_DISABLE_SHARED_EXPERTS_STREAM"]() is False

    # Default ON on HCU without mutating os.environ; reversible in-process via master switch.
    envs_hcu = _fresh_envs()
    assert mod.install(platform=hcu, envs_mod=envs_hcu) is True
    assert "VLLM_DISABLE_SHARED_EXPERTS_STREAM" not in os.environ
    getter = envs_hcu.environment_variables["VLLM_DISABLE_SHARED_EXPERTS_STREAM"]
    assert getter() is True

    # Toggling VLLM_HCU_USE_CUSTOM_OPS=0 in-process immediately reverts to False!
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert getter() is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert getter() is True

    # Explicit user override =0 is always preserved.
    monkeypatch.setenv("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0")
    assert getter() is False
    assert mod.install(platform=hcu, envs_mod=envs_hcu) is False


def test_qwen4_mtp_first_prefill_admission_and_master_switch(monkeypatch):
    from hcu_vllm_das.attention import qwen4_mtp_prefill as mod

    class _FakeMTP:
        pass

    class _Mode:
        NONE = "NONE"
        PIECEWISE = "PIECEWISE"
        FULL = "FULL"
        FULL_AND_PIECEWISE = "FULL_AND_PIECEWISE"
        FULL_DECODE_ONLY = "FULL_DECODE_ONLY"

    from vllm.config import VllmConfig

    def _spec(**overrides):
        if overrides.get("partial", False):
            cfg = SimpleNamespace()
        else:
            cfg = object.__new__(VllmConfig)
        cfg.cache_config = SimpleNamespace(cache_dtype=overrides.get("kv", "fp8_e4m3"))
        cfg.compilation_config = SimpleNamespace(
            cudagraph_mode=overrides.get("cg", _Mode.FULL_AND_PIECEWISE)
        )
        cfg.speculative_config = SimpleNamespace(
            method=overrides.get("method", "mtp"),
            enable_adaptive_verification=overrides.get("adaptive", False),
        )
        cfg.parallel_config = SimpleNamespace(
            prefill_context_parallel_size=overrides.get("pcp", 1),
            decode_context_parallel_size=overrides.get("dcp", 1),
        )
        # vLLM 0.36 removed VllmConfig.use_v2_model_runner; omit it by default.
        if "v2" in overrides:
            cfg.use_v2_model_runner = overrides["v2"]
        return SimpleNamespace(model=overrides.get("model", _FakeMTP()), vllm_config=cfg)

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    # 0.36 VllmConfig (no use_v2_model_runner attribute) MUST be admitted.
    assert mod._admitted(_spec(), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is True
    assert mod._admitted(_spec(kv="fp8_e5m2"), _Mode.PIECEWISE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is True
    # Partial/non-VllmConfig without explicit flag and legacy False opt-out MUST be rejected.
    assert mod._admitted(_spec(partial=True), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(v2=False), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(), _Mode.FULL, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(kv="auto"), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(pcp=2), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(adaptive=True), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    assert mod._admitted(_spec(model=object()), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._admitted(_spec(), _Mode.NONE, qwen4_mtp_cls=_FakeMTP, cudagraph_mode_cls=_Mode) is False


def test_hyv4_flash_single_group_router_parity_and_master_switch(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )
    from hcu_vllm_das.models.hy_v4_flash import single_group as mod

    torch.manual_seed(17)
    logits = torch.randn(12, 64, dtype=torch.float32)
    bias = torch.randn(64, dtype=torch.float32) * 0.2
    w_fast, id_fast = mod._select_impl(logits, bias, 6, True, 2.5, True)

    scores = logits.sigmoid()
    ref_ids = torch.topk(scores + bias.unsqueeze(0), k=6, dim=-1, sorted=True).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = (ref_w / ref_w.sum(dim=-1, keepdim=True)) * 2.5
    assert torch.equal(id_fast, ref_ids.to(torch.int32))
    assert torch.allclose(w_fast, ref_w, atol=1e-6, rtol=1e-6)

    # Verify bind_single_group respects master switch and single-group guards.
    router = object.__new__(GroupedTopKRouter)
    router.num_expert_group = 1
    router.topk_group = 1
    router.scoring_func = "sigmoid"
    router.num_fused_shared_experts = 0
    router.e_score_correction_bias = bias
    router.global_num_experts = 64
    monkeypatch.setattr(mod, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod.bind_single_group(router) is False
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert mod.bind_single_group(router) is True
    assert router._compute_routing.__func__ is mod._route
    # Already bound -> idempotent False
    assert mod.bind_single_group(router) is False

