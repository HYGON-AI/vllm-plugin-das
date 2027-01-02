# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU unit tests for Wave 5 curated optimizations (glm5.4, v0.33.0, v0.28.1-dev)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

PLUGIN_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "adapter_extension" / "src"
if os.fspath(PLUGIN_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, os.fspath(PLUGIN_SOURCE_ROOT))


# ---------------------------------------------------------------------------
# 1. Shared MLA value BMM (generalized from proj_033_glm54_W4A8_FP8)
# ---------------------------------------------------------------------------


def test_mla_value_bmm_contract_and_core_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm
    from vllm._aiter_ops import rocm_aiter_ops
    from hcu_vllm_das import mla_value_bmm as mod

    # CPU tensors must always be rejected
    x_cpu = torch.randn(1024, 32, 512, dtype=torch.bfloat16)
    w_cpu = torch.randn(32, 512, 128, dtype=torch.bfloat16)
    o_cpu = torch.empty(1024, 32, 128, dtype=torch.bfloat16)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert mod.can_use_mla_value_bmm(x_cpu, w_cpu, o_cpu) is False

    # Fake CUDA + gfx938 to verify exact shape/switch/arch boundaries
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(mod, "_is_gfx938", lambda idx: True)

    assert mod.can_use_mla_value_bmm(x_cpu, w_cpu, o_cpu) is True
    # GLM-5 N=256 and non-multiple-of-128 M=1000 are admitted
    assert mod.can_use_mla_value_bmm(
        torch.randn(1000, 16, 512, dtype=torch.bfloat16),
        torch.randn(16, 512, 256, dtype=torch.bfloat16),
        torch.empty(1000, 16, 256, dtype=torch.bfloat16),
    ) is True

    # Reject H < 16, M < 1000, N not in {128, 256}, K % 32 != 0, non-BF16
    assert mod.can_use_mla_value_bmm(
        torch.randn(1024, 8, 512, dtype=torch.bfloat16),
        torch.randn(8, 512, 128, dtype=torch.bfloat16),
        torch.empty(1024, 8, 128, dtype=torch.bfloat16),
    ) is False
    assert mod.can_use_mla_value_bmm(
        torch.randn(512, 32, 512, dtype=torch.bfloat16),
        w_cpu,
        torch.empty(512, 32, 128, dtype=torch.bfloat16),
    ) is False
    assert mod.can_use_mla_value_bmm(
        x_cpu,
        torch.randn(32, 512, 64, dtype=torch.bfloat16),
        torch.empty(1024, 32, 64, dtype=torch.bfloat16),
    ) is False
    assert mod.can_use_mla_value_bmm(
        x_cpu.float(), w_cpu.float(), o_cpu.float()
    ) is False

    # Reject non-gfx938, master switch OFF, and VLLM_BATCH_INVARIANT=1
    monkeypatch.setattr(mod, "_is_gfx938", lambda idx: False)
    assert mod.can_use_mla_value_bmm(x_cpu, w_cpu, o_cpu) is False
    monkeypatch.setattr(mod, "_is_gfx938", lambda idx: True)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod.can_use_mla_value_bmm(x_cpu, w_cpu, o_cpu) is False
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", True)
    assert mod.can_use_mla_value_bmm(x_cpu, w_cpu, o_cpu) is False

    # Hook must preserve Core AITER/AMX fast paths and always call LoRA
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)
    triton_calls = []
    orig_calls = []
    lora_calls = []

    class FakeMLAAttention:
        num_heads = 32
        kv_lora_rank = 512
        v_head_dim = 128
        is_aiter_triton_fp4_bmm_enabled = False
        is_aiter_triton_fp8_bmm_enabled = False
        is_aiter_triton_bf16_bmm_enabled = False
        is_amx_bmm_enabled = False
        W_UV = w_cpu

        def _apply_lora_projection(self, lora_in, out_3d, is_query=False):
            lora_calls.append((tuple(lora_in.shape), tuple(out_3d.shape), is_query))

        def _v_up_proj(self, x, out):
            orig_calls.append(tuple(x.shape))

    fake_mod = NS(MLAAttention=FakeMLAAttention)
    mod._bind_mla_attention(fake_mod)
    monkeypatch.setattr(mod, "mla_value_bmm", lambda x, w, o: triton_calls.append(tuple(x.shape)))

    inst = FakeMLAAttention()
    inst._v_up_proj(x_cpu, o_cpu)
    assert triton_calls == [(1024, 32, 512)]
    assert lora_calls == [((32, 1024, 512), (1024, 32, 128), False)]
    assert not orig_calls

    # Official tuned AITER BF16 takes precedence over HCU Triton
    inst.is_aiter_triton_bf16_bmm_enabled = True
    monkeypatch.setattr(rocm_aiter_ops, "is_triton_bf16_bmm_tuned", lambda *a: True)
    inst._v_up_proj(x_cpu, o_cpu)
    assert len(orig_calls) == 1
    assert len(triton_calls) == 1

    # Official FP8 / FP4 / AMX paths take precedence
    inst.is_aiter_triton_bf16_bmm_enabled = False
    inst.is_aiter_triton_fp8_bmm_enabled = True
    inst._v_up_proj(x_cpu, o_cpu)
    assert len(orig_calls) == 2


# ---------------------------------------------------------------------------
# 2. CT W4A8 DeepEP LL single-clean per forward (from v0.28.1-dev #301)
# ---------------------------------------------------------------------------


def test_ct_w4a8_ll_cleans_shared_buffer_once_per_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hcu_vllm_das.moe import ct_w4a8_prepare as prep

    clean_calls = []
    fake_buf = NS(
        clean_low_latency_buffer=lambda max_t, h, e, quant_group_size=0, num_topk=0: (
            clean_calls.append((max_t, h, e, quant_group_size, num_topk))
        )
    )
    ll = object.__new__(prep.HcuCTLLPrepareAndFinalize)
    ll.buffer = fake_buf
    ll.max_tokens_per_rank = 64

    # Forward 1: 4 layers call _clean_shared_buffer_once -> only 1 clean!
    ctx1 = NS(additional_kwargs={})
    monkeypatch.setattr(prep, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(prep, "get_forward_context", lambda: ctx1)
    for _ in range(4):
        ll._clean_shared_buffer_once(5120, 256, 8)
    assert clean_calls == [(64, 5120, 256, 0, 8)]

    # Geometry change within the same forward must fail loudly
    with pytest.raises(RuntimeError, match="layout changed within a forward"):
        ll._clean_shared_buffer_once(5120, 256, 6)

    # Forward 2 (fresh forward context): cleans once again!
    ctx2 = NS(additional_kwargs={})
    monkeypatch.setattr(prep, "get_forward_context", lambda: ctx2)
    ll._clean_shared_buffer_once(5120, 256, 8)
    ll._clean_shared_buffer_once(5120, 256, 8)
    assert len(clean_calls) == 2

    # Without forward context (e.g. standalone kernel call): always cleans
    monkeypatch.setattr(prep, "is_forward_context_available", lambda: False)
    ll._clean_shared_buffer_once(5120, 256, 8)
    ll._clean_shared_buffer_once(5120, 256, 8)
    assert len(clean_calls) == 4


# ---------------------------------------------------------------------------
# 3. DSV4.1 W4A8 MegaMoE 5D MLS load-time prepack (from v0.33.0 #855)
# ---------------------------------------------------------------------------


def test_dsv41_w4a8_megamoe_prepack_mls() -> None:
    from hcu_vllm_das.moe import dsv41_w4a8_megamoe as w4

    p1 = torch.arange(2 * 4 * 8, dtype=torch.int8).view(2, 4, 8)
    p2 = torch.arange(2 * 8 * 4, dtype=torch.int8).view(2, 8, 4)
    s1 = torch.ones((2, 4), dtype=torch.float32)
    s2 = torch.ones((2, 8), dtype=torch.float32)

    def good_repack(a, sa, b, sb):
        return (
            a.reshape(2, 1, 2, 2, 8).clone() + 1,
            sa * 2,
            b.reshape(2, 1, 2, 4, 4).clone() + 3,
            sb * 4,
        )

    orig_ptr1, orig_ptr2 = p1.data_ptr(), p2.data_ptr()
    g1, sc1, g2, sc2 = w4._prepack_mls(good_repack, p1, s1, p2, s2)
    assert g1.ndim == 5 and g2.ndim == 5
    # Retains exact checkpoint storage (in-place view copy)
    assert g1.data_ptr() == orig_ptr1 and g2.data_ptr() == orig_ptr2
    assert torch.equal(sc1, s1 * 2) and torch.equal(sc2, s2 * 4)

    # Reject non-5D or byte-mismatched layout before mutating storage
    p1_before = p1.clone()

    def bad_repack(a, sa, b, sb):
        return a.clone(), sa, b.reshape(2, 1, 2, 4, 4).clone(), sb

    with pytest.raises(RuntimeError, match="Unexpected W4A8 MLS packed weight layout"):
        w4._prepack_mls(bad_repack, p1, s1, p2, s2)
    assert torch.equal(p1, p1_before)


# ---------------------------------------------------------------------------
# 4. Forward-compatible rms_int8 fuse_mhc check (from v0.33.0 #816)
# ---------------------------------------------------------------------------


def test_rms_int8_fuse_mhc_available_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from vllm.model_executor import custom_op as custom_op_mod

    # Importing rms_int8 transitively imports rms_norm, which registers HcuRMSNorm
    # into custom_op.op_registry_oot; restore the registry afterwards so later tests
    # in the same process keep the unmodified Core RMSNorm OOT mapping.
    prev_oot = dict(custom_op_mod.op_registry_oot)
    try:
        from hcu_vllm_das import rms_int8

        # Newer Adapter exporting hcu_adapter.bridges.vllm_mhc.fuse_mhc_available
        fake_bridge = types.ModuleType("hcu_adapter.bridges.vllm_mhc")
        fake_bridge.fuse_mhc_available = lambda: True
        monkeypatch.setitem(sys.modules, "hcu_adapter.bridges.vllm_mhc", fake_bridge)
        assert rms_int8._fuse_mhc_available(torch.device("cpu")) is True

        fake_bridge.fuse_mhc_available = lambda: False
        assert rms_int8._fuse_mhc_available(torch.device("cpu")) is False

        # Runtime error from fuse_mhc_available degrades safely to False
        def boom():
            raise RuntimeError("missing projection")

        fake_bridge.fuse_mhc_available = boom
        assert rms_int8._fuse_mhc_available(torch.device("cpu")) is False

        # Older Adapter without fuse_mhc_available falls back to _load_mhc_stage2
        empty_bridge = types.ModuleType("hcu_adapter.bridges.vllm_mhc")
        monkeypatch.setitem(sys.modules, "hcu_adapter.bridges.vllm_mhc", empty_bridge)
        monkeypatch.setattr(rms_int8, "_load_mhc_stage2", lambda dev: object())
        assert rms_int8._fuse_mhc_available(torch.device("cpu")) is True
        monkeypatch.setattr(rms_int8, "_load_mhc_stage2", lambda dev: None)
        assert rms_int8._fuse_mhc_available(torch.device("cpu")) is False
    finally:
        custom_op_mod.op_registry_oot.clear()
        custom_op_mod.op_registry_oot.update(prev_oot)


# ---------------------------------------------------------------------------
# 5. BF16->FP32 MMAC compressor GEMM guards (from v0.28.1-dev #301)
# ---------------------------------------------------------------------------


def test_bf16_fp32_mmac_arch_limits_and_compressor_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import vllm
    from hcu_vllm_das.dsv41 import bf16_fp32_mmac as mmac
    from hcu_vllm_das.dsv41 import compressor_gemm as cg

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(vllm.envs, "VLLM_BATCH_INVARIANT", False)

    x32 = torch.randn(32, 512, dtype=torch.bfloat16)
    x64 = torch.randn(64, 512, dtype=torch.bfloat16)
    w1024 = torch.randn(1024, 512, dtype=torch.bfloat16)
    w2048 = torch.randn(2048, 512, dtype=torch.bfloat16)

    # gfx938 admits N=1024 up to M=64, N=2048 up to M=32 (rejects M=64)
    monkeypatch.setattr(mmac, "_device_arch", lambda idx: "gfx938")
    assert mmac.supported(x64, w1024) is True
    assert mmac.supported(x32, w2048) is True
    assert mmac.supported(x64, w2048) is False

    # gfx936 admits N=1024 up to M=32 (rejects M=64), N=2048 up to M=16 (rejects M=32)
    monkeypatch.setattr(mmac, "_device_arch", lambda idx: "gfx936")
    assert mmac.supported(x32, w1024) is True
    assert mmac.supported(x64, w1024) is False
    assert mmac.supported(torch.randn(16, 512, dtype=torch.bfloat16), w2048) is True
    assert mmac.supported(x32, w2048) is False

    # Unknown arch rejected
    monkeypatch.setattr(mmac, "_device_arch", lambda idx: "gfx90a")
    assert mmac.supported(x32, w1024) is False

    # compressor_kv_score_mm honors VLLM_HCU_USE_CUSTOM_OPS and capture safety.
    # Isolate hipBLASLt runner so mocked is_cuda CPU tensors never touch native GEMM.
    monkeypatch.setattr(cg._runner, "matmul", lambda a, b: None)
    monkeypatch.setattr(mmac, "_device_arch", lambda idx: "gfx938")
    monkeypatch.setattr(cg, "_mmac_disabled", False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    warmup_calls = []
    monkeypatch.setattr(mmac, "warmup", lambda d: warmup_calls.append(d) or True)
    monkeypatch.setattr(mmac, "_is_compiled", lambda arch=None: bool(warmup_calls))
    mmac_calls = []
    monkeypatch.setattr(
        mmac,
        "linear_bf16_fp32_mmac",
        lambda a, b: mmac_calls.append(tuple(a.shape)) or torch.mm(a.float(), b.T.float()),
    )

    monkeypatch.delenv(cg.MODE_ENV, raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    out = cg.compressor_kv_score_mm(x32, w1024)
    assert cg.get_last_backend() == "mmac"
    assert mmac_calls == [(32, 512)]
    assert len(warmup_calls) == 1
    assert out.shape == (32, 1024) and out.dtype == torch.float32

    # Master switch OFF bypasses MMAC
    orig_mm = torch.mm
    monkeypatch.setattr(
        torch,
        "mm",
        lambda a, b, *, out_dtype=None: orig_mm(a.float(), b.float()).to(out_dtype)
        if out_dtype is not None
        else orig_mm(a, b),
    )
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    cg.compressor_kv_score_mm(x32, w1024)
    assert cg.get_last_backend() == "torch"
    assert len(mmac_calls) == 1

    # Explicit MODE_ENV="torch" or "hipblaslt" is NOT overridden by MMAC
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv(cg.MODE_ENV, "torch")
    cg.compressor_kv_score_mm(x32, w1024)
    assert cg.get_last_backend() == "torch"
    assert len(mmac_calls) == 1
    monkeypatch.setenv(cg.MODE_ENV, "hipblaslt")
    cg.compressor_kv_score_mm(x32, w1024)
    assert cg.get_last_backend() == "torch"
    assert len(mmac_calls) == 1
    monkeypatch.delenv(cg.MODE_ENV, raising=False)

    # Large-M non-capturing call (e.g. profile_run M=128 > 64) still pre-warms JIT!
    warmup_calls.clear()
    x128 = torch.randn(128, 512, dtype=torch.bfloat16)
    cg.compressor_kv_score_mm(x128, w1024)
    assert len(warmup_calls) == 1

    # Uncompiled MMAC must NOT compile during stream capture
    warmup_calls.clear()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(mmac, "_is_compiled", lambda arch=None: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    cg.compressor_kv_score_mm(x32, w1024)
    assert cg.get_last_backend() == "torch"
    assert len(mmac_calls) == 1
    assert len(warmup_calls) == 0


def test_bf16_fp32_mmac_uses_arch_suffixed_extension_name(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch.utils.cpp_extension as cpp_ext
    from hcu_vllm_das.dsv41 import bf16_fp32_mmac as mmac

    names = []
    monkeypatch.setattr(
        cpp_ext,
        "load_inline",
        lambda **kw: names.append(kw["name"]) or NS(linear_bf16_fp32_mmac=lambda a, b: a),
    )
    mmac._jit_module.cache_clear()
    mmac._COMPILED_ARCHES.clear()
    try:
        mmac._jit_module("gfx936")
        mmac._jit_module("gfx938")
        assert names == [
            "hcu_vllm_linear_bf16_fp32_mmac_gfx936",
            "hcu_vllm_linear_bf16_fp32_mmac_gfx938",
        ]
        assert mmac._is_compiled("gfx936") and mmac._is_compiled("gfx938")
        assert not mmac._is_compiled("gfx928")
    finally:
        mmac._jit_module.cache_clear()
        mmac._COMPILED_ARCHES.clear()


def test_gdn_conv1d_prefill_rejects_checkpoint_pad_slot_cpu_and_noncontig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hcu_vllm_das import gdn_conv1d_prefill as mod

    common = NS(query_start_loc_cpu=torch.tensor([0, 512], dtype=torch.int32))
    meta_ok = NS(
        num_prefills=1,
        num_decodes=0,
        num_spec_decodes=0,
        num_prefill_tokens=512,
        num_actual_tokens=512,
        spec_sequence_masks=None,
        checkpoint=None,
        _hcu_conv_max_length=512,
    )
    assert mod.max_length(meta_ok, common) == 512

    # Mamba prefix-cache checkpoint must force fallback
    meta_ckpt = NS(**vars(meta_ok))
    meta_ckpt.checkpoint = object()
    assert mod.max_length(meta_ckpt, common) is None

    # CPU tensor must be rejected BEFORE calling torch.cuda.is_current_stream_capturing()
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (_ for _ in ()).throw(AssertionError("must not query CUDA capture on CPU tensor")),
    )
    x_cpu = torch.randn(8192, 512, dtype=torch.bfloat16)
    assert mod._eligible(x_cpu, None, None, None, None, None, None, "silu", meta_ok, False) is False

    # Checkpoint and non-default pad_slot_id rejected in _eligible
    assert mod._eligible(x_cpu, None, None, None, None, None, None, "silu", meta_ckpt, False) is False
    assert (
        mod._eligible(
            x_cpu, None, None, None, None, None, None, "silu", meta_ok, False,
            pad_slot_id=99, expected_pad_slot_id=-1,
        )
        is False
    )


def test_skinny_lm_head_argmax_vocab_cutoff_added_vocab_and_tp_uniform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers import logits_processor as lp_mod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from hcu_vllm_das import skinny_lm_head as mod

    # Restore LogitsProcessor methods on teardown so later tests see unmodified Core methods.
    monkeypatch.setattr(lp_mod.LogitsProcessor, "_apply_head", lp_mod.LogitsProcessor._apply_head)
    monkeypatch.setattr(lp_mod.LogitsProcessor, "get_top_tokens", lp_mod.LogitsProcessor.get_top_tokens)
    assert mod.install() is True
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(mod, "_arch_for", lambda d: "gfx938")
    monkeypatch.setattr(mod, "_load_aiter_skinny", lambda: (object(), object()))

    # Mock custom op and TP all_gather
    argmax_calls = []

    def fake_op(x, w, valid_n, vocab_start):
        argmax_calls.append((valid_n, vocab_start))
        m = x.shape[0]
        # Rank 0 scores 1.0 at idx=vocab_start+2; rank 1 scores 5.0 at idx=vocab_start+3
        val = 5.0 if vocab_start > 0 else 1.0
        idx = vocab_start + (3 if vocab_start > 0 else 2)
        return (
            torch.full((m,), val, dtype=torch.float32),
            torch.full((m,), idx, dtype=torch.int64),
        )

    monkeypatch.setattr(torch.ops.hcu_das_lm_head, "skinny_bf16_gemm_argmax", fake_op)
    monkeypatch.setattr(
        lp_mod,
        "get_current_vllm_config",
        lambda: NS(model_config=NS(head_dtype=torch.bfloat16)),
    )
    fallback_calls = []
    orig_get_top = getattr(lp_mod.LogitsProcessor.get_top_tokens, "__wrapped__")

    # 1) Shared larger head: org_vocab_size < n - num_pad -> must clamp valid_n to org_vocab_size - vocab_start
    n, k = 124160, 2048
    w = torch.empty((n, k), dtype=torch.bfloat16)
    x = torch.empty((4, k), dtype=torch.bfloat16)
    lp = lp_mod.LogitsProcessor(vocab_size=n, org_vocab_size=100000, scale=1.0, soft_cap=None)
    lm_head = NS(
        weight=w,
        tp_size=1,
        shard_indices=NS(
            org_vocab_start_index=0,
            num_org_vocab_padding=64,
            num_added_elements_padded=0,
            num_org_elements_padded=n,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    with torch.no_grad():
        out = lp.get_top_tokens(lm_head, x, None)
    assert argmax_calls[-1] == (100000, 0)
    assert out.shape == (4,)

    # 2) Added vocab (num_added_elements_padded > 0) -> must fall back
    lm_head_added = NS(
        weight=w,
        tp_size=1,
        shard_indices=NS(
            org_vocab_start_index=0,
            num_org_vocab_padding=64,
            num_added_elements_padded=128,
            num_org_elements_padded=n - 128,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    # Patch _apply_head to detect fallback when get_top_tokens delegates to orig
    monkeypatch.setattr(
        lp,
        "_apply_head",
        lambda *a, **kw: fallback_calls.append("fallback") or torch.zeros((4, 16)),
    )
    monkeypatch.setattr(lp, "_mask_outside_vocab", lambda lm, logits: logits)
    with torch.no_grad():
        res_fb = lp.get_top_tokens(lm_head_added, x, None)
    assert fallback_calls == ["fallback"] and res_fb.shape == (4,)

    # 3) TP=2 uniform admission + all_gather chooses winning rank's global token ID
    lp_tp2 = lp_mod.LogitsProcessor(vocab_size=2 * n, org_vocab_size=2 * n - 64, scale=1.0, soft_cap=None)
    lm_tp2 = NS(
        weight=w,
        tp_size=2,
        org_vocab_size=2 * n - 64,
        org_vocab_size_padded=2 * n,
        shard_indices=NS(
            org_vocab_start_index=0,
            num_org_vocab_padding=0,
            num_added_elements_padded=0,
            num_org_elements_padded=n,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    monkeypatch.setattr(
        lp_mod,
        "tensor_model_parallel_all_gather",
        lambda pair, dim=-1: torch.cat(
            [pair, torch.stack([torch.full((4,), 5.0), torch.full((4,), float(n + 3))], dim=-1)],
            dim=dim,
        ),
    )
    with torch.no_grad():
        top_tp2 = lp_tp2.get_top_tokens(lm_tp2, x, None)
    assert top_tp2.tolist() == [n + 3] * 4

    # 4) TP=2 where tail rank would have valid_n <= 0 (org_vocab_size <= n) -> ALL ranks fall back symmetrically
    lp_tp2_unbal = lp_mod.LogitsProcessor(vocab_size=2 * n, org_vocab_size=n - 10, scale=1.0, soft_cap=None)
    fallback_calls.clear()
    monkeypatch.setattr(
        lp_tp2_unbal,
        "_apply_head",
        lambda *a, **kw: fallback_calls.append("tp2_fb") or torch.zeros((4, 16)),
    )
    monkeypatch.setattr(lp_tp2_unbal, "_mask_outside_vocab", lambda lm, logits: logits)
    with torch.no_grad():
        lp_tp2_unbal.get_top_tokens(lm_tp2, x, None)
    assert fallback_calls == ["tp2_fb"]

    # 5) TP=2 with added vocab on rank 1 only (rank 0 shard has num_added_elements_padded=0,
    #    but global org_vocab_size_padded != tp_size * n): BOTH rank 0 and rank 1 fall back
    #    symmetrically, preventing TP collective deadlock.
    lp_tp2_added = lp_mod.LogitsProcessor(
        vocab_size=2 * n, org_vocab_size=2 * n - 128, scale=1.0, soft_cap=None
    )
    fallback_calls.clear()
    monkeypatch.setattr(
        lp_tp2_added,
        "_apply_head",
        lambda *a, **kw: fallback_calls.append("added_fb") or torch.zeros((4, 16)),
    )
    monkeypatch.setattr(lp_tp2_added, "_mask_outside_vocab", lambda lm, logits: logits)
    lm_tp2_added_r0 = NS(
        weight=w,
        tp_size=2,
        org_vocab_size=2 * n - 128,
        org_vocab_size_padded=2 * n - 64,
        shard_indices=NS(
            org_vocab_start_index=0,
            num_org_vocab_padding=0,
            num_added_elements_padded=0,
            num_org_elements_padded=n,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    lm_tp2_added_r1 = NS(
        weight=w,
        tp_size=2,
        org_vocab_size=2 * n - 128,
        org_vocab_size_padded=2 * n - 64,
        shard_indices=NS(
            org_vocab_start_index=n,
            num_org_vocab_padding=64,
            num_added_elements_padded=64,
            num_org_elements_padded=n - 64,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    with torch.no_grad():
        lp_tp2_added.get_top_tokens(lm_tp2_added_r0, x, None)
        lp_tp2_added.get_top_tokens(lm_tp2_added_r1, x, None)
    assert fallback_calls == ["added_fb", "added_fb"]

    # 6) TP=2 where lm_head.org_vocab_size <= (tp_size - 1) * n < lp.org_vocab_size:
    #    BOTH ranks fall back symmetrically.
    lp_tp2_small_head = lp_mod.LogitsProcessor(
        vocab_size=2 * n, org_vocab_size=2 * n - 64, scale=1.0, soft_cap=None
    )
    fallback_calls.clear()
    monkeypatch.setattr(
        lp_tp2_small_head,
        "_apply_head",
        lambda *a, **kw: fallback_calls.append("head_fb") or torch.zeros((4, 16)),
    )
    monkeypatch.setattr(lp_tp2_small_head, "_mask_outside_vocab", lambda lm, logits: logits)
    lm_tp2_small_r0 = NS(
        weight=w,
        tp_size=2,
        org_vocab_size=n - 16,
        org_vocab_size_padded=2 * n,
        shard_indices=NS(
            org_vocab_start_index=0,
            num_org_vocab_padding=0,
            num_added_elements_padded=0,
            num_org_elements_padded=n,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
    )
    with torch.no_grad():
        lp_tp2_small_head.get_top_tokens(lm_tp2_small_r0, x, None)
    assert fallback_calls == ["head_fb"]


def test_gdn_mtp_workspace_capture_isolation_and_hc_combine_guards(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from hcu_vllm_das import gdn_mtp_fused as mtp
    from hcu_vllm_das.qwen4 import hc_combine_norm as hc
    from hcu_vllm_das.models.hy_v4_flash import attention as hyv4_attn

    # Capture-time workspace miss must NOT write into global _WS_CACHE/_RETAINED_WS
    saved_cache = dict(mtp._WS_CACHE)
    saved_ret = list(mtp._RETAINED_WS)
    mtp._WS_CACHE.clear()
    mtp._RETAINED_WS.clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(torch, "empty", lambda shape, **kw: torch.zeros(shape, dtype=kw["dtype"]))
        ws_q, ws_k = mtp._get_workspace(torch.device("cuda:0"), 32, 4)
        assert ws_q.shape == (32, 4, 128) and ws_k.shape == (32, 4, 128)
        assert mtp._WS_CACHE == {} and mtp._RETAINED_WS == []
    finally:
        mtp._WS_CACHE.clear()
        mtp._WS_CACHE.update(saved_cache)
        mtp._RETAINED_WS[:] = saved_ret

    # Missing top-level boltops package must NOT emit spurious warning
    def _raise_missing(name):
        err = ModuleNotFoundError(f"No module named '{name}'")
        err.name = "boltops"
        raise err

    monkeypatch.setattr(hc, "import_module", _raise_missing)
    with caplog.at_level("WARNING"):
        assert hc._load_boltops_module() is None
    assert not any("Failed to load boltops" in rec.message for rec in caplog.records)

    # _mla_class(True, 16) must return the exact same cached class every call
    c1 = hyv4_attn._mla_class(True, 16)
    c2 = hyv4_attn._mla_class(True, 16)
    assert c1 is c2


def test_hyv4_single_group_route_respects_masks_padding_when_skip_padding_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.envs as vllm_envs
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )
    from hcu_vllm_das.models.hy_v4_flash import single_group as sg

    monkeypatch.setattr(sg, "_compiled_select", lambda: sg._select_impl)
    monkeypatch.setattr(sg, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    monkeypatch.setattr(vllm_envs, "VLLM_MOE_SKIP_PADDING", True)
    monkeypatch.setattr(vllm_envs, "VLLM_BATCH_INVARIANT", False)

    for skip_padding in (False, True):
        router = object.__new__(GroupedTopKRouter)
        router.num_expert_group = 1
        router.topk_group = 1
        router.scoring_func = "sigmoid"
        router.num_fused_shared_experts = 0
        router.e_score_correction_bias = torch.zeros(8, dtype=torch.float32)
        router.global_num_experts = 8
        router.top_k = 2
        router.renormalize = True
        router.routed_scaling_factor = 1.0
        router.skip_padding = skip_padding
        router._compute_routing = GroupedTopKRouter._compute_routing.__get__(
            router, GroupedTopKRouter
        )
        assert sg.bind_single_group(router) is True

        hidden = torch.zeros((2, 16), dtype=torch.bfloat16)
        logits = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
             [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]],
            dtype=torch.float32,
        )
        ctx = NS(
            no_compile_layers={},
            attn_metadata=None,
            is_padding=torch.tensor([False, True], dtype=torch.bool),
        )
        monkeypatch.setattr(
            "vllm.model_executor.layers.fused_moe.router.base_router.is_forward_context_available",
            lambda: True,
        )
        monkeypatch.setattr(
            "vllm.model_executor.layers.fused_moe.router.base_router.get_forward_context",
            lambda: ctx,
        )
        w, ids = router._compute_routing(hidden, logits, torch.int32)
        assert ids[0].tolist() == [7, 6]
        assert ids[1].tolist() == [-1, -1]
        assert w[1].tolist() == [0.0, 0.0]
