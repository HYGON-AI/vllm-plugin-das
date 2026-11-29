# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_hcu.patch.worker import qwen27b_callbacks as callbacks
from vllm_hcu.patch.worker.op_opt import patch_fla_chunk_o
from vllm_hcu.runtime_compat import scaled_mm


def _qwen27b_method(module, owner, name):
    symbol = f"{owner.__name__}.{name}"
    _, fingerprint, edits = next(
        entry for entry in callbacks.FUNCTION_DELTAS[module.__name__] if entry[0] == symbol
    )
    return callbacks._build_function(vars(owner)[name], fingerprint, edits, symbol)


def test_qwen27b_channel_fp8_requires_per_channel_scales_and_gfx938(monkeypatch):
    from vllm_hcu.ops import qwen27b_small_m_fp8

    monkeypatch.setenv("VLLM_HCU_QWEN27B_DECODE_FP8_QKV", "1")
    monkeypatch.setattr(torch.version, "hip", "test")
    properties = SimpleNamespace(gcnArchName="gfx938:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    monkeypatch.setattr(
        scaled_mm, "_supports_qwen27b_small_m_fp8",
        scaled_mm._supports_qwen27b_small_m_fp8.__wrapped__,
    )
    with FakeTensorMode():
        m, n, k = 32, 14336, 5120
        a = torch.empty((m, k), device="cuda", dtype=torch.float8_e4m3fn)
        b = torch.empty((n, k), device="cuda", dtype=a.dtype).t()
        sa, sb = torch.empty((m, 1), device="cuda"), torch.empty((n, 1), device="cuda")
        scalar = torch.empty((), device="cuda")
        native, fast = (
            Mock(return_value=torch.empty((m, n), device="cuda", dtype=torch.bfloat16))
            for _ in range(2)
        )
        monkeypatch.setattr(scaled_mm, "_CUSTOM_OP_BACKEND", native)
        monkeypatch.setattr(qwen27b_small_m_fp8, "row_major_fp8", fast)

        def run(activation_scale, weight_scale):
            return scaled_mm._channel_fp8_target_triton_impl(
                a, b, activation_scale, weight_scale, torch.bfloat16,
            )

        assert run(sa, sb) is fast.return_value
        for scales in ((sa, scalar), (scalar, sb), (scalar, scalar)):
            assert run(*scales) is native.return_value
        properties.gcnArchName = "gfx936"
        assert run(sa, sb) is native.return_value
        assert fast.call_count == 1
        assert native.call_count == 4


def test_qwen27b_gdn_chunk_o_falls_back_for_strides_device_or_missing_triton(monkeypatch):
    module = ModuleType(patch_fla_chunk_o.TARGET_MODULE)
    module.FLA_CHUNK_SIZE = 64

    def original(q, k, v, h, g=None, scale=None, cu_seqlens=None,
                 chunk_indices=None, chunk_size=64, core_attn_out=None):
        pytest.fail("The selected AITER HIP provider should handle this input")

    module.chunk_fwd_o = original
    hip = Mock(return_value=object())
    triton = Mock(return_value=object())
    monkeypatch.setenv("VLLM_HCU_QWEN27B_GDN_TRITON", "1")
    monkeypatch.setattr(
        patch_fla_chunk_o, "make_provider_selector",
        lambda *_: lambda: (patch_fla_chunk_o.AITER, hip),
    )
    resolve_triton = Mock(return_value=triton)
    monkeypatch.setattr(patch_fla_chunk_o, "_resolve_aiter_triton_chunk_o", resolve_triton)
    assert patch_fla_chunk_o.apply_to_module(module)

    with FakeTensorMode():
        bf16 = {"dtype": torch.bfloat16, "device": "cuda"}
        q = torch.empty((1, 1024, 16, 128), **bf16)
        v = torch.empty((1, 1024, 48, 128), **bf16)
        state = torch.empty((1, 16, 48, 128, 128), **bf16)
        strided = torch.empty_strided(q.shape, (4194304, 4096, 256, 1), **bf16)
        lengths = torch.empty((2,), dtype=torch.int32, device="cuda")
        indices = torch.empty((16, 2), dtype=torch.int32, device="cuda")

        def run(key, chunk_indices):
            return module.chunk_fwd_o(
                q, key, v, state, cu_seqlens=lengths, chunk_indices=chunk_indices,
            )

        assert run(q, indices) is triton.return_value
        assert run(strided, indices) is hip.return_value
        assert run(q, torch.empty((16, 2), dtype=torch.int32)) is hip.return_value
        resolve_triton.return_value = None
        assert run(q, indices) is hip.return_value
        assert triton.call_count == 1
        assert hip.call_count == 3


def test_qwen27b_rope_falls_back_for_incompatible_inputs(monkeypatch):
    from vllm.model_executor.models import qwen3_next

    method = _qwen27b_method(qwen3_next, qwen3_next.Qwen3NextAttention, "_project_qkv_gate")

    class Rope:
        rotary_dim = 64

        def __call__(self, positions, query, key):
            return query, key

    with FakeTensorMode():
        rope = Rope()
        rope.cos_sin_cache = torch.empty((2, 64), dtype=torch.bfloat16, device="cuda")
        norm = Mock(side_effect=lambda tensor: tensor, weight=None, variance_epsilon=1e-6)
        layer = SimpleNamespace(
            use_fused_qk_norm_rope_gate=False, use_hcu_decode_qk_rope_gate=True,
            hcu_qwen27b_batch_sweep=True, rotary_emb=rope, q_norm=norm, k_norm=norm,
            q_size=6144, kv_size=1024, num_heads=24, num_kv_heads=4, head_dim=256,
            attn_output_gate=True,
        )
        qkv = torch.empty((8, 14336), dtype=torch.bfloat16, device="cuda")
        positions = torch.empty((8,), dtype=torch.long, device="cuda")
        fused = Mock(return_value=(object(), object(), object()))
        monkeypatch.setattr(qwen3_next, "fused_qk_rmsnorm_rope_gate", fused)

        assert method(layer, qkv, positions)[0] is fused.return_value[0]
        assert method(layer, qkv.float(), positions)[0].dtype == torch.float32
        strided = torch.empty_strided(qkv.shape, (28672, 2), dtype=qkv.dtype, device="cuda")
        assert method(layer, strided, positions)[0].shape == (8, 6144)
        assert method(layer, qkv, torch.empty((8,), dtype=torch.long))[0].shape == (8, 6144)
        rope.cos_sin_cache = rope.cos_sin_cache.float()
        assert method(layer, qkv, positions)[0].shape == (8, 6144)
        assert fused.call_count == 1


@pytest.mark.parametrize("case", (
    "supported", "fp32-logits", "vocab-mismatch", "logits-input", "quantized-head",
    "lora", "probabilistic-draft", "local-argmax", "batch-invariant",
    "custom-processor", "gfx936", "moe",
))
def test_qwen27b_mtp_requires_dense_model_and_standard_logits(monkeypatch, case):
    from vllm import envs
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MoeMTP, Qwen3_5MTP
    from vllm.v1.worker.gpu.spec_decode.mtp import speculator

    from vllm_hcu.ops import qwen27b_draft_head as draft

    class CustomLogitsProcessor(LogitsProcessor):
        pass

    def module(cls, **attrs):
        result = object.__new__(cls)
        torch.nn.Module.__init__(result)
        for name, value in attrs.items():
            setattr(result, name, value)
        return result

    load = _qwen27b_method(speculator, speculator.MTPSpeculator, "load_draft_model")
    weight = SimpleNamespace(
        shape=(248320, 5120), dtype=torch.bfloat16, is_cuda=True,
        device=torch.device("cuda"), is_contiguous=lambda: True,
    )
    head = SimpleNamespace(
        weight=weight, tp_size=1, quant_method=UnquantizedEmbeddingMethod(),
        shard_indices=SimpleNamespace(num_org_vocab_padding=0),
    )
    processor_args = dict(
        logits_as_input=False, org_vocab_size=248320, vocab_size=248320,
        head_dtype=torch.bfloat16, soft_cap=None, scale=1.0,
    )
    processor = module(LogitsProcessor, **processor_args)
    model = module(Qwen3_5MTP, lm_head=head, logits_processor=processor, model=SimpleNamespace())
    moe = module(Qwen3_5MoeMTP, lm_head=head, logits_processor=processor, model=SimpleNamespace())
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(lora_config=None, speculative_config=None),
        draft_logits=None, use_local_argmax_reduction=False,
    )
    loaded = Mock(return_value=model)
    pack = Mock(return_value=object())
    monkeypatch.setenv("VLLM_HCU_QWEN27B_DECODE_FP8_DRAFT_HEAD", "1")
    monkeypatch.setenv("VLLM_HCU_QWEN27B_B1_PAD_DRAFT_HEAD", "1")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.version, "hip", "test")
    gpu = SimpleNamespace(gcnArchName="gfx938")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: gpu)
    monkeypatch.setattr(speculator, "load_eagle_model", loaded)
    monkeypatch.setattr(draft, "prepare_weight", pack)

    overrides = {
        "fp32-logits": (processor, "head_dtype", torch.float32),
        "vocab-mismatch": (processor, "org_vocab_size", 248319),
        "logits-input": (processor, "logits_as_input", True),
        "quantized-head": (head, "quant_method", object()),
        "lora": (runner.vllm_config, "lora_config", object()),
        "probabilistic-draft": (runner, "draft_logits", object()),
        "local-argmax": (runner, "use_local_argmax_reduction", True),
        "batch-invariant": (envs, "VLLM_BATCH_INVARIANT", True),
        "custom-processor": (
            model, "logits_processor", module(CustomLogitsProcessor, **processor_args),
        ),
        "gfx936": (gpu, "gcnArchName", "gfx936"),
    }
    if case == "moe":
        loaded.return_value = moe
    elif case in overrides:
        monkeypatch.setattr(*overrides[case])

    assert load(runner, None, set()) is loaded.return_value
    if case == "supported":
        assert runner._qwen27b_b1_pad_draft_head is True
        assert runner._qwen27b_fp8_draft_head is pack.return_value
        pack.assert_called_once_with(weight)
    else:
        assert runner._qwen27b_b1_pad_draft_head is False
        assert runner._qwen27b_fp8_draft_head is None
        pack.assert_not_called()


def test_qwen27b_mtp_rerank_keeps_first_token_for_ties_and_nans(monkeypatch):
    from vllm_hcu.ops import qwen27b_draft_head as draft

    hidden = torch.ones((8, 256), dtype=torch.bfloat16)
    weight = torch.full((32, 256), -1, dtype=torch.bfloat16)
    weight[17:19] = 1
    logits = torch.arange(32).expand(8, -1)
    monkeypatch.setattr(draft, "fp8_logits", lambda *_: logits)

    for rerank_weight in (weight, weight.index_fill(0, torch.tensor([17, 18]), float("nan"))):
        actual = draft.top_tokens(hidden, rerank_weight, None, None)
        torch.testing.assert_close(actual, torch.full((8,), 17, dtype=torch.long))


def test_qwen27b_mtp_weight_refresh_keeps_existing_graph_buffers(monkeypatch):
    from vllm_hcu.ops import qwen27b_draft_head as draft

    weight = torch.zeros((4100, 16), dtype=torch.bfloat16)
    packed, scales = draft.prepare_weight(weight)
    pointers = packed.data_ptr(), scales.data_ptr()
    runner = SimpleNamespace(
        model=SimpleNamespace(lm_head=SimpleNamespace(weight=weight)),
        _qwen27b_fp8_draft_head=(packed, scales),
    )
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    weight[:, ::2] = 1
    weight[-4:, 1::2] = 5

    callbacks._refresh_mtp_head(runner)

    expected_packed, expected_scales = draft.prepare_weight(weight)
    assert (packed.data_ptr(), scales.data_ptr()) == pointers
    torch.testing.assert_close(packed.float(), expected_packed.float())
    torch.testing.assert_close(scales, expected_scales)
    stream.synchronize.assert_called_once_with()


def test_qwen27b_fp8_fusion_does_not_bypass_a_lora_wrapper():
    from vllm_hcu.ops import qwen27b_fp8_fusions as fusions

    layer = object.__new__(fusions.LinearBase)
    torch.nn.Module.__init__(layer)
    layer.tp_size, layer.bias = 1, None
    kernel = object.__new__(fusions.ChannelWiseTorchFP8ScaledMMLinearKernel)
    kernel.fp8_dtype = torch.float8_e4m3fn
    kernel._hcu_fp8_patch_applied = True
    kernel.config = SimpleNamespace(
        activation_quant_key=fusions.kFp8DynamicTokenSym,
        weight_quant_key=fusions.kFp8StaticChannelSym,
    )
    layer.scheme = SimpleNamespace(fp8_linear=kernel)

    class WrappedProjection(torch.nn.Module):
        def __init__(self, base_layer):
            super().__init__()
            self.base_layer = base_layer

        @property
        def scheme(self):
            return self.base_layer.scheme

    wrapper = WrappedProjection(layer)
    assert wrapper.scheme is layer.scheme
    assert fusions.supports_prequantized(layer)
    assert not fusions.supports_prequantized(wrapper)
