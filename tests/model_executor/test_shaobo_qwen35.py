# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only contract checks. No distributed worker or weights needed."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.model_executor.layers.shaobo_qwen35 import binding
from vllm_hcu.model_executor.layers.shaobo_qwen35.gdn import q4_impl
from vllm_hcu.model_executor.layers.shaobo_qwen35.gemm import scaled_mm_impl
from vllm_hcu.model_executor.layers.shaobo_qwen35.tiles import FP8


def config():
    text = NS(
        model_type="qwen3_5_text",
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=24,
        vocab_size=248320,
    )
    return NS(
        model_config=NS(
            hf_text_config=text, dtype=torch.bfloat16, quantization="compressed-tensors"
        ),
        compilation_config=NS(mode=0),
        speculative_config=NS(method="mtp", num_speculative_tokens=3),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
    )


@pytest.mark.parametrize(
    "section,field,bad",
    [
        ("model_config", "dtype", torch.float16),
        ("model_config", "quantization", "awq"),
        ("parallel_config", "tensor_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "data_parallel_size", 2),
        ("speculative_config", "method", "ngram"),
        ("speculative_config", "num_speculative_tokens", 2),
        ("compilation_config", "mode", 3),
    ],
)
def test_config_guards(section, field, bad):
    cfg = config()
    assert binding._eligible(cfg)
    setattr(getattr(cfg, section), field, bad)
    assert not binding._eligible(cfg)


def test_lora_and_other_models():
    cfg = config()
    cfg.lora_config = object()
    assert not binding._eligible(cfg)
    cfg.lora_config = None
    cfg.model_config.hf_text_config.hidden_size = 4096
    assert not binding._eligible(cfg)


def test_master_off_does_not_probe_gpu(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    runner = type("HcuGPUModelRunnerV2", (), {})()
    runner.vllm_config = config()
    binding.bind_runner(runner)
    assert not hasattr(runner, "_shaobo_bound")


def test_shared_processor_is_instance_local(monkeypatch):
    from vllm import _custom_ops
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    classes = [
        (LogitsProcessor, "_apply_head"),
        (Qwen3NextAttention, "forward"),
        (QwenGatedDeltaNetAttention, "_forward_core"),
        (_custom_ops, "scaled_fp8_quant"),
    ]
    old = [getattr(c, m) for c, m in classes]
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: NS(gcnArchName="gfx946:sramecc+"),
    )
    obj = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(obj)
    runner = type("HcuGPUModelRunnerV2", (), {})()
    runner.device = "cuda"
    runner.vllm_config = config()
    runner.model = obj
    runner.speculator = NS(
        use_local_argmax_reduction=False, _greedy_sample_draft=lambda x: x
    )
    runner.get_draft_model = lambda: obj
    binding.bind_runner(runner)
    installed = obj._apply_head
    assert "_apply_head" in vars(obj)
    binding.bind_runner(runner)
    assert obj._apply_head is installed
    assert [getattr(c, m) for c, m in classes] == old
    assert runner.speculator._greedy_sample_draft.__module__ == binding.__name__


def test_unsupported_gemm_preserves_arguments():
    old = Mock()
    hit = Mock()
    mm = scaled_mm_impl(old, hit)
    args = {
        "A": torch.empty((1, 5)),
        "B": torch.empty((5, 9)),
        "As": None,
        "Bs": None,
        "bias": None,
        "out_dtype": torch.bfloat16,
        "output_shape": [1, 9],
    }
    assert mm(**args) is old.return_value
    old.assert_called_once_with(**args)
    hit.assert_not_called()


def test_quant_ub_and_local_draft_fall_back():
    old = Mock()
    t = torch.ones(4, 5120)
    ub = torch.tensor(1.0)
    assert binding._quant(old)(t, None, ub) is old.return_value
    old.assert_called_once_with(t, None, ub)
    draft = Mock()
    x = torch.ones(16, 4)
    binding._draft(NS(use_local_argmax_reduction=True), draft)(x)
    draft.assert_called_once_with(x)


def test_gdn_no_metadata_calls_original_once(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    monkeypatch.setattr(gdn, "get_forward_context", lambda: NS(attn_metadata=None))
    original = Mock()
    f = q4_impl(NS(prefix="layer"), original, Mock())
    f("qkv", "b", "a", "out")
    original.assert_called_once_with("qkv", "b", "a", "out")


def test_splitk_unmasked_loads_are_in_bounds():
    for (m, n, k), ((tm, tn, tk, _, _), parts) in FP8.items():
        if parts > 1:
            assert m % tm == n % tn == k % tk == 0


def test_attention_keeps_validated_kernel_after_binding(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import quant

    kernel = type("ChannelWiseTorchFP8ScaledMMLinearKernel", (), {})()
    kernel.quant_fp8 = NS(
        use_per_token_if_dynamic=True, static=False, num_token_padding=None
    )
    kernel.fp8_dtype = torch.float8_e4m3fn
    kernel.config = NS(out_dtype=None)
    kernel.apply_scaled_mm = Mock(_hcu_fp8_target_triton_wrapper=True)
    kernel._get_layer_params = lambda out: (
        torch.empty((6144, 5120), device="meta", dtype=torch.float8_e4m3fn),
        torch.empty((5120, 1), device="meta"),
        None,
        None,
    )
    out = NS(scheme=NS(fp8_linear=kernel), bias=None, tp_size=1)
    t = torch.empty((4, 6144), device="meta", dtype=torch.bfloat16)
    layer = NS(
        o_proj=out,
        qkv_proj=lambda x: (x, None),
        _project_qkv_gate=lambda x, p: (x, x, x, x),
        attn=lambda q, k, v: t,
    )
    monkeypatch.setattr(quant, "gate", lambda x, qkv, fuse: (t, t))
    call = binding._attention(layer, Mock())
    kernel.apply_scaled_mm = Mock(_hcu_fp8_target_triton_wrapper=False)
    assert call(None, t) is kernel.apply_scaled_mm.return_value
    kernel.apply_scaled_mm.assert_called_once()


def test_q4_passes_packed_ba_and_delegates_mixed(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from vllm_hcu.model_executor.layers.shaobo_qwen35.gdn import packed_forward

    meta = gdn.GDNAttentionMetadata.__new__(gdn.GDNAttentionMetadata)
    for k, v in {
        "spec_sequence_masks": True,
        "num_prefills": 0,
        "num_decodes": 0,
        "num_actual_tokens": 8,
        "num_spec_decodes": 2,
    }.items():
        object.__setattr__(meta, k, v)
    monkeypatch.setattr(
        gdn, "get_forward_context", lambda: NS(attn_metadata={"layer": meta})
    )
    calls = []
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_attention_core",
        lambda q, b, a, *args, **kwargs: calls.append(
            (q.stride(0), b.stride(0), a.stride(0))
        ),
    )
    layer = NS(
        prefix="layer",
        tp_size=1,
        key_dim=2048,
        value_dim=6144,
        head_v_dim=128,
        in_proj_qkvz=lambda x: (x.new_empty((8, 16384)), None),
        in_proj_ba=lambda x: (x.new_empty((8, 96)), None),
        _output_projection=lambda x, z: x,
    )
    old = Mock()
    f = packed_forward(layer, old)
    x = torch.empty(8, 5120, dtype=torch.bfloat16)
    f(x)
    object.__setattr__(meta, "num_prefills", 1)
    f(x)
    old.assert_called_once_with(x)
    assert calls == [(16384, 96, 96)]
