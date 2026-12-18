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


@pytest.mark.parametrize("rows", [4, 256])
def test_attention_keeps_validated_kernel_after_binding(monkeypatch, rows):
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
    t = torch.empty((rows, 6144), device="meta", dtype=torch.bfloat16)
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


@pytest.mark.parametrize("requests", [2, 32, 64])
def test_q4_passes_packed_ba_and_delegates_mixed(monkeypatch, requests):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from vllm_hcu.model_executor.layers.shaobo_qwen35.gdn import packed_forward

    rows = requests * 4
    meta = gdn.GDNAttentionMetadata.__new__(gdn.GDNAttentionMetadata)
    for k, v in {
        "spec_sequence_masks": True,
        "num_prefills": 0,
        "num_decodes": 0,
        "num_actual_tokens": rows,
        "num_spec_decodes": requests,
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
        in_proj_qkvz=lambda x: (x.new_empty((rows, 16384)), None),
        in_proj_ba=lambda x: (x.new_empty((rows, 96)), None),
        _output_projection=lambda x, z: x,
    )
    old = Mock()
    f = packed_forward(layer, old)
    x = torch.empty(rows, 5120, dtype=torch.bfloat16)
    f(x)
    object.__setattr__(meta, "num_prefills", 1)
    f(x)
    old.assert_called_once_with(x)
    assert calls == [(16384, 96, 96)]


def test_bs64_greedy_draft_and_fallback(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import head

    logits = Mock(ndim=2, is_cuda=True, dtype=torch.bfloat16)
    logits.size.side_effect = (64, 248320).__getitem__
    logits.is_contiguous.return_value = True
    model = NS(compute_logits=Mock(return_value=logits))
    spec = NS(use_local_argmax_reduction=False, model=model)
    stock, reduce = Mock(), Mock()
    monkeypatch.setattr(head, "argmax", reduce)
    sample = binding._draft(spec, stock)
    x = torch.empty(64, 5120, dtype=torch.bfloat16)
    assert sample(x) is reduce.return_value
    reduce.assert_called_once_with(logits, 4096, 4)
    stock.assert_not_called()

    assert sample(x[:63]) is stock.return_value
    spec.use_local_argmax_reduction = True
    assert sample(x) is stock.return_value
    model.compute_logits.assert_called_once_with(x)


def test_bs64_per_token_quant_and_fallback(monkeypatch):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import quant

    stock, pair = Mock(), Mock()
    monkeypatch.setattr(quant, "quant_pair", pair)
    apply = binding._quant(stock)
    x = torch.empty(256, 5120, dtype=torch.bfloat16)
    assert apply(x) is pair.return_value
    assert apply(x[:252]) is stock.return_value
    pair.assert_called_once_with(x)


@pytest.mark.parametrize("mixed", [False, True])
def test_prefill_keeps_token_order_and_writes_once(monkeypatch, mixed):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    from vllm_hcu.model_executor.layers.shaobo_qwen35 import state
    from vllm_hcu.model_executor.layers.shaobo_qwen35.gdn import _prefill

    # Distinct rows expose swapped inputs and incorrect reassembly.
    x = torch.arange(20.0).reshape(-1, 1)
    out = torch.full_like(x, -1)
    slots = torch.arange(1, 17)
    active = slots % 2 == 0
    pool = object()
    meta = NS(
        num_actual_tokens=20 if mixed else 16,
        spec_sequence_masks=mixed if mixed else None,
        spec_token_indx=torch.tensor([2, 3, 4, 5]),
        non_spec_token_indx=torch.tensor([0, 1, *range(6, 20)]),
        num_spec_decodes=1,
        spec_state_indices_tensor=torch.ones(1, 4, dtype=torch.int32),
        num_accepted_tokens=torch.ones(1),
        spec_query_start_loc=torch.tensor([0, 4]),
        has_initial_state=active,
        non_spec_state_indices_tensor=slots,
        non_spec_query_start_loc=None,
        prefill_query_start_loc=None,
        prefill_state_indices=slots,
        prefill_has_initial_state=active,
        chunk_indices=None,
        chunk_offsets=None,
    )
    gather, scatter = Mock(), Mock()
    final = object()
    monkeypatch.setattr(state, "gather", gather)
    monkeypatch.setattr(state, "scatter", scatter)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(gdn, "causal_conv1d_update", lambda x, *a, **kw: x)
    monkeypatch.setattr(gdn, "causal_conv1d_fn", lambda x, *a, **kw: x)
    monkeypatch.setattr(
        gdn, "fused_sigmoid_gating_delta_rule_update", lambda q, **kw: (q + 100, None)
    )
    monkeypatch.setattr(
        gdn, "fused_post_conv_prep", lambda conv_output, **kw: (conv_output,) * 5
    )

    def chunk(q, initial_state, **kwargs):
        assert initial_state is gather.return_value
        return q + 10, final

    layer = NS(
        kv_cache=(None, pool),
        conv1d=NS(weight=torch.empty(1, 1, 1), bias=None),
        activation=None,
        A_log=None,
        dt_bias=None,
        num_k_heads=16,
        tp_size=1,
        head_k_dim=128,
        head_v_dim=128,
        rearrange_mixed_qkv=lambda t: (t.unsqueeze(0),) * 3,
        chunk_gated_delta_rule=chunk,
    )
    _prefill(layer, meta, x, x, x, out)
    expected = x + 10
    if mixed:
        expected[2:6] = x[2:6] + 100
    else:
        expected[16:] = -1
    torch.testing.assert_close(out, expected)
    gather.assert_called_once_with(pool, slots, active)
    scatter.assert_called_once_with(pool, slots, final)
