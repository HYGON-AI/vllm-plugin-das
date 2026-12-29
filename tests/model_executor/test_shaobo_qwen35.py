# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only contract checks. No distributed worker or weights needed."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from compressed_tensors.quantization import QuantizationStrategy

from vllm_hcu.model_executor.layers.shaobo_qwen35 import binding
from vllm_hcu.model_executor.layers.shaobo_qwen35.gdn import q4_impl
from vllm_hcu.model_executor.layers.shaobo_qwen35.gemm import scaled_mm_impl
from vllm_hcu.model_executor.layers.shaobo_qwen35.tiles import FP8


@pytest.fixture(autouse=True)
def dispatch_defaults(monkeypatch):
    monkeypatch.setattr(binding, "vllm_envs", NS(VLLM_BATCH_INVARIANT=False))
    monkeypatch.delenv("VLLM_HCU_GDN_DECODE_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_LIGHTOP_PER_TOKEN_QUANT_FP8", raising=False)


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
        compilation_config=NS(mode=0, is_custom_op_enabled=Mock(return_value=True)),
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


def channel_projection():
    layer = torch.nn.Module()
    layer.weight = torch.empty((5120, 6144), device="meta", dtype=torch.float8_e4m3fn).T
    layer.weight_scale = torch.empty((5120, 1), device="meta", dtype=torch.float32)
    layer.bias = None
    layer.tp_size = 1
    kernel = type("ChannelWiseTorchFP8ScaledMMLinearKernel", (), {})()
    kernel.quant_fp8 = NS(
        use_per_token_if_dynamic=True,
        static=False,
        num_token_padding=None,
        forward=Mock(),
    )
    kernel.fp8_dtype = torch.float8_e4m3fn
    kernel.config = NS(out_dtype=None)
    kernel.apply_scaled_mm = Mock(_hcu_fp8_target_triton_wrapper=True)
    kernel._get_layer_params = lambda out: (out.weight, out.weight_scale, None, None)
    layer.scheme = NS(strategy=QuantizationStrategy.CHANNEL, fp8_linear=kernel)
    return layer


def decoder_layer(*, full_attention):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = channel_projection()
    layer.mlp.down_proj = channel_projection()
    if full_attention:
        attn = object.__new__(Qwen3NextAttention)
        torch.nn.Module.__init__(attn)
        attn.attn_output_gate = True
        attn.num_heads = 24
        attn.head_dim = 256
        attn.qkv_proj = channel_projection()
        attn.o_proj = channel_projection()
        layer.self_attn = attn
    else:
        gdn = object.__new__(QwenGatedDeltaNetAttention)
        torch.nn.Module.__init__(gdn)
        gdn.gqa_interleaved_layout = False
        gdn._forward_method = Mock()
        gdn.in_proj_qkvz = channel_projection()
        gdn.out_proj = channel_projection()
        layer.linear_attn = gdn
    return layer


@pytest.fixture
def runner(monkeypatch):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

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
    runner.model = torch.nn.Module()
    runner.model.model = torch.nn.Module()
    runner.model.model.layers = torch.nn.ModuleList(
        decoder_layer(full_attention=i % 4 == 3) for i in range(64)
    )
    runner.model.logits_processor = obj
    draft = decoder_layer(full_attention=True)
    draft.logits_processor = obj
    runner.speculator = NS(
        model=draft, use_local_argmax_reduction=False, _greedy_sample_draft=lambda x: x
    )
    runner.get_draft_model = Mock(return_value=draft)
    return runner


def fp8_kernels(runner):
    return [
        layer.scheme.fp8_linear
        for model in (runner.model, runner.speculator.model)
        for layer in model.modules()
        if hasattr(getattr(layer, "scheme", None), "fp8_linear")
    ]


def gdn_methods(runner):
    return {
        layer.linear_attn: layer.linear_attn._forward_method
        for layer in runner.model.model.layers
        if hasattr(layer, "linear_attn")
    }


def test_shared_processor_is_instance_local(runner):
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
    obj = runner.model.logits_processor
    gdn = runner.model.model.layers[0].linear_attn
    forward = gdn._forward_method
    runner.model = torch.nn.ModuleDict({"language_model": runner.model})
    binding.bind_runner(runner)
    installed = obj._apply_head
    assert "_apply_head" in vars(obj)
    assert "_forward_core" in vars(gdn)
    assert gdn._forward_method is not forward
    binding.bind_runner(runner)
    assert obj._apply_head is installed
    assert [getattr(c, m) for c, m in classes] == old
    assert runner.speculator._greedy_sample_draft.__module__ == binding.__name__


@pytest.mark.parametrize(
    "case",
    ["int8", "block", "static", "weight", "scale", "missing", "partial", "invariant"],
)
def test_incompatible_target_leaves_all_bindings_untouched(monkeypatch, runner, case):
    layers = runner.model.model.layers
    gdn = layers[0].linear_attn
    down = layers[-1].mlp.down_proj
    if case == "int8":
        for layer in runner.model.modules():
            if hasattr(layer, "scheme"):
                layer.scheme = NS(int8_linear=Mock())
    elif case == "block":
        down.scheme.strategy = QuantizationStrategy.BLOCK
    elif case == "static":
        layers[37].linear_attn.out_proj.scheme.fp8_linear.quant_fp8.static = True
        assert sum(k.quant_fp8.static for k in fp8_kernels(runner)) == 1
    elif case == "weight":
        down.weight = down.weight.to(torch.int8)
    elif case == "scale":
        layers[-1].self_attn.o_proj.weight_scale = torch.ones(1)
    elif case == "missing":
        del gdn.in_proj_qkvz
    elif case == "partial":
        runner.model.model.layers = layers[:-1]
    elif case == "invariant":
        monkeypatch.setattr(binding.vllm_envs, "VLLM_BATCH_INVARIANT", True)
        assert not binding._eligible(runner.vllm_config)

    sample = runner.speculator._greedy_sample_draft
    methods = gdn_methods(runner)
    kernels = fp8_kernels(runner)
    original = [(k.apply_scaled_mm, k.quant_fp8.forward) for k in kernels]
    binding.bind_runner(runner)
    assert not hasattr(runner, "_shaobo_bound")
    assert "_apply_head" not in vars(runner.model.logits_processor)
    for module, forward in methods.items():
        assert "_forward_core" not in vars(module)
        assert module._forward_method is forward
    assert runner.speculator._greedy_sample_draft is sample
    assert [(k.apply_scaled_mm, k.quant_fp8.forward) for k in kernels] == original
    runner.get_draft_model.assert_not_called()


@pytest.mark.parametrize("backend", [None, "hcu-boltops", "hcu-aiter", "triton"])
def test_backend_controls_only_gdn_bindings(monkeypatch, runner, backend):
    if backend is not None:
        monkeypatch.setenv("VLLM_HCU_GDN_DECODE_BACKEND", backend)
    methods = gdn_methods(runner)
    kernels = {k: k.apply_scaled_mm for k in fp8_kernels(runner)}
    assert len(methods) == 48
    assert len(kernels) == 260  # Four projections per target and draft layer.
    binding.bind_runner(runner)
    for gdn, forward in methods.items():
        assert ("_forward_core" in vars(gdn)) == (backend is None)
        assert (gdn._forward_method is not forward) == (backend is None)
    assert all(k.apply_scaled_mm is not mm for k, mm in kernels.items())
    assert "_apply_head" in vars(runner.model.logits_processor)


@pytest.mark.parametrize("value", ["0", "false", "1"])
@pytest.mark.parametrize("quant_enabled", [False, True])
def test_fp8_binding_switches(monkeypatch, runner, value, quant_enabled):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM", value)
    op_enabled = runner.vllm_config.compilation_config.is_custom_op_enabled
    op_enabled.return_value = quant_enabled
    gemm_enabled = value == "1"
    bind_quant = gemm_enabled and quant_enabled
    kernels = {k: (k.apply_scaled_mm, k.quant_fp8.forward) for k in fp8_kernels(runner)}
    binding.bind_runner(runner)
    for kernel, (mm, quant) in kernels.items():
        assert (kernel.apply_scaled_mm is not mm) == gemm_enabled
        assert (kernel.quant_fp8.forward is not quant) == bind_quant
    for layer in (*runner.model.model.layers, runner.speculator.model):
        if hasattr(layer, "self_attn"):
            assert ("forward" in vars(layer.self_attn)) == bind_quant
    if gemm_enabled:
        op_enabled.assert_called_once_with("quant_fp8")
    assert "_apply_head" in vars(runner.model.logits_processor)
    assert all("_forward_core" in vars(gdn) for gdn in gdn_methods(runner))


@pytest.mark.parametrize("lightop", [False, True])
@pytest.mark.parametrize("rows", [4, 5, 64, 256])
def test_lightop_keeps_per_token_and_gate_quantization(
    monkeypatch, runner, lightop, rows
):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import quant

    monkeypatch.setenv("VLLM_HCU_USE_LIGHTOP_PER_TOKEN_QUANT_FP8", str(int(lightop)))
    pair, gate = Mock(), Mock(side_effect=lambda x, qkv, fuse: (x, x))
    monkeypatch.setattr(quant, "quant_pair", pair)
    monkeypatch.setattr(quant, "gate", gate)

    # Model the stock attention output projection using the same quantizer.
    layer = runner.model.model.layers[3]
    attn = layer.self_attn
    quantizer = attn.o_proj.scheme.fp8_linear.quant_fp8
    stock = quantizer.forward
    attn.forward = lambda positions, x: quantizer.forward(x)
    attn.qkv_proj.forward = lambda x: (x, None)
    attn._project_qkv_gate = lambda x, positions: (x, x, x, x)
    attn.attn = lambda q, k, v: v
    down = layer.mlp.down_proj.scheme.fp8_linear
    mm = down.apply_scaled_mm
    binding.bind_runner(runner)

    x = torch.empty(rows, 6144, dtype=torch.bfloat16)
    quantizer.forward(x)
    attn(None, x)
    if lightop or rows == 5:
        assert stock.call_count == 2
        pair.assert_not_called()
        gate.assert_not_called()
    else:
        stock.assert_not_called()
        pair.assert_called_once_with(x)
        gate.assert_called_once_with(x, x, True)
    assert down.apply_scaled_mm is not mm
    assert all("_forward_core" in vars(gdn) for gdn in gdn_methods(runner))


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

    out = channel_projection()
    kernel = out.scheme.fp8_linear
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


@pytest.mark.parametrize("index, expected", [(0, 1), (1, 0)])
def test_tuned_binding_checks_current_device(runner, monkeypatch, index, expected):
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_FP8", "1")
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_TUNED", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    runner.device = torch.device("cuda", index)
    loader = Mock(return_value=None)
    monkeypatch.setattr(binding, "load_for_runner", loader)
    binding.bind_runner(runner)
    assert loader.call_count == expected
    assert runner._shaobo_bound


@pytest.mark.parametrize("arch", ["gfx946", "gfx9460", "gfx938"])
def test_tuned_layer_scope_is_bound_to_exact_arch(runner, monkeypatch, arch):
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_FP8", "1")
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_TUNED", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: NS(gcnArchName=arch + ":xnack-")
    )
    loader = Mock(return_value=Mock())
    monkeypatch.setattr(binding, "load_for_runner", loader)
    attn = runner.model.model.layers[3].self_attn
    stock = attn.forward
    binding.bind_runner(runner)
    if arch == "gfx946":
        loader.assert_called_once()
        assert runner._shaobo_bound
        assert hasattr(attn.forward, "__wrapped__")
    else:
        loader.assert_not_called()
        assert attn.forward == stock
        assert not getattr(runner, "_shaobo_bound", False)


@pytest.mark.parametrize(
    "custom_ops,hcu_enabled,selected_hip,expect_tuned",
    [
        (["none", "+quant_fp8"], True, False, False),
        (["all", "-gemma_rms_norm"], True, True, False),
        (["all"], False, True, False),
        (["all"], True, False, False),
        (["none", "+quant_fp8", "+gemma_rms_norm"], True, True, True),
    ],
)
def test_tuned_norm_respects_vllm_dispatch(
    runner, monkeypatch, custom_ops, hcu_enabled, selected_hip, expect_tuned
):
    from vllm_hcu.model_executor.layers.shaobo_qwen35.tuned import norm

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_GEMMA_RMS_NORM", str(int(hcu_enabled)))
    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_TUNED", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(binding, "load_for_runner", Mock(return_value=Mock()))
    compilation = runner.vllm_config.compilation_config
    compilation.is_custom_op_enabled = lambda op: (
        f"-{op}" not in custom_ops if "all" in custom_ops else f"+{op}" in custom_ops
    )
    layer = type("HcuGemmaRMSNorm", (torch.nn.Module,), {})()
    layer.weight = torch.empty(5120, dtype=torch.bfloat16)
    layer.forward_hip = Mock()
    original = layer.forward_hip if selected_hip else Mock()
    layer._forward_method = original
    runner.model.norm = layer
    specialize = Mock()
    monkeypatch.setattr(norm, "specialize", specialize)
    binding.bind_runner(runner)
    assert runner._shaobo_bound
    assert specialize.call_count == int(expect_tuned)
    assert layer._forward_method is (
        specialize.return_value if expect_tuned else original
    )


@pytest.mark.parametrize("change", ["replace", "storage", "stride", "capacity"])
def test_draft_cache_checked_before_graph_replay_and_verification(
    runner, monkeypatch, change
):
    from vllm_hcu.model_executor.layers.shaobo_qwen35 import draft_head

    monkeypatch.setenv("VLLM_HCU_SHAOBO_QWEN35_TUNED", "1")
    monkeypatch.setenv("VLLM_HCU_Q27_DRAFT_FP8", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(binding, "load_for_runner", lambda *_: NS(INTEGRATED=True))
    monkeypatch.setattr(draft_head, "make_sampler", lambda *_: Mock())
    draft = runner.speculator
    draft.num_speculative_steps = 3
    draft.max_num_reqs = 3
    draft.draft_logits = torch.empty((3, 3, 16))
    propose = draft.propose = Mock()
    sample = runner.sample = Mock()
    binding.bind_runner(runner)
    assert draft.propose(1) is propose.return_value
    assert runner.sample(step=2) is sample.return_value
    if change == "replace":
        draft.draft_logits = torch.empty_like(draft.draft_logits)
    elif change == "storage":
        draft.draft_logits.set_(torch.empty_like(draft.draft_logits))
    elif change == "stride":
        draft.draft_logits.transpose_(0, 1)
    else:
        draft.max_num_reqs += 1
    with pytest.raises(ValueError, match="restart the worker"):
        draft.propose(2)
    with pytest.raises(ValueError, match="restart the worker"):
        runner.sample(step=3)
    propose.assert_called_once_with(1)
    sample.assert_called_once_with(step=2)
