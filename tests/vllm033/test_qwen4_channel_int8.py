# SPDX-License-Identifier: Apache-2.0
"""Qwen4 Channel INT8 admission and preprocessed IPC tensor layout."""

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from hcu_vllm_das.attention import qwen4_qsa
from hcu_vllm_das.quantization import channel_int8_ipc_moe
from hcu_vllm_das.quantization import qwen4_channel_int8 as provider


@pytest.mark.parametrize("source", ["quantization/mtp_int8.py", "qwen4/model.py"])
def test_channel_policy_tracks_mtp_implementation(monkeypatch, source):
    from pathlib import Path

    from vllm import envs
    from vllm.model_executor.layers import quantization as registry

    from hcu_vllm_das import qwen4_channel_int8_activation as activation

    target = Path(activation.__file__).parent / source
    read = Path.read_bytes

    def factor():
        with monkeypatch.context() as patch:
            entries = []

            def register(name):
                def publish(cls):
                    entries.append(name)
                    return cls

                return publish

            patch.setattr(registry, "QUANTIZATION_METHODS", entries)
            patch.setattr(registry, "register_quantization_config", register)
            patch.setattr(registry, "get_quantization_config",
                          lambda name: provider.Qwen4ChannelInt8Config)
            patch.setattr(envs, "environment_variables", dict(envs.environment_variables))
            envs.environment_variables.pop(activation.FACTOR, None)
            patch.setattr(activation, "_publication", None)
            patch.setattr(activation, "_lifecycle", SimpleNamespace(
                run_once=lambda name, publish: publish(),
                require_runtime_healthy=lambda: None,
            ))
            patch.setattr(activation, "version", lambda name: "test")
            activation.activate(SimpleNamespace(vllm_version="0.33.0"))
            return activation.compile_factor()

    before = factor()
    assert factor() == before
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == target else b""))
    assert factor() != before


@pytest.mark.parametrize(
    ("family", "format_name", "requested", "expected"),
    [
        ("qwen4_exp", "int-quantized", provider.QUANTIZATION, provider.QUANTIZATION),
        ("qwen4_exp_mtp", "int-quantized", provider.QUANTIZATION, provider.QUANTIZATION),
        ("qwen4_exp", "int-quantized", None, None),
        ("qwen4_exp", "float-quantized", provider.QUANTIZATION, None),
        ("qwen3_next", "int-quantized", provider.QUANTIZATION, None),
    ],
)
def test_int8_checkpoint_selection(family, format_name, requested, expected):
    hf = SimpleNamespace(
        model_type=family,
        get_text_config=lambda: SimpleNamespace(
            hidden_size=2560, moe_intermediate_size=640, num_experts=512,
            num_experts_per_tok=10,
        ),
    )
    result = provider.Qwen4ChannelInt8Config.override_quantization_method(
        {"quant_method": "compressed-tensors", "format": format_name}, requested,
        hf_config=hf,
    )
    assert result == expected


def test_e5m2_gfx938_is_scoped_to_qwen4_channel_int8():
    cfg = provider.Qwen4ChannelInt8Config.__new__(provider.Qwen4ChannelInt8Config)
    supports = qwen4_qsa._supports_fp8_arch
    assert supports("fp8_e5m2", "gfx938", cfg)
    assert not supports("fp8_e5m2", "gfx938", None)
    assert supports("fp8_e5m2", "gfx936", None)
    assert supports("fp8_e4m3", "gfx938", None)
    assert not supports("fp8_e4m3", "gfx936", cfg)


@pytest.mark.parametrize("ignored_shard", [False, True])
def test_ple_requires_all_int8_shards(monkeypatch, ignored_shard):
    cfg = provider.Qwen4ChannelInt8Config.__new__(provider.Qwen4ChannelInt8Config)
    scheme = {
        "weights": QuantizationArgs(
            num_bits=8, type="int", strategy="channel", dynamic=False, symmetric=True,
        ),
        "input_activations": QuantizationArgs(
            num_bits=8, type="int", strategy="token", dynamic=True, symmetric=True,
        ),
        "format": "int-quantized",
    }
    monkeypatch.setattr(
        cfg, "get_scheme_dict",
        lambda layer, name: None if ignored_shard and name.endswith("shard_1") else scheme,
    )
    monkeypatch.setattr(
        provider, "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(split_ngram_parts=2),
        )),
    )
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    if ignored_shard:
        with pytest.raises(ValueError, match="uniform channelwise INT8 shards"):
            cfg.get_embedding_method(prefix, provider.Qwen4ExpPLEEmbeddingMethod)
    else:
        method = cfg.get_embedding_method(prefix, provider.Qwen4ExpPLEEmbeddingMethod)
        assert type(method) is provider.Qwen4ExpPLEPerRowEmbeddingMethod


@pytest.mark.parametrize("target", ["re:.*ngram_embedding.*", None, "re:.*shard_0$"])
@pytest.mark.parametrize("weight_only", [True, False])
def test_disk_ple_requires_named_int8_shards(target, weight_only):
    from hcu_vllm_das.qwen4 import ple

    # The default Linear group must not turn a BF16 table into an INT8 one,
    # even when its scheme is identical to the explicitly named shard group.
    scheme = {
        "format": "int-quantized",
        "weights": dict(num_bits=8, type="int", strategy="channel", symmetric=True),
        "input_activations": dict(
            num_bits=8, type="int", strategy="token", dynamic=True, symmetric=True,
        ),
    }
    groups = {"default": dict(scheme, targets=["Linear"])}
    if target:
        groups["ngram_embedding"] = dict(scheme, targets=[target])
    config = provider.CompressedTensorsConfig.from_config({
        "config_groups": groups, "format": "int-quantized",
    })
    if weight_only:
        # Exercise the resolved scheme API. Core's JSON parser separately
        # requires input activations for the int-quantized file format.
        for resolved in config.target_scheme_map.values():
            resolved["input_activations"] = None
    prefix = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
    explicit = ple.from_quant_config(config, prefix, "fp8_e4m3", split_ngram_parts=2)
    assert type(explicit) is ple.Qwen4ExpPLEFp8EmbeddingMethod
    if target == "re:.*shard_0$":
        with pytest.raises(ValueError, match="PLE shards"):
            ple.from_quant_config(config, prefix, split_ngram_parts=2)
        return
    method = ple.from_quant_config(config, prefix, split_ngram_parts=2)
    if target is None:
        assert type(method) is ple.Qwen4ExpPLEUnquantizedEmbeddingMethod
    else:
        assert type(method) is provider.Qwen4ExpPLEPerRowEmbeddingMethod
        assert method.storage_dtype is torch.int8
        config.ignore = [f"{prefix}.shard_1"]
        with pytest.raises(ValueError, match="PLE shards"):
            ple.from_quant_config(config, prefix, split_ngram_parts=2)


def test_linear_restores_mapped_layout_without_repacking(monkeypatch):
    kernel_cls = provider.TritonInt8ScaledMMLinearKernel
    kernel = kernel_cls.__new__(kernel_cls)
    weight = torch.empty((6, 4), dtype=torch.int8).t()
    layer = SimpleNamespace(
        weight=weight, weight_scale=torch.ones((6, 1)), logical_widths=[2, 4],
        scheme=SimpleNamespace(kernel=kernel),
    )
    def unexpected_repack(layer):
        raise AssertionError("IPC consumer repacked exported INT8 weights")

    monkeypatch.setattr(layer.scheme, "process_weights_after_loading", unexpected_repack,
                        raising=False)
    monkeypatch.setattr(provider, "is_weights_pre_processed", lambda: True)
    method = provider.Qwen4Int8LinearMethod(None)
    method.process_weights_after_loading(layer)
    assert layer.weight is weight
    layer.weight = weight.contiguous()
    with pytest.raises(ValueError, match="mapped Qwen4 INT8 linear tensor layout"):
        method.process_weights_after_loading(layer)


def _ipc_experts(tp, width):
    parallel = SimpleNamespace(
        tp_size=tp, tp_rank=tp - 1, dp_size=1, pcp_size=1, sp_size=1,
        use_ep=False, enable_eplb=False,
    )
    return SimpleNamespace(
        moe_parallel_config=parallel, moe_backend="aiter", in_dtype=torch.bfloat16,
        num_experts=512, num_local_experts=512, num_logical_experts=512,
        experts_per_token=10, hidden_dim=2560, intermediate_size_per_partition=width,
    )


@pytest.mark.parametrize(
    "arch,tp,width,expected",
    [
        ("gfx938", 2, 320, "triton"),
        ("gfx936", 2, 320, "triton"),
        ("gfx936", 4, 160, "asm"),
        ("gfx938", 4, 160, None),
        ("gfx936", 4, 320, None),
        ("gfx936", 2, 160, None),
        ("gfx936", 8, 80, None),
    ],
)
def test_qwen4_ipc_expert_profile(monkeypatch, arch, tp, width, expected):
    from hcu_vllm_das.moe import int8_experts

    monkeypatch.setattr(int8_experts, "_device_architecture", lambda: arch)
    moe = _ipc_experts(tp, width)
    calls = []

    def record(self, weights, inputs, config, name, *, vendor_solution):
        calls.append((config, vendor_solution))

    monkeypatch.setattr(provider.ChannelInt8IpcMoEMethod, "__init__", record)
    if expected is None:
        with pytest.raises(ValueError, match="Qwen4 Channel INT8"):
            provider.Qwen4Int8MoeMethod(None, None, moe, "experts")
        assert not calls
    else:
        provider.Qwen4Int8MoeMethod(None, None, moe, "experts")
        assert calls == [(moe, expected)]


@pytest.mark.parametrize(
    "field,value",
    [
        ("tp_rank", -1), ("tp_rank", 4), ("enable_eplb", True), ("use_ep", True),
        ("dp_size", 2), ("pcp_size", 2), ("sp_size", 2), ("num_local_experts", 256),
        ("num_experts", 514), ("moe_backend", "auto"), ("experts_per_token", 8),
    ],
)
def test_qwen4_tp4_ipc_rejects_unqualified_topology(monkeypatch, field, value):
    from hcu_vllm_das.moe import int8_experts

    monkeypatch.setattr(int8_experts, "_device_architecture", lambda: "gfx936")
    moe = _ipc_experts(4, 160)
    parallel = moe.moe_parallel_config
    setattr(parallel if hasattr(parallel, field) else moe, field, value)
    with pytest.raises(ValueError, match="Qwen4 Channel INT8"):
        provider.Qwen4Int8MoeMethod(None, None, moe, "experts")


@pytest.mark.parametrize("raw", [True, False])
def test_moe_restore_requires_raw_tensor_identity(monkeypatch, raw):
    w1, w2 = torch.ones(2, dtype=torch.int8), torch.zeros(2, dtype=torch.int8)
    layer = SimpleNamespace(
        w13_weight=w1, w2_weight=w2, w13_weight_scale=None,
        _expert_routing_tables=lambda: None,
    )
    post_load = []
    method = SimpleNamespace(
        int8_backend=None, moe=None, experts_cls=None, vendor_solution="triton",
        get_fused_moe_quant_config=lambda layer: "mapped-scales",
    )
    monkeypatch.setattr(
        channel_int8_ipc_moe, "convert_to_int8_moe_kernel_format",
        lambda **args: (w1 if raw else w1.clone(), w2),
    )
    monkeypatch.setattr(
        channel_int8_ipc_moe, "make_int8_moe_kernel",
        lambda **args: SimpleNamespace(
            fused_experts=SimpleNamespace(process_weights_after_loading=post_load.append),
        ),
    )
    process = provider.Qwen4Int8MoeMethod.process_weights_after_loading
    if raw:
        process(method, layer)
        assert (layer.w13_weight is w1 and layer.w2_weight is w2)
        assert post_load == [layer]
        assert method.moe_kernel.fused_experts.required_vendor_solution == "triton"
        assert method.moe_quant_config == "mapped-scales"
    else:
        with pytest.raises(ValueError, match="raw-weight layout"):
            process(method, layer)
        assert not post_load


@pytest.mark.parametrize("shape", [(5, 8), (5, 4, 8), (2, 3, 4, 8)])
def test_linear_preserves_hc_branch_shape_under_compile(shape):
    method = provider.Qwen4Int8LinearMethod(None)
    weight = torch.arange(48, dtype=torch.float32).reshape(8, 6) / 48
    bias = torch.arange(6, dtype=torch.float32)
    def matrix_only_kernel(layer, matrix, bias):
        assert matrix.ndim == 2
        return matrix @ weight + bias
    layer = SimpleNamespace(
        scheme=SimpleNamespace(apply_weights=matrix_only_kernel),
        logical_widths=[2, 4],
    )

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def project(inputs):
        return method.apply(layer, inputs, bias)

    for tokens in (shape[0], shape[0] + 2):
        inputs = torch.randn((tokens, *shape[1:]))
        torch.testing.assert_close(project(inputs), inputs @ weight + bias)


def test_disk_mtp_preserves_hc_axis_and_core_weight_handling(monkeypatch):
    from hcu_vllm_das.quantization.mtp_int8 import configure_hc_int8

    scheme = provider.CompressedTensorsW8A8Int8("channel", False, True)
    kernel = provider.TritonInt8ScaledMMLinearKernel
    scheme.kernel = kernel.__new__(kernel)
    method = provider.CompressedTensorsLinearMethod(object())
    layer = SimpleNamespace(quant_method=method, scheme=scheme, logical_widths=[6])
    configure_hc_int8(layer)
    wrapped = layer.quant_method
    assert wrapped.quantization_config is method.quantization_config
    assert (
        type(wrapped).process_weights_after_loading
        is type(method).process_weights_after_loading
    )
    assert wrapped.supports_pre_processed_weights == method.supports_pre_processed_weights

    weight = torch.randn(8, 6)

    def matrix_only(layer, x, bias=None):
        assert x.ndim == 2
        return x @ weight

    monkeypatch.setattr(scheme, "apply_weights", matrix_only)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def project(x):
        return wrapped.apply(layer, x)

    for rows in (1, 5, 9):
        x = torch.randn((rows, 8, 4)).transpose(1, 2)
        torch.testing.assert_close(project(x), x @ weight)


@pytest.mark.parametrize(
    "other", ["kernel", "scheme", "ipc", "static", "asymmetric", "tensor"]
)
def test_disk_mtp_preserves_other_providers(other):
    from hcu_vllm_das.quantization.mtp_int8 import configure_hc_int8

    strategy = "tensor" if other == "tensor" else "channel"
    scheme = provider.CompressedTensorsW8A8Int8(
        strategy, other == "static", other != "asymmetric"
    )
    kernel = provider.TritonInt8ScaledMMLinearKernel
    scheme.kernel = object() if other == "kernel" else kernel.__new__(kernel)
    method = (
        provider.Qwen4Int8LinearMethod(None)
        if other == "ipc"
        else provider.CompressedTensorsLinearMethod(None)
    )
    layer = SimpleNamespace(
        quant_method=method, scheme=None if other == "scheme" else scheme
    )
    configure_hc_int8(layer)
    assert layer.quant_method is method


@pytest.mark.parametrize("available", (False, True))
def test_required_vendor_int8_executes_or_fails_without_core_fallback(monkeypatch, available):
    from hcu_vllm_das.moe import fused_moe_aiter as aiter

    w1 = torch.empty((3, 4, 8), dtype=torch.int8)
    w2 = torch.empty((3, 8, 2), dtype=torch.int8)
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    weights = torch.ones((4, 2), dtype=torch.float32)
    config = SimpleNamespace(
        solution_type="triton", quant_type="int8_w8a8", config={"BLOCK_SIZE_M": 16},
        need_shuffle=False, need_shuffle_scale=False, dtype=torch.bfloat16,
    )
    looked_up = []

    def query(*args, **kwargs):
        looked_up.append(kwargs)
        return available, config if available else None

    def run(**kwargs):
        assert kwargs["moe_config"] is config
        assert kwargs["w1"] is w1 and kwargs["w2"] is w2
        return x

    def unexpected_fallback(**kwargs):
        raise AssertionError("This route must never run the Core fallback")

    monkeypatch.setattr(
        aiter, "_load_aiter_api", lambda: aiter._AiterApi("int8_w8a8", query, run),
    )
    monkeypatch.setattr(aiter, "_triton_fallback", unexpected_fallback)
    params = dict(
        hidden_states=x, w1=w1, w2=w2, topk_weights=weights, topk_ids=ids,
        moe_config=SimpleNamespace(num_experts=3),
        quant_config=SimpleNamespace(use_int8_w8a8=True),
        activation="silu", expert_map=None, output_dtype=torch.bfloat16,
        required_vendor_solution="triton",
    )
    if available:
        assert aiter.apply_aiter_int8_moe(**params) is x
    else:
        with pytest.raises(RuntimeError, match="no compatible raw W8A8 config"):
            aiter.apply_aiter_int8_moe(**params)
    assert looked_up[0]["spec_sol_type"] == "triton"
    assert looked_up[0]["use_shuffle"] == 0
