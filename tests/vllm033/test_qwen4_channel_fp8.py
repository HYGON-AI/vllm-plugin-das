# SPDX-License-Identifier: Apache-2.0
"""Qwen4 AITER admission and IPC tensor ownership."""

from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import qwen4_channel_fp8 as provider


@pytest.mark.parametrize(
    ("family", "intermediate", "requested", "quant_format", "admitted"),
    [
        ("qwen4_exp", 640, provider.QUANTIZATION, "float-quantized", True),
        ("qwen4_exp_mtp", 640, provider.QUANTIZATION, "float-quantized", True),
        ("qwen4_exp", 640, None, "float-quantized", False),
        ("qwen4_exp", 640, provider.QUANTIZATION, "int-quantized", False),
        ("qwen4_exp", 960, provider.QUANTIZATION, "float-quantized", False),
        ("qwen3_next", 640, provider.QUANTIZATION, "float-quantized", False),
    ],
)
def test_checkpoint_admission(family, intermediate, requested, quant_format, admitted):
    text = SimpleNamespace(
        hidden_size=2560, moe_intermediate_size=intermediate,
        num_experts=512, num_experts_per_tok=10,
    )
    config = SimpleNamespace(model_type=family, get_text_config=lambda: text)
    selected = provider.Qwen4ChannelFp8Config.override_quantization_method(
        {"quant_method": "compressed-tensors", "format": quant_format},
        requested,
        hf_config=config,
    )
    assert selected == (provider.QUANTIZATION if admitted else None)


@pytest.mark.parametrize(
    ("tp", "local", "backend", "ep", "admitted"),
    [
        (2, 320, "aiter", False, True), (4, 160, "aiter", False, True),
        (2, 160, "aiter", False, False), (4, 320, "aiter", False, False),
        (1, 640, "aiter", False, False), (8, 80, "aiter", False, False),
        (2, 320, "triton", False, False), (4, 160, "triton", False, False),
        (4, 160, "aiter", True, False),
    ],
)
def test_topology_admission(tp, local, backend, ep, admitted):
    moe = SimpleNamespace(
        moe_backend=backend, in_dtype=torch.bfloat16,
        activation=provider.MoEActivation.SILU, is_act_and_mul=True,
        has_bias=False, is_lora_enabled=False, num_logical_experts=512,
        num_experts=512, num_local_experts=512, aiter_fmoe_shared_expert_enabled=False,
        apply_router_weight_on_input=False, experts_per_token=10,
        hidden_dim=2560, hidden_dim_unpadded=2560, intermediate_size_per_partition=local,
        intermediate_size_per_partition_unpadded=local, intermediate_pad=None,
        tp_shard_with_padding=False, swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None,
        activation_situ_beta=None, activation_situ_linear_beta=None,
        moe_parallel_config=SimpleNamespace(
            tp_size=tp, tp_rank=0, dp_size=1, pcp_size=1, sp_size=1,
            use_ep=ep, enable_eplb=False,
        ),
    )
    if admitted:
        provider._validate_moe(moe)
    else:
        with pytest.raises(ValueError, match="requires AITER TP2"):
            provider._validate_moe(moe)


@pytest.mark.parametrize("local", [320, 160])
@pytest.mark.parametrize(("weight_shuffle", "scale_shuffle"), [(True, False), (False, True)])
def test_vendor_packed_layout_is_rejected(monkeypatch, local, weight_shuffle, scale_shuffle):
    def resolve(problem, *, use_shuffle, solution_type):
        assert (problem.n1, problem.n2, problem.k, problem.topk) == (2 * local, 2560, 2560, 10)
        assert use_shuffle is False
        assert solution_type is None
        return SimpleNamespace(vendor_config=SimpleNamespace(
            need_shuffle=weight_shuffle, need_shuffle_scale=scale_shuffle,
        ))

    monkeypatch.setattr(provider.aiter_fp8, "shared_config", resolve)
    with pytest.raises(ValueError, match="canonical"):
        provider._resolve(17, local)


def test_rebind_uses_current_registered_tensor_storage(monkeypatch):
    def build_kernel(*args, **kwargs):
        return SimpleNamespace(fused_experts=SimpleNamespace())

    def tensor_set():
        return (
            torch.zeros((1, 2, 4), dtype=torch.float8_e4m3fn),
            torch.zeros((1, 4, 1), dtype=torch.float8_e4m3fn),
            torch.ones((1, 2, 1)),
            torch.ones((1, 4, 1)),
        )

    api = provider.aiter_fp8
    problem = api.Problem(1, 1, 2, 4, 4, 1, torch.bfloat16)
    vendor = SimpleNamespace(
        need_shuffle=False, need_shuffle_scale=False,
        quant_type="fp8_w8a8", solution_type="triton", config={"BLOCK_SIZE_M": 16},
    )
    resolved = api.ResolvedConfig(
        problem, vendor, "vendor_query", api._layout_key(problem, vendor),
        api._definition_key(vendor),
    )
    monkeypatch.setattr(provider, "_is_gfx938", lambda: True)
    monkeypatch.setattr(provider, "_resolve", lambda tokens, local: resolved)
    monkeypatch.setattr(provider, "make_fp8_moe_kernel", build_kernel)
    method = SimpleNamespace(
        moe=SimpleNamespace(intermediate_size_per_partition=1),
        experts_cls=None, fp8_backend=None,
        get_fused_moe_quant_config=lambda layer: None,
    )
    bind = provider.Qwen4ChannelFp8Method.process_weights_after_loading
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    producer = tensor_set()
    layer = SimpleNamespace(
        **dict(zip(names, producer)), apply_router_weight_on_input=False, expert_map=None,
        _expert_routing_tables=lambda: None,
    )
    for tensor, flag, value in (
        (producer[0], "is_shuffled", True), (producer[1], "weight_layout", "packed"),
        (producer[2], "weight_layout", "packed"), (producer[3], "is_shuffled", True),
    ):
        with monkeypatch.context() as check:
            check.setattr(tensor, flag, value, raising=False)
            with pytest.raises(ValueError, match="canonical"):
                bind(method, layer)
    bind(method, layer)
    assert method.moe_kernel.fused_experts.prepared.is_current(producer)

    assert provider.Qwen4ChannelFp8Method.supports_pre_processed_weights
    consumer = tensor_set()
    old_kernel = method.moe_kernel
    for name, tensor in zip(names, consumer):
        setattr(layer, name, tensor)
    bind(method, layer)
    assert method.moe_kernel is not old_kernel
    assert method.moe_kernel.fused_experts.prepared.is_current(consumer)
    assert all(getattr(layer, name) is tensor for name, tensor in zip(names, consumer))
    with pytest.raises(ValueError, match="weights changed"):
        method.moe_kernel.fused_experts.prepared.validate_bindings(producer)


def test_bf16_vendor_default_preserves_unpadded_weights(monkeypatch):
    from aiter import moe as vendor

    config = vendor.AiterMoeConfig(
        quant_type=vendor.MoeQuantType.W16A16,
        solution_type=vendor.MoeSolutionType.TRITON,
        config={},
        need_shuffle=False,
        need_shuffle_scale=False,
        dtype=torch.bfloat16,
    )

    widths = []

    def get_config(m, e, n1, n2, k, topk, block, dtype, quant, **options):
        widths.append(n1)
        assert (m, e, n2, k, topk, block) == (17, 512, 2560, 2560, 10, 0)
        assert dtype == torch.bfloat16
        assert quant == vendor.MoeQuantType.W16A16
        assert options == {
            "activation": "silu", "gated": True, "use_shuffle": 0,
            "spec_sol_type": vendor.MoeSolutionType.TRITON,
        }
        return True, config

    monkeypatch.setattr(vendor, "get_aiter_moe_config", get_config)
    shared = provider._shared_bf16(17, 320)
    tp4 = provider._shared_bf16(17, 160)
    tp8 = provider._shared_bf16(17, 80)
    assert tp8 is not shared and tp8 is not tp4
    assert provider._shared_bf16(17, 80) is tp8
    assert tp4 is not shared
    assert provider._shared_bf16(17, 160) is tp4
    assert provider._shared_bf16(17, 320) is shared
    assert widths == [640, 320, 160]
    assert shared.config == config.config
    config.need_shuffle = True
    assert not shared.need_shuffle
    with pytest.raises(ValueError, match="no canonical BF16 config"):
        provider._query_bf16(get_config, 17, 320)


@pytest.mark.parametrize("local", [320, 160, 80])
def test_bf16_binds_only_matching_local_shards(monkeypatch, local):
    monkeypatch.setattr(provider, "_is_gfx938", lambda: True)
    queries = []

    def select(tokens, width):
        queries.append((tokens, width))
        return SimpleNamespace(solution_type="triton")

    monkeypatch.setattr(provider, "_shared_bf16", select)
    method = SimpleNamespace(
        moe=SimpleNamespace(intermediate_size_per_partition=local),
        _init_moe_kernel=lambda layer: None,
    )
    with torch.device("meta"):
        layer = SimpleNamespace(
            apply_router_weight_on_input=False, expert_map=None,
            w13_weight=torch.empty(512, 2 * local, 2560, dtype=torch.bfloat16),
            w2_weight=torch.empty(512, 2560, local, dtype=torch.bfloat16),
        )
    bind = provider.Qwen4MtpBf16Method.process_weights_after_loading
    bind(method, layer)
    assert queries == [(1, local)]
    for weight, key, value in ((layer.w13_weight, "is_shuffled", True),
                               (layer.w2_weight, "weight_layout", "packed")):
        with monkeypatch.context() as check:
            check.setattr(weight, key, value, raising=False)
            with pytest.raises(ValueError, match="canonical BF16"):
                bind(method, layer)
    method.moe.intermediate_size_per_partition = 160 if local == 320 else 320
    with pytest.raises(ValueError, match="canonical BF16"):
        bind(method, layer)


@pytest.mark.parametrize("phase", ["producer", "consumer", "ordinary"])
def test_bf16_ple_uses_core_ipc_allocation_mode(monkeypatch, phase):
    layer = provider.Qwen4ExpPLEPinnedHostEmbedding.__new__(
        provider.Qwen4ExpPLEPinnedHostEmbedding
    )
    torch.nn.Module.__init__(layer)
    observed = []

    def allocate(rows, width, dtype):
        observed.append((layer._host_weight_producer, layer._host_weight_consumer))
        return torch.empty((rows, width), dtype=dtype, device="meta")

    layer.allocate_embedding_weight = allocate
    monkeypatch.setattr(provider, "is_exporting_host_weights", lambda: phase == "producer")
    monkeypatch.setattr(
        provider, "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(load_config=SimpleNamespace(
            load_format="ipc_cache" if phase == "consumer" else "safetensors",
        )),
    )
    monkeypatch.setattr(
        torch, "get_default_device",
        lambda: torch.device("meta" if phase == "consumer" else "cpu"),
    )
    method = provider.Qwen4Bf16PleMethod()
    method.create_weights(layer, 4, [3], 4, 3, torch.bfloat16)
    assert observed == [(phase == "producer", phase == "consumer")]
    assert tuple(layer.weight.shape) == (3, 4)
    owner = object()
    if phase == "producer":
        monkeypatch.setattr(provider, "is_weights_pre_processed", lambda: False)
        monkeypatch.setattr(provider, "get_host_weight_handle", lambda weight: owner)
    elif phase == "consumer":
        layer.weight = torch.nn.Parameter(torch.ones(3, 4), requires_grad=False)
        layer.weight.is_pinned = lambda: True
        monkeypatch.setattr(provider, "is_weights_pre_processed", lambda: True)
        monkeypatch.setattr(provider, "get_accelerator_view_from_cpu_tensor", lambda weight: owner)

    method.process_weights_after_loading(layer)
    assert getattr(layer, "_uva_weight", None) is (owner if phase == "consumer" else None)


@pytest.mark.parametrize("quantized_shard", [False, True])
def test_bf16_ple_hook_only_selects_unquantized_tables(monkeypatch, quantized_shard):
    config = provider.Qwen4ChannelFp8Config.__new__(provider.Qwen4ChannelFp8Config)
    monkeypatch.setattr(
        provider, "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(split_ngram_parts=2),
        )),
    )
    monkeypatch.setattr(
        config, "get_scheme_dict",
        lambda layer, name: {"weights": object()}
        if quantized_shard and name.endswith(".shard_1") else None,
    )
    method = config.get_embedding_method(
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        provider.Qwen4ExpPLEEmbeddingMethod,
    )
    if quantized_shard:
        assert method is None
    else:
        assert isinstance(method, provider.Qwen4Bf16PleMethod)


def _bf16_config():
    return SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(
            quantization=None, dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                model_type="qwen4_exp_text", num_hidden_layers=48, hidden_size=2560,
                moe_intermediate_size=640, shared_expert_intermediate_size=640,
                num_experts=512, num_experts_per_tok=10,
            ),
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=False, enable_eplb=False,
        ),
        kernel_config=SimpleNamespace(moe_backend="aiter"),
    )


_PLE_PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"


@pytest.fixture
def bf16_ple_runtime(monkeypatch):
    from hcu_vllm_das.qwen4 import ple

    config = _bf16_config()
    config.engram_config = SimpleNamespace(cpu_offload=False)
    config.load_config = SimpleNamespace(load_format="safetensors")
    monkeypatch.setattr(ple, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(provider, "_is_gfx938", lambda: True)
    monkeypatch.setattr(provider, "optional_custom_ops_allowed", lambda: True)
    return config


def test_tp8_bf16_device_ple_ipc(monkeypatch, bf16_ple_runtime):
    from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support
    from vllm.model_executor.utils import weights_already_processed
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEDeviceEmbedding

    from hcu_vllm_das.qwen4 import ple
    from hcu_vllm_das.strict_preload.host_weights import export_host_weights
    from hcu_vllm_das.strict_preload.model import quant_layout

    def make_layer(device):
        layer = object.__new__(Qwen4ExpPLEDeviceEmbedding)
        torch.nn.Module.__init__(layer)
        layer.allocate_embedding_weight = lambda rows, width, dtype: torch.empty(
            (rows, width), dtype=dtype, device=device,
        )
        layer.quant_method = method = ple.from_quant_config(None, _PLE_PREFIX)
        assert type(method) is provider.Qwen4Bf16PleMethod
        method.create_weights(layer, 4, [3], 4, 3, torch.bfloat16)
        check_ipc_quant_support(layer)
        return layer

    with export_host_weights():
        producer = make_layer("cpu")
        producer.weight.detach().copy_(torch.arange(12).view(3, 4))
        producer.quant_method.process_weights_after_loading(producer)
    check_ipc_quant_support(producer)
    bf16_ple_runtime.load_config.load_format = "ipc_cache"
    with monkeypatch.context() as mp:
        mp.setattr(torch, "get_default_device", lambda: torch.device("meta"))
        consumer = make_layer("meta")
    assert consumer.weight.is_meta
    assert quant_layout(consumer) == quant_layout(producer)
    assert set(quant_layout(producer)) == {"weight"}
    consumer.weight = producer.weight
    with weights_already_processed():
        consumer.quant_method.process_weights_after_loading(consumer)
    assert consumer.weight is producer.weight
    assert torch.equal(consumer.weight, torch.arange(12, dtype=torch.bfloat16).view(3, 4))
    assert not hasattr(consumer, "_uva_weight")


@pytest.mark.parametrize("change", [
    "disk", "ipc_non_meta", "disk_meta", "pinned", "unset", "tp4", "prefix", "fp8", "int8",
    "lora", "pcp2",
])
def test_tp8_bf16_device_ple_boundaries(monkeypatch, bf16_ple_runtime, change):
    from contextlib import nullcontext

    from vllm.model_executor.model_loader.weight_cache.protocol import (
        UnsupportedQuantForIPCError, check_ipc_quant_support,
    )

    from hcu_vllm_das.qwen4 import ple
    from hcu_vllm_das.strict_preload.host_weights import export_host_weights

    config = bf16_ple_runtime
    if change == "ipc_non_meta":
        config.load_config.load_format = "ipc_cache"
    elif change == "disk_meta":
        monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("meta"))
    elif change in ("pinned", "unset"):
        config.engram_config.cpu_offload = True if change == "pinned" else None
    elif change == "tp4":
        config.parallel_config.tensor_parallel_size = 4
    elif change == "lora":
        config.lora_config = object()
    elif change == "pcp2":
        config.parallel_config.prefill_context_parallel_size = 2
    prefix = "model.ngram_embedding" if change == "prefix" else _PLE_PREFIX
    dtype = {"fp8": "fp8_e4m3", "int8": "int8"}.get(change)
    ordinary = change in ("disk", "ipc_non_meta", "disk_meta")
    with nullcontext() if ordinary else export_host_weights():
        method = ple.from_quant_config(None, prefix, dtype)
    if change == "fp8":
        assert type(method) is ple.Qwen4ExpPLEFp8EmbeddingMethod
    elif change == "int8":
        assert type(method) is ple.Qwen4ExpPLEPerRowEmbeddingMethod
        assert method.storage_dtype is torch.int8
    else:
        assert type(method) is ple.Qwen4ExpPLEUnquantizedEmbeddingMethod
        layer = torch.nn.Module()
        layer.quant_method = method
        with pytest.raises(UnsupportedQuantForIPCError):
            check_ipc_quant_support(layer)


@pytest.mark.parametrize("change", [
    "tp4", "ep", "dp", "other_model", "quantized", "auto", "fp16", "width", "arch", "off",
    "missing_shared_width", "lora", "pcp2",
])
def test_bf16_other_profiles_keep_core_config(monkeypatch, change):
    config = _bf16_config()
    monkeypatch.setattr(provider, "_is_gfx938", lambda: change != "arch")
    monkeypatch.setattr(provider, "optional_custom_ops_allowed", lambda: change != "off")
    if change == "tp4":
        config.parallel_config.tensor_parallel_size = 4
    elif change == "ep":
        config.parallel_config.enable_expert_parallel = True
    elif change == "dp":
        config.parallel_config.data_parallel_size = 2
    elif change == "lora":
        config.lora_config = object()
    elif change == "pcp2":
        config.parallel_config.prefill_context_parallel_size = 2
    elif change == "other_model":
        config.model_config.hf_text_config.model_type = "qwen3_next"
    elif change == "quantized":
        config.quant_config = object()
    elif change == "auto":
        config.kernel_config.moe_backend = "auto"
    elif change == "fp16":
        config.model_config.dtype = torch.float16
    elif change == "width":
        config.model_config.hf_text_config.moe_intermediate_size = 1280
    elif change == "missing_shared_width":
        del config.model_config.hf_text_config.shared_expert_intermediate_size
    assert provider.local_bf16_config(config) is config


def _core_moe(tp, *, lora=False):
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )

    parallel = FusedMoEParallelConfig(
        tp_size=tp, pcp_size=1, dp_size=1, ep_size=1, sp_size=1,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, use_ep=False,
        all2all_backend="allgather_reducescatter", enable_eplb=False,
    )
    return FusedMoEConfig(
        num_experts=512, experts_per_token=10, hidden_dim=2560, intermediate_size=640,
        num_local_experts=512, num_logical_experts=512, in_dtype=torch.bfloat16,
        activation=provider.MoEActivation.SILU, device="cpu",
        routing_method=RoutingMethodType.RenormalizeNaive,
        moe_parallel_config=parallel, moe_backend="aiter", is_lora_enabled=lora,
    )


def test_tp8_lora_builds_core_triton_experts(monkeypatch):
    from vllm.config import LoRAConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager

    monkeypatch.setattr(provider, "_is_gfx938", lambda: True)
    monkeypatch.setattr(provider, "optional_custom_ops_allowed", lambda: True)
    config = _bf16_config()
    config.lora_config = LoRAConfig()
    local = provider.local_bf16_config(config)
    moe = _core_moe(8, lora=local.lora_config is not None)
    assert moe.intermediate_size_per_partition == 80
    manager = ExpertMapManager(
        max_num_batched_tokens=1, top_k=moe.experts_per_token, global_num_experts=moe.num_experts,
        num_redundant_experts=0, num_expert_group=None, moe_parallel_config=moe.moe_parallel_config,
        placement_strategy="linear", enable_eplb=False,
    )
    with set_current_vllm_config(VllmConfig()), torch.device("meta"):
        layer = provider.RoutedExperts(
            layer_name="model.layers.0.mlp.experts", params_dtype=torch.bfloat16,
            moe_config=moe, quant_config=local.quant_config, expert_map_manager=manager,
        )
    assert local is config and local.quant_config is None
    # Core may dispatch to the Adapter's registered unquantized subclass.
    assert isinstance(layer.quant_method, provider.UnquantizedFusedMoEMethod)
    assert not isinstance(layer.quant_method, provider.Qwen4MtpBf16Method)
    assert layer.quant_method.unquantized_backend == provider.UnquantizedMoeBackend.TRITON


@pytest.mark.parametrize(
    "tp,channel_fp8", [(2, False), (2, True), (4, False), (4, True), (8, False)],
)
def test_core_constructs_plugin_expert_kernel(monkeypatch, channel_fp8, tp):
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        make_unquantized_moe_kernel,
    )

    moe = _core_moe(tp)
    if tp == 8:
        assert moe.intermediate_size_per_partition == 80
        monkeypatch.setattr(provider, "_is_gfx938", lambda: True)
        monkeypatch.setattr(provider, "optional_custom_ops_allowed", lambda: True)
        from vllm.config import VllmConfig, set_current_vllm_config

        config = _bf16_config()
        layer = object.__new__(provider.RoutedExperts)
        torch.nn.Module.__init__(layer)
        layer.moe_config = moe
        for kind, prefix in (("qwen4_exp_text", "model.layers.0.mlp.experts"),
                             ("qwen4_exp_mtp", "mtp.layers.48.mlp.experts")):
            config.model_config.hf_text_config.model_type = kind
            local = provider.local_bf16_config(config)
            assert local is not config and config.quant_config is None
            with set_current_vllm_config(VllmConfig()):
                method = layer._get_quant_method(prefix, local.quant_config, moe)
            assert type(method) is provider.Qwen4MtpBf16Method
            assert method.supports_pre_processed_weights
            assert method.experts_cls is provider.Qwen4MtpBf16Experts
        with pytest.raises(ValueError, match="requires AITER TP2"):
            provider._validate_moe(moe)
    else:
        provider._validate_moe(moe)
    for key, value in (("tp_shard_with_padding", True), ("swiglu_limit", 10.0),
                       ("apply_router_weight_on_input", True), ("activation_situ_beta", 1.0),
                       ("activation_situ_linear_beta", 0.5), ("num_local_experts", 256),
                       ("aiter_fmoe_shared_expert_enabled", True)):
        with monkeypatch.context() as check:
            check.setattr(moe, key, value)
            if tp == 8:
                with pytest.raises(ValueError, match="unpadded TP8"):
                    local.quant_config.get_quant_method(layer, prefix)
            else:
                with pytest.raises(ValueError, match="requires AITER TP2"):
                    provider._validate_moe(moe)
    if channel_fp8:
        experts = provider.Qwen4ChannelFp8Experts
        scales = FusedMoEQuantConfig.make(
            quant_dtype=torch.float8_e4m3fn,
            per_act_token_quant=True,
            per_out_ch_quant=True,
        )
        kernel = provider.make_fp8_moe_kernel(
            scales, moe, experts, provider.Fp8MoeBackend.AITER
        )
    else:
        experts = provider.Qwen4MtpBf16Experts
        kernel = make_unquantized_moe_kernel(
            FusedMoEQuantConfig.make(), moe, provider.UnquantizedMoeBackend.AITER, experts
        )
    assert type(kernel.fused_experts) is experts
    assert experts.apply is provider.Qwen4AiterExpertsMixin.apply


@pytest.mark.parametrize("family", ["qwen3", "qwen4"])
def test_ct_channel_linear_ipc_round_trip(monkeypatch, family):
    from compressed_tensors.quantization import QuantizationArgs
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors as ct,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8,
    )
    from vllm.model_executor.model_loader.weight_cache.protocol import check_ipc_quant_support
    from vllm.model_executor.utils import weights_already_processed
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonFP8ScaledMMLinearKernel,
    )
    from hcu_vllm_das.quantization.qwen3_channel_fp8 import Qwen3ChannelFp8Config

    cls = Qwen3ChannelFp8Config if family == "qwen3" else provider.Qwen4ChannelFp8Config
    config = object.__new__(cls)
    config.transform_config = None
    config.packed_modules_mapping = {}
    scheme_dict = {
        "format": "float-quantized",
        "weights": QuantizationArgs(num_bits=8, type="float", strategy="channel"),
        "input_activations": QuantizationArgs(
            num_bits=8, type="float", strategy="token", dynamic=True
        ),
    }
    monkeypatch.setattr(config, "get_scheme_dict", lambda *args: scheme_dict)
    monkeypatch.setattr(ct, "get_linear_transform_schemes", lambda *args: ({}, {}))
    prefix = "model.layers.0.self_attn.qkv_proj"
    calls = []

    def make_layer():
        layer = object.__new__(ReplicatedLinear)
        torch.nn.Module.__init__(layer)
        scheme = object.__new__(CompressedTensorsW8A8Fp8)
        scheme.strategy = scheme_dict["weights"].strategy
        scheme.is_static_input_scheme = False
        kernel = object.__new__(TritonFP8ScaledMMLinearKernel)
        kernel.config = SimpleNamespace(weight_shape=(12, 8))
        kernel.fp8_dtype = torch.float8_e4m3fn
        kernel.process_weights_after_loading = lambda layer: calls.append(layer)
        scheme.fp8_linear = kernel
        monkeypatch.setattr(config, "get_scheme", lambda **kw: scheme)
        layer.quant_method = config.get_quant_method(layer, prefix)
        check_ipc_quant_support(layer)
        return layer

    producer = make_layer()
    producer.weight = torch.nn.Parameter(
        torch.zeros(12, 8, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    producer.weight_scale = torch.nn.Parameter(torch.ones(12, 1), requires_grad=False)
    producer.quant_method.process_weights_after_loading(producer)
    assert producer.weight.shape == (8, 12)
    consumer = make_layer()
    consumer.weight = producer.weight
    consumer.weight_scale = producer.weight_scale
    with weights_already_processed():
        consumer.quant_method.process_weights_after_loading(consumer)
        assert consumer.weight is producer.weight
        assert consumer.weight_scale is producer.weight_scale
        assert consumer.processed_weight_dims == (0, 1)
        assert consumer.input_scale is None
        assert calls == [producer]
        consumer.weight = torch.nn.Parameter(producer.weight.contiguous(), requires_grad=False)
        with pytest.raises(ValueError, match="linear tensor layout"):
            consumer.quant_method.process_weights_after_loading(consumer)

    scheme_dict["input_activations"].dynamic = False
    if family == "qwen3":
        with pytest.raises(ValueError, match="dynamic token"):
            config.get_quant_method(consumer, prefix)
    else:
        method = config.get_quant_method(consumer, prefix)
        assert type(method) is ct.CompressedTensorsLinearMethod
        assert not method.supports_pre_processed_weights


@pytest.mark.parametrize("family", ["fp8", "int8"])
def test_qwen4_non_qsa_kv_restore(family):
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.utils import weights_already_processed
    from hcu_vllm_das.quantization.qwen4_channel_int8 import Qwen4ChannelInt8Config

    cls = provider.Qwen4ChannelFp8Config if family == "fp8" else Qwen4ChannelInt8Config
    config = object.__new__(cls)
    config.kv_cache_scheme = None

    def build(device):
        layer = object.__new__(Attention)
        torch.nn.Module.__init__(layer)
        layer.quant_method = config.get_quant_method(layer, "model.layers.0.self_attn.attn")
        layer._k_scale_cpu = torch.zeros(())
        layer._v_scale_cpu = torch.zeros(())
        with torch.device(device):
            layer.quant_method.create_weights(layer)
        return layer

    producer = build("cpu")
    producer.quant_method.process_weights_after_loading(producer)
    consumer = build("meta")
    assert consumer.k_scale.is_meta
    for name, value in producer.named_buffers():
        consumer.register_buffer(name, value)
    with weights_already_processed():
        consumer.quant_method.process_weights_after_loading(consumer)
    for key in ("_k_scale", "_v_scale", "_q_scale"):
        assert getattr(consumer, key) is getattr(producer, key)
        assert getattr(consumer, key + "_float") == 1.0
    assert consumer._k_scale_cpu.item() == consumer._v_scale_cpu.item() == 1.0
    assert not list(consumer.parameters())

    # Calibrated scales keep Core's normal disk path but do not advertise
    # support for the uncalibrated scalar IPC contract.
    config.kv_cache_scheme = dict(type="float", num_bits=8, strategy="tensor", symmetric=True)
    calibrated = build("cpu")
    assert not calibrated.quant_method.supports_pre_processed_weights
    calibrated.quant_method.process_weights_after_loading(calibrated)
    assert calibrated._k_scale_float == 1.0
