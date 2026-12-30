# SPDX-License-Identifier: Apache-2.0
"""GLM packed expert admission and the unsharded CT loader contract."""
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from hcu_vllm_das.quantization import glm53_channel_int4 as owner


def checkpoint():
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "packed": {
                "targets": [r"re:.*\.layers\.3\.mlp\.experts\.\d+\.(?:gate|down|up)_proj$"],
                "weights": dict(type="int", num_bits=4, symmetric=True,
                                strategy="channel", group_size=-1, dynamic=False),
                "input_activations": dict(type="int", num_bits=8, symmetric=True,
                                          strategy="token", dynamic=True),
            },
            "other": {
                "targets": ["Linear"],
                "weights": dict(type="int", num_bits=8, strategy="channel"),
                "input_activations": dict(type="int", num_bits=8, strategy="token", dynamic=True),
                "format": "int-quantized",
            },
        },
    }


def profile(flash):
    text = NS(model_type="glm5_next_text" if flash else "glm_moe_dsa",
              hidden_size=4096 if flash else 6144,
              num_hidden_layers=45 if flash else 78,
              n_routed_experts=288 if flash else 256,
              moe_intermediate_size=2048, num_experts_per_tok=8, hidden_act="silu")
    return NS(model_type="glm5_next", text_config=text) if flash else text


@pytest.mark.parametrize("flash", [False, True])
def test_explicit_only(flash):
    hf = profile(flash)
    q = checkpoint()
    select = owner.Glm53PackedConfig.override_quantization_method
    assert select(q, None, hf_config=hf) is None
    assert select(q, "compressed-tensors", hf_config=hf) is None
    assert select(q, owner.QUANTIZATION, hf_config=hf) == owner.QUANTIZATION
    with pytest.raises(ValueError):
        select(q, owner.QUANTIZATION, hf_config=NS(model_type="deepseek_v32"))
    with pytest.raises(ValueError):
        select(dict(q, format="float-quantized"), owner.QUANTIZATION, hf_config=hf)
    getattr(hf, "text_config", hf).num_experts_per_tok = 4
    with pytest.raises(ValueError):
        select(q, owner.QUANTIZATION, hf_config=hf)


def setup(monkeypatch, flash=False):
    hf = profile(flash)
    text = getattr(hf, "text_config", hf)
    cfg = NS(model_config=NS(hf_config=hf), parallel_config=NS(pipeline_parallel_size=1),
             speculative_config=None, offload_config=None, load_config=NS(load_format="auto"))
    p = NS(tp_size=8, use_ep=False, dp_size=1, sp_size=1, pcp_size=1, enable_eplb=False)
    e = text.n_routed_experts
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = NS(moe_parallel_config=p, hidden_dim=text.hidden_size,
                          num_logical_experts=e, num_local_experts=e, experts_per_token=8,
                          intermediate_size_per_partition=256, in_dtype=torch.bfloat16,
                          activation=MoEActivation.SILU, moe_backend="aiter",
                          is_lora_enabled=False, has_bias=False, tp_size=8)
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.ckpt_up_proj_name = "up_proj"
    monkeypatch.setattr(owner, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx936")
    monkeypatch.setattr(owner, "current_platform", NS(device_name="hcu"))
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    return cfg, layer


PREFIX = "model.layers.3.mlp.experts"


def test_flash_nested_text_worker_keeps_outer_admission(monkeypatch):
    cfg, layer = setup(monkeypatch, flash=True)
    inner = cfg.model_config.hf_config.text_config
    inner.architectures = ["Glm5NextForCausalLM"]
    cfg.model_config.hf_config = inner
    provider = owner.Glm53PackedConfig
    # Core creates a nested VllmConfig only after the outer model is admitted.
    with pytest.raises(ValueError, match="text configuration"):
        provider.override_quantization_method(checkpoint(), owner.QUANTIZATION, hf_config=inner)
    config = provider.from_config(checkpoint())
    method = config.get_quant_method(layer, "language_model." + PREFIX)
    assert isinstance(method, owner.Glm53PackedMethod)
    inner.architectures = ["OtherForCausalLM"]
    with pytest.raises(ValueError, match="text configuration"):
        config.get_quant_method(layer, "language_model." + PREFIX)


@pytest.mark.parametrize("flash", [True, False])
def test_real_ct_target_resolution(monkeypatch, flash):
    _, layer = setup(monkeypatch, flash)
    config = owner.Glm53PackedConfig.from_config(checkpoint())
    method = config.get_quant_method(layer, PREFIX)
    assert isinstance(method, owner.Glm53PackedMethod)
    config.ignore.append(PREFIX + ".1.gate_proj")
    with pytest.raises(ValueError, match="uniform"):
        config.get_quant_method(layer, PREFIX)


@pytest.mark.parametrize("case", ["ep", "tp", "pp", "mtp", "arch", "master", "w4a16",
                                  "layout", "ipc", "auto", "bias", "offload", "partial"])
def test_reject_unsupported(monkeypatch, case):
    cfg, layer = setup(monkeypatch)
    moe = layer.moe_config
    q = checkpoint()
    if case == "ep":
        moe.moe_parallel_config.use_ep = True
    if case == "tp":
        moe.moe_parallel_config.tp_size = 4
    if case == "pp":
        cfg.parallel_config.pipeline_parallel_size = 2
    if case == "mtp":
        cfg.speculative_config = NS()
    if case == "arch":
        monkeypatch.setattr(owner, "_device_architecture", lambda: "gfx938")
    if case == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    if case == "w4a16":
        q["config_groups"]["packed"]["input_activations"] = None
    if case == "layout":
        moe.intermediate_size_per_partition = 512
    if case == "ipc":
        cfg.load_config.load_format = "ipc_cache"
    if case == "auto":
        moe.moe_backend = "auto"
    if case == "bias":
        moe.has_bias = True
    if case == "offload":
        cfg.offload_config = NS(uva=NS(cpu_offload_gb=1), prefetch=NS(offload_group_size=0))
    if case == "partial":
        moe.num_local_experts -= 1
    with pytest.raises(ValueError, match="GLM"):
        owner.Glm53PackedConfig.from_config(q).get_quant_method(layer, PREFIX)


def test_loader_requires_every_projection_and_full_tp_source(monkeypatch):
    _, layer = setup(monkeypatch)
    method = owner.Glm53PackedMethod(layer.moe_config)
    local_experts = layer.moe_config.num_local_experts
    for stem in ("w13", "w2"):
        for kind in ("packed", "scale", "shape"):
            setattr(layer, f"{stem}_weight_{kind}", torch.empty(local_experts))
    param = layer.w2_weight_packed
    success = False

    def load(*args, return_success=False):
        assert return_success
        return success

    wrapped = method._track(load, "w2_weight_packed")
    good = torch.empty(6144, 256, dtype=torch.int32, device="meta")
    for wrong in [good[:, :32], good.to(torch.uint8)]:
        with pytest.raises(ValueError):
            wrapped(None, wrong, "w2_weight_packed", "w2", 0)
    assert wrapped(param, good, "w2_weight_packed", "w2", 0, return_success=True) is False
    with pytest.raises(ValueError, match="incomplete"):
        method.process_weights_after_loading(layer)
    success = True
    assert wrapped(param, good, "w2_weight_packed", "w2", 0) is None
    # Duplicate writes do not cover another expert or a previous attempt.
    wrapped(param, good, "w2_weight_packed", "w2", 0)
    count = 9 * local_experts
    for absent in (count - 1, count):
        with pytest.raises(ValueError, match=f"{absent} missing"):
            method.process_weights_after_loading(layer)


@pytest.mark.parametrize("rank", range(8))
def test_w4a8_rejects_late_checkpoint_writes(monkeypatch, rank):
    import vllm.config as config
    from hcu_vllm_das.models.hy_v4_flash import aiter_w4a8_moe as aiter, w4a8

    cfg, layer = setup(monkeypatch, flash=True)
    cfg.compilation_config = NS(cudagraph_mode=owner.CUDAGraphMode.NONE)
    monkeypatch.setattr(config, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(w4a8, "get_current_vllm_config", lambda: cfg)
    # Stub device and vendor calls; keep Core's TP loader,
    # CT conversion, FP32 scale compensation and runtime parameter bindings.
    monkeypatch.setattr(aiter, "_device_supported", lambda weight: True)
    monkeypatch.setattr(aiter, "_vendor_api", lambda: NS(prepare=lambda a, b, plan: (a, b)))
    monkeypatch.setattr(owner.Glm53PackedMethod, "_config_for_tokens", lambda self, n: None)
    moe = layer.moe_config
    moe.tp_rank, moe.tp_shard_with_padding, moe.is_act_and_mul = rank, False, True
    moe.hidden_dim, moe.intermediate_size_per_partition = 256, 128
    moe.num_experts = moe.num_logical_experts = moe.num_local_experts = moe.experts_per_token = 1
    moe.ep_size = moe.dp_size = moe.pcp_size = moe.max_num_tokens = 1
    moe.is_sequence_parallel = layer.apply_router_weight_on_input = False
    moe.swiglu_alpha = moe.swiglu_beta = layer.swiglu_limit = None
    layer.shared_expert_online_loader = None
    layer.expert_map_manager = NS(num_fused_shared_experts=0, map_global_to_local=lambda i: i)
    layer.quant_config = owner.Glm53PackedConfig.from_config(checkpoint())
    method = layer.quant_method = owner.Glm53PackedMethod(moe)
    method.create_weights(layer, 1, moe.hidden_dim, moe.intermediate_size_per_partition,
                          torch.bfloat16, weight_loader=layer.weight_loader)

    writes = []
    hidden = moe.hidden_dim
    full_i = moe.intermediate_size_per_partition * moe.tp_size
    for shard, stem, n, k in (("w1", "w13", full_i, hidden), ("w2", "w2", hidden, full_i),
                              ("w3", "w13", full_i, hidden)):
        for kind, src in (("scale", torch.ones(n, 1, dtype=torch.bfloat16)),
                          ("packed", torch.zeros(n, k // 8, dtype=torch.int32)),
                          ("shape", torch.tensor([n, k], dtype=torch.int32))):
            name = f"{stem}_weight_{kind}"
            param = getattr(layer, name)
            assert param.weight_loader(param, src, name, shard, 0, return_success=True)
            writes.append((param, src, name, shard))

    method.process_weights_after_loading(layer)
    assert method._prepared.w1_scale.data_ptr() == layer.w13_weight_scale.data_ptr()
    assert method._prepared.w2_scale.data_ptr() == layer.w2_weight_scale.data_ptr()
    assert torch.all(method._prepared.w1_scale == 1 / 16)
    assert torch.all(method._prepared.w2_scale == 1 / 16)
    for param, src, name, shard in writes:
        before = param.view(torch.uint8).clone()
        with pytest.raises(ValueError, match="already processed"):
            param.weight_loader(param, src, name, shard, 0, return_success=True)
        assert torch.equal(param.view(torch.uint8), before)
        assert not hasattr(param, "_ct_loaded_shards")
    assert aiter._identity(layer) == method._lifecycle
    with pytest.raises(NotImplementedError, match="requires restart"):
        method.validate_weight_update(layer, operation="reload")


def test_w4a16_preserves_source_and_expands_only_channel_scales(monkeypatch):
    _, layer = setup(monkeypatch)
    q = checkpoint()
    q["config_groups"]["packed"]["input_activations"] = None
    cfg = owner.Glm53PackedConfig.from_config(q)
    layer.moe_config.moe_backend = "triton"
    selected = []

    def init(self, weight, activation, moe, prefix):
        selected.append((weight.strategy, weight.group_size, activation, prefix))
        self.moe = moe

    monkeypatch.setattr(owner.CompressedTensorsWNA16MoEMethod, "__init__", init)
    method = cfg.get_quant_method(layer, PREFIX)
    assert isinstance(method, owner.Glm53W4A16Method)
    assert selected == [("group", 128, None, PREFIX)]
    assert cfg.get_scheme_dict(layer, PREFIX + ".0.down_proj")["weights"].strategy == "channel"
    for shard, stem, n, k in [("w2", "w2", 6144, 2048), ("w1", "w13", 2048, 6144)]:
        scale = torch.arange(1, n + 1).to(torch.bfloat16).view(n, 1)
        name = stem + "_weight_scale"
        seen = []

        def load(param, value, weight_name, shard_id, expert_id, return_success=False):
            seen.append(value)
            return True

        wrapped = method._track(load, name)
        assert wrapped(torch.empty(1), scale, name, shard, 0, return_success=True)
        assert torch.equal(seen[0], scale.repeat(1, k // 128))
        with pytest.raises(ValueError):
            wrapped(None, seen[0], name, shard, 0)


def _triton_layer(monkeypatch, rank, hidden=256, intermediate=128):
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_wna16 as core,
    )

    # Small synthetic dimensions exercise both axes of the Core loader.
    # Only the device-dependent backend lookup is replaced.
    monkeypatch.setattr(core, "select_wna16_moe_backend",
                        lambda **kw: (WNA16MoEBackend.TRITON, None))
    _, layer = setup(monkeypatch)
    moe = layer.moe_config
    moe.tp_rank, moe.tp_shard_with_padding, moe.is_act_and_mul = rank, False, True
    moe.hidden_dim, moe.intermediate_size_per_partition = hidden, intermediate
    moe.num_experts = moe.num_logical_experts = moe.num_local_experts = 1
    moe.moe_backend = "triton"
    layer.shared_expert_online_loader = None
    layer.expert_map_manager = NS(num_fused_shared_experts=0, map_global_to_local=lambda i: i)
    layer.quant_config = owner.Glm53PackedConfig.from_config(checkpoint())
    weight = owner.QuantizationArgs(num_bits=4, type="int", strategy="group",
                                    group_size=128, symmetric=True)
    method = layer.quant_method = owner.Glm53W4A16Method(weight, None, moe, PREFIX)
    method.create_weights(layer, 1, hidden, intermediate, torch.bfloat16,
                          weight_loader=layer.weight_loader)
    return layer


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_triton_layout_with_core_tp_loader(monkeypatch, rank):
    layer = _triton_layer(monkeypatch, rank)
    for shard, stem, n, k in [("w1", "w13", 1024, 256), ("w2", "w2", 256, 1024),
                              ("w3", "w13", 1024, 256)]:
        scales = torch.arange(1, n + 1).view(n, 1).bfloat16()
        words = torch.arange(n * k // 8, dtype=torch.int32).reshape(n, -1)
        if shard == "w3":
            words = -words
        for kind, src in [("scale", scales), ("packed", words), ("shape", torch.tensor([n, k]))]:
            name = f"{stem}_weight_{kind}"
            param = getattr(layer, name)
            assert param.weight_loader(param, src, name, shard, 0, return_success=True)
            if kind != "shape":
                expected = scales.repeat(1, k // 128) if kind == "scale" else words
                expected = expected.chunk(8, dim=int(shard == "w2"))[rank]
                actual = param[0] if shard == "w2" else param[0].chunk(2)[int(shard == "w3")]
                assert torch.equal(actual, expected)
    monkeypatch.setattr(owner.CompressedTensorsWNA16MoEMethod, "process_weights_after_loading",
                        lambda self, layer: True)
    assert layer.quant_method.process_weights_after_loading(layer)


def test_reload_metadata_releases_layer_and_rebinds_loader(monkeypatch):
    import gc
    import inspect
    import weakref

    from vllm.model_executor.model_loader.reload.layerwise import (
        get_layerwise_info, record_metadata_for_reloading,
    )
    from vllm.model_executor.model_loader.reload.sanitize import restore_layer_refs

    _, experts = setup(monkeypatch)

    class Layer(torch.nn.Module):
        def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id,
                          return_success=False):
            self.loaded = (weight_name, shard_id, expert_id)
            return return_success

    layer = Layer()
    layer.weight = torch.nn.Parameter(torch.ones(1))
    method = layer.quant_method = owner.Glm53PackedMethod(experts.moe_config)
    method.prepared_weight = layer.weight
    layer.weight.weight_loader = method._track(layer.weight_loader, "w2_weight_packed")
    record_metadata_for_reloading(layer)
    meta = get_layerwise_info(layer).restore_metadata[0]["weight"]
    refs = [weakref.ref(x) for x in (layer, layer.weight, method)]
    del method, layer
    gc.collect()
    assert all(ref() is None for ref in refs)

    replacement = Layer()
    restore_layer_refs(meta, replacement)
    assert inspect.signature(meta.weight_loader) == inspect.signature(replacement.weight_loader)
    packed = torch.empty(6144, 256, dtype=torch.int32, device="meta")
    assert meta.weight_loader(meta, packed, "w2_weight_packed", "w2", 0, return_success=True)
    assert replacement.loaded == ("w2_weight_packed", "w2", 0)


@pytest.mark.parametrize("omit", [None, ("w3", "scale"), ("w1", "shape"), ("w2", "packed")])
def test_w4a16_layerwise_reload_requires_fresh_shards(monkeypatch, omit):
    from vllm.model_executor.model_loader.reload import layerwise

    layer = _triton_layer(monkeypatch, 3, 6144, 256)
    packed = []

    def pack(self, layer):
        packed.append(layer.w13_weight_scale.detach().clone())

    monkeypatch.setattr(owner.CompressedTensorsWNA16MoEMethod, "process_weights_after_loading", pack)
    layerwise.record_metadata_for_reloading(layer)

    def load(value, skip=None):
        for shard, stem, n, k in (("w1", "w13", 2048, 6144), ("w2", "w2", 6144, 2048),
                                  ("w3", "w13", 2048, 6144)):
            for kind, src in (("shape", torch.tensor([n, k])),
                              ("scale", torch.full((n, 1), value, dtype=torch.bfloat16)),
                              ("packed", torch.zeros(n, k // 8, dtype=torch.int32))):
                if (shard, kind) == skip:
                    continue
                name = f"{stem}_weight_{kind}"
                param = getattr(layer, name)
                assert param.weight_loader(param, src, name, shard, 0, return_success=True)

    load(1)
    layer.quant_method.process_weights_after_loading(layer)
    assert len(packed) == 1 and torch.all(packed[0] == 1)
    layerwise.initialize_layerwise_reload(layer)

    def reload():
        load(2, omit)
        layerwise.finalize_layerwise_processing(layer, None)

    if omit is None:
        reload()
        assert len(packed) == 2 and torch.all(packed[1] == 2)
    else:
        with pytest.raises(ValueError, match="incomplete.*1 missing"):
            reload()
        assert len(packed) == 1
        # A complementary partial retry must not complete the failed round.
        load(3, ("w2", "scale"))
        with pytest.raises(ValueError, match="incomplete.*1 missing"):
            layer.quant_method.process_weights_after_loading(layer)
        assert len(packed) == 1


@pytest.mark.parametrize("order", [
    ("shape", "scale", "packed"), ("shape", "packed", "scale"),
    ("scale", "shape", "packed"), ("scale", "packed", "shape"),
    ("packed", "shape", "scale"), ("packed", "scale", "shape"),
])
def test_w4a16_layerwise_chunk_order(monkeypatch, order):
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
    from vllm.model_executor.model_loader.reload import layerwise
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    layer = _triton_layer(monkeypatch, 3, 6144, 256)
    # Build the actual Core kernel and quant config, without launching Triton.
    method = layer.quant_method
    method.experts_cls = TritonWNA16Experts
    moe = layer.moe_config
    moe.moe_parallel_config.use_passthrough_all2all = False
    moe.moe_parallel_config.use_all2all_kernels = False
    moe.swiglu_limit = moe.swiglu_alpha = moe.swiglu_beta = None
    moe.activation_situ_beta = moe.activation_situ_linear_beta = 1.0
    layerwise.record_metadata_for_reloading(layer)

    def write(shard, kind, value):
        stem, n, k = ("w2", 6144, 2048) if shard == "w2" else ("w13", 2048, 6144)
        if kind == "shape":
            src = torch.tensor([n, k])
        elif kind == "scale":
            src = torch.full((n, 1), value, dtype=torch.bfloat16)
        else:
            src = torch.full((n, k // 8), value, dtype=torch.int32)
        name = f"{stem}_weight_{kind}"
        param = getattr(layer, name)
        assert param.weight_loader(param, src, name, shard, 0, return_success=True)

    def check_scales(value):
        config = method.moe_kernel.fused_experts.quant_config
        assert config is method.moe_quant_config
        assert config.w1_scale is layer.w13_weight_scale
        assert config.w2_scale is layer.w2_weight_scale
        assert torch.all(config.w1_scale == value)
        assert torch.all(config.w2_scale == value)

    for value in (1, 2, 4):
        if value != 1:
            layerwise.initialize_layerwise_reload(layer)
        for shard in ("w1", "w2", "w3"):
            for kind in order:
                write(shard, kind, value)
        if value == 1:
            layer.quant_method.process_weights_after_loading(layer)
            kernel = method.moe_kernel
            check_scales(value)
            ptr = layer.w13_weight_packed.data_ptr()
            continue
        runtime = layer.w13_weight_packed
        assert runtime.dtype == torch.uint8 and runtime.data_ptr() == ptr
        assert torch.all(runtime.view(torch.int32) == value)
        before = runtime.clone()
        # A subsequent chunk can arrive after Core restored the kernel tensors
        # but before finalize. Even an identical int32 source corrupts uint8.
        with pytest.raises(ValueError, match="already processed"):
            write("w1", "packed", value)
        assert torch.equal(runtime, before)
        layerwise.finalize_layerwise_processing(layer, None)
        check_scales(value)
        assert method.moe_kernel is kernel

        # Kernel-format updates write the restored parameters, not the
        # temporary tensors used during checkpoint conversion.
        config = NS(model_config=NS(quantization=owner.QUANTIZATION),
                    load_config=None, lora_config=None)
        updates = [(name, torch.full_like(getattr(layer, name), value + 1))
                   for name in ("w13_weight_scale", "w2_weight_scale")]
        reload_weights(config, layer, updates, None, is_checkpoint_format=False)
        check_scales(value + 1)
