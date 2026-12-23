from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.quantization import minimax_m2_channel_fp8 as candidate


def scheme(*, weight_strategy="channel", input_strategy="token", block_structure=None):
    return {
        "format": "float-quantized",
        "weights": {
            "type": "float", "num_bits": 8, "strategy": weight_strategy,
            "dynamic": False, "symmetric": True,
            "block_structure": block_structure,
        },
        "input_activations": {
            "type": "float", "num_bits": 8, "strategy": input_strategy,
            "dynamic": True, "symmetric": True,
            "block_structure": None,
        },
    }


def test_channel_fp8_scheme_is_exact():
    assert candidate._is_channel_fp8_scheme(scheme(), "float-quantized")
    assert not candidate._is_channel_fp8_scheme(
        scheme(weight_strategy="tensor"), "float-quantized"
    )
    assert not candidate._is_channel_fp8_scheme(
        scheme(block_structure=[1, 128]), "float-quantized"
    )


@pytest.mark.parametrize("requested", [None, "compressed-tensors"])
def test_default_ct_keeps_core_backend_selection(monkeypatch, requested):
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantMarlinConfig

    model = SimpleNamespace(model_type="minimax_m2")
    config = {"quant_method": "compressed-tensors", "config_groups": {"group": scheme()}}
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
    for owner in (SlimQuantConfig, SlimQuantMarlinConfig, candidate.MiniMaxM2ChannelConfig):
        assert owner.override_quantization_method(config, requested, model) is None
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, candidate.NAME, model
    ) == candidate.NAME


def test_quantization_override_is_model_and_device_scoped(monkeypatch):
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
    config = {"quant_method": "compressed-tensors", "config_groups": {"group_0": scheme()}}
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="minimax_m2")
    ) == candidate.NAME
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="other")
    ) is None
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: False)
    assert candidate.MiniMaxM2ChannelConfig.override_quantization_method(
        config, "slimquant_marlin", SimpleNamespace(model_type="minimax_m2")
    ) is None


@pytest.mark.parametrize("invalid", [
    {"weights": None}, {"input_activations": None}, {"output_activations": {}},
    scheme(block_structure=[1, 128]),
])
def test_aliases_share_channel_fp8_admission(monkeypatch, invalid):
    from hcu_vllm_das.slimquant import SlimQuantConfig, SlimQuantMarlinConfig

    model = SimpleNamespace(model_type="minimax_m2")
    groups = {"group": scheme()}
    config = {"quant_method": "compressed-tensors", "config_groups": groups}
    for owner, fallback in ((SlimQuantConfig, None), (SlimQuantMarlinConfig, "slimquant_marlin")):
        select = owner.override_quantization_method
        groups["group"] = scheme()
        monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: False)
        assert select(config, "slimquant_marlin", model) == fallback
        monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
        assert select(config, "slimquant_marlin", model) == candidate.NAME
        groups["group"].update(invalid)
        assert select(config, "slimquant_marlin", model) == fallback


def _param(name):
    scale = name.endswith("_scale")
    return SimpleNamespace(
        shape=(2, 8 if name.startswith("w13") else 4, 1 if scale else 4),
        dtype=torch.float32 if scale else torch.float8_e4m3fn,
        is_meta=False, _minimax_shards=[],
    )


def _projection(name):
    scale = name.endswith("_scale")
    rows, cols = (4, 32) if name.startswith("w2") else (32, 4)
    return torch.empty(rows, 1 if scale else cols, dtype=_param(name).dtype)


def _expert_records(count):
    return [
        (name + suffix, SimpleNamespace(arguments={
            "expert_id": expert, "shard_id": shard, "loaded_weight": _projection(name + suffix),
        }))
        for expert in range(count)
        for name, shard in (("w13_weight", "w1"), ("w13_weight", "w3"), ("w2_weight", "w2"))
        for suffix in ("", "_scale")
    ]


@pytest.mark.parametrize("name", candidate._EXPERT_PARAMS)
@pytest.mark.parametrize("bad", ["rows", "cols", "dtype", "extra"])
def test_reject_bad_projection_before_write(name, bad):
    param = _param(name)
    param._minimax_loader = Mock(return_value=True)
    value = _projection(name)
    shard = "w2" if name.startswith("w2") else "w3"
    invalid = {
        "rows": value[:-1], "cols": value[:, :-1],
        "dtype": torch.empty_like(value, dtype=torch.int32), "extra": value.unsqueeze(0),
    }[bad]
    with pytest.raises(RuntimeError, match="invalid expert shard"):
        candidate._load_initial_shard(param, invalid, name, shard, 0, True)
    param._minimax_loader.assert_not_called()
    assert not param._minimax_shards


@pytest.mark.parametrize("fmt", ["sharded_state", "runai_streamer_sharded"])
def test_reject_sharded_state_before_allocating_or_packing(monkeypatch, fmt):
    method = object.__new__(candidate.MiniMaxM2ChannelMethod)
    config = SimpleNamespace(load_config=SimpleNamespace(load_format=fmt))
    monkeypatch.setattr(candidate, "get_current_vllm_config_or_none", lambda: config)
    create = Mock()
    monkeypatch.setattr(candidate.CompressedTensorsW8A8Fp8MoEMethod,
                        "create_weights", create, raising=False)
    with pytest.raises(ValueError, match="sharded_state.*original checkpoint"):
        method.create_weights(layer=SimpleNamespace())
    create.assert_not_called()


@pytest.mark.parametrize("load_format", ["auto", "dummy"])
def test_initial_loader_records_only_successful_writes(monkeypatch, load_format):
    method = object.__new__(candidate.MiniMaxM2ChannelMethod)
    layer = torch.nn.Module()
    loader = Mock(side_effect=[False, True, True])

    def create(self, layer, **kwargs):
        for name in candidate._EXPERT_PARAMS:
            param = _param(name)
            param.weight_loader = loader
            setattr(layer, name, param)

    monkeypatch.setattr(candidate.CompressedTensorsW8A8Fp8MoEMethod,
                        "create_weights", create, raising=False)
    config = SimpleNamespace(load_config=SimpleNamespace(load_format=load_format))
    monkeypatch.setattr(candidate, "get_current_vllm_config_or_none", lambda: config)
    method.create_weights(layer=layer)
    param = layer.w2_weight_scale
    if load_format != "auto":
        assert method._direct_load and param.weight_loader is loader
        return
    scale = _projection("w2_weight_scale")
    assert not param.weight_loader(param, scale, "scale", "w2", 0, True)
    param.is_meta = True
    assert param.weight_loader(param, scale, "scale", "w2", 1, True)
    param.is_meta = False
    assert param.weight_loader(param=param, loaded_weight=scale, weight_name="scale",
                               shard_id="w2", expert_id=1) is None
    assert param._minimax_shards == [(1, "w2")]


@pytest.mark.parametrize("reload", [False, True])
def test_kernel_retry_does_not_repack_or_publish_incomplete_state(monkeypatch, reload):
    from vllm.model_executor.model_loader.reload import layerwise

    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    layer = SimpleNamespace(
        **{name: _param(name) for name in names},
        expert_map=None, apply_router_weight_on_input=False,
        _expert_routing_tables=lambda: None,
    )
    layer.register_parameter = lambda name, value: setattr(layer, name, value)
    if not reload:
        for name, data in _expert_records(2):
            getattr(layer, name)._minimax_shards.append(
                (data.arguments["expert_id"], data.arguments["shard_id"])
            )
    owners = {name: _param(name) if reload else getattr(layer, name) for name in names}
    raw_loader = Mock(return_value=True)
    for owner in owners.values():
        owner.weight_loader = candidate._load_initial_shard
        owner._minimax_loader = raw_loader
    info = SimpleNamespace(kernel_tensors=(owners, {}) if reload else None,
                           loaded_weights=_expert_records(2) if reload else [])
    monkeypatch.setattr(layerwise, "get_layerwise_info", lambda _: info)
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
    monkeypatch.setattr(candidate, "_require_aiter_experts", lambda: None)
    monkeypatch.setattr(candidate, "_problem", lambda *_: None)
    selected = object()
    monkeypatch.setattr(candidate.common, "shared_config", Mock(return_value=selected))
    prepared = SimpleNamespace(is_current=lambda values: values == tuple(owners.values()))
    packed = SimpleNamespace(copy_into=Mock(return_value=prepared))
    prepare = Mock(return_value=packed)
    monkeypatch.setattr(candidate.common, "prepare_weights", prepare)
    kernel = SimpleNamespace(fused_experts=SimpleNamespace())
    build = Mock(side_effect=[RuntimeError("build failed"), kernel])
    monkeypatch.setattr(candidate, "make_fp8_moe_kernel", build)
    method = SimpleNamespace(
        prepared=None, moe=SimpleNamespace(num_logical_experts=2),
        experts_cls=None, fp8_backend=None,
        moe_kernel=object(), get_fused_moe_quant_config=lambda _: object(),
    )
    process = candidate.MiniMaxM2ChannelMethod.process_weights_after_loading
    with pytest.raises(RuntimeError, match="build failed"):
        process(method, layer)
    assert method.moe_kernel is None
    process(method, layer)
    process(method, layer)
    prepare.assert_called_once()
    packed.copy_into.assert_called_once_with(tuple(owners.values()))
    assert build.call_count == 2
    assert method.moe_kernel.fused_experts.prepared is prepared
    assert method.moe_kernel.fused_experts.prepared_config is selected

    # Core restores the live owners as soon as a layer is complete, even
    # when the next chunk belongs to the same checkpoint reload.
    for name, owner in owners.items():
        assert getattr(layer, name) is owner
        shard = "w2" if name.startswith("w2") else "w1"
        with pytest.raises(RuntimeError, match="already packed"):
            owner.weight_loader(owner, _projection(name), name, shard, 0, True)
    raw_loader.assert_not_called()


@pytest.mark.parametrize("reload", [False, True])
@pytest.mark.parametrize("fault", ["weight", "scale", "duplicate", "wrong_projection", "empty", "short"])
def test_partial_load_fails_before_packing_or_mutating_owners(monkeypatch, fault, reload):
    from vllm.model_executor.model_loader.reload import layerwise

    records = _expert_records(2)
    if fault == "empty":
        records.clear()
    elif fault == "weight":
        records.pop(-2)
    elif fault == "scale":
        records.pop()
    elif fault == "short":
        records[-1][1].arguments["loaded_weight"] = _projection("w2_weight_scale")[:-1]
    elif fault == "duplicate":
        # Replace w3 with a second w1. The total element count still matches.
        records[9] = records[7]
    else:
        records[-1] = ("w13_weight_scale", records[-1][1])
    owners = {name: object() for name in candidate._EXPERT_PARAMS}
    info = SimpleNamespace(kernel_tensors=(owners, {}) if reload else None,
                           loaded_weights=records if reload else [])
    monkeypatch.setattr(layerwise, "get_layerwise_info", lambda _: info)
    monkeypatch.setattr(candidate, "_is_hcu_gfx938", lambda: True)
    monkeypatch.setattr(candidate, "_require_aiter_experts", lambda: None)
    monkeypatch.setattr(candidate, "_problem", lambda *_: None)
    monkeypatch.setattr(candidate.common, "shared_config", Mock())
    prepare = Mock(side_effect=AssertionError("packed incomplete expert weights"))
    monkeypatch.setattr(candidate.common, "prepare_weights", prepare)
    layer = SimpleNamespace(**{name: _param(name) for name in owners},
                            expert_map=None, apply_router_weight_on_input=False)
    previous = Mock()
    previous.is_current.return_value = False
    kernel = object()
    method = SimpleNamespace(prepared=previous if reload else None,
                             moe=SimpleNamespace(num_logical_experts=2),
                             moe_kernel=kernel)
    with pytest.raises(RuntimeError, match="expert shard"):
        if not reload:
            for name, data in records:
                param = getattr(layer, name)
                param._minimax_loader = Mock(return_value=True)
                candidate._load_initial_shard(param, weight_name=name, **data.arguments)
        candidate.MiniMaxM2ChannelMethod.process_weights_after_loading(method, layer)
    prepare.assert_not_called()
    assert method.moe_kernel is kernel and method.prepared is (previous if reload else None)


@pytest.mark.parametrize("backend", ["sharded_rdt", "sparse_nccl"])
def test_reject_unsafe_transfer_before_creating_experts(monkeypatch, backend):
    config = SimpleNamespace(weight_transfer_config=SimpleNamespace(backend=backend))
    monkeypatch.setattr(candidate, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(candidate, "adapter_module", lambda _: SimpleNamespace(op_disabled=lambda _: False))
    monkeypatch.setattr(candidate, "_validate_moe", lambda _: None)
    preflight = Mock(side_effect=AssertionError("unexpected expert construction"))
    monkeypatch.setattr(candidate, "require_update_preflight", preflight)
    with pytest.raises(ValueError, match=backend):
        candidate.MiniMaxM2ChannelMethod(None, None, None)
    preflight.assert_not_called()
    config.weight_transfer_config.backend = "nccl"
    candidate._require_aiter_experts()


def test_prefill_uses_cached_token_plan_and_preserves_packed_layout(monkeypatch):
    common = candidate.common
    queries, executed = [], []

    def query(tokens, *args, **kwargs):
        queries.append(tokens)
        return True, SimpleNamespace(
            quant_type="fp8_w8a8", solution_type="moe_c", dtype=torch.bfloat16,
            need_shuffle=True, need_shuffle_scale=False,
            config={"BLOCK_SIZE_M": 128 if tokens >= 4096 else 16,
                    "PADDED_K": 64 if tokens == 512 else 0},
        )

    def run(hidden, w1, w2, weights, ids, config, **kwargs):
        executed.append((hidden.shape[0], config.config["BLOCK_SIZE_M"]))
        return hidden

    vendor = SimpleNamespace(
        get_aiter_moe_config=query, aiter_moe=run,
        MoeQuantType=SimpleNamespace(FP8_W8A8="fp8_w8a8"),
    )
    monkeypatch.setattr(common, "_vendor", lambda: vendor)
    monkeypatch.setattr(common, "prepare_weights", Mock(side_effect=AssertionError("repacked")))
    monkeypatch.setattr(candidate, "MoEActivation", SimpleNamespace(SILU="silu"))
    moe = SimpleNamespace(num_logical_experts=256, intermediate_size_per_partition=192,
                          hidden_dim=3072, experts_per_token=8)
    initial = common.shared_config(candidate._problem(moe, 1), solution_type=None)
    param = torch.empty(1, device="meta")
    prepared = SimpleNamespace(
        tensors=(param,) * 4, w1=param, w2=param, s1=param, s2=param,
        layout_key=initial.layout_key, validate_bindings=Mock(),
    )
    experts = SimpleNamespace(
        moe_config=moe, prepared=prepared, prepared_config=initial,
        quant_config=SimpleNamespace(w1_scale=param, w2_scale=param),
    )

    def apply(tokens):
        x = torch.empty(tokens, 3072, device="meta", dtype=torch.bfloat16)
        routes = torch.empty(tokens, 8, device="meta")
        candidate.MiniMaxM2ChannelExperts.apply(
            experts, torch.empty_like(x), x, param, param, routes, routes.int(),
            "silu", 256, None, None, None, None, None, None, False,
        )

    for tokens in (0, 1, 64, 4096, 4096):
        apply(tokens)
    assert queries == [1, 64, 4096]
    assert executed == [(1, 16), (64, 16), (4096, 128), (4096, 128)]
    with pytest.raises(ValueError, match="incompatible with the prepared weight layout"):
        apply(512)
    assert len(executed) == 4
    assert experts.prepared is prepared and experts.prepared_config is initial


def test_operator_disable_precedes_packing(monkeypatch):
    check = Mock(return_value=True)
    monkeypatch.setattr(candidate, "adapter_module", lambda _: SimpleNamespace(op_disabled=check))
    monkeypatch.setattr(candidate, "_validate_moe", lambda _: None)
    with pytest.raises(ValueError, match="operator is disabled"):
        candidate.MiniMaxM2ChannelMethod(None, None, None)
    check.assert_called_once_with("vllm_aiter_fp8_moe")
    with pytest.raises(ValueError, match="operator is disabled"):
        candidate.MiniMaxM2ChannelMethod.process_weights_after_loading(None, None)


@pytest.mark.parametrize("backend", ["prefetch", "uva", "auto"])
@pytest.mark.parametrize("params", [
    [], ["experts"], ["w13_weight_scale"], ["w2_weight"],
    ["block_sparse_moe"], ["block_sparse_moe.experts"], ["mlp.experts"],
])
def test_temporary_expert_storage_is_rejected(monkeypatch, backend, params):
    offload = SimpleNamespace(
        offload_backend=backend,
        prefetch=SimpleNamespace(offload_group_size=2, offload_params=params),
        uva=SimpleNamespace(cpu_offload_gb=1, cpu_offload_params=params),
    )
    monkeypatch.setattr(candidate, "adapter_module", lambda _: SimpleNamespace(op_disabled=lambda _: False))
    monkeypatch.setattr(
        candidate, "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(offload_config=offload),
    )
    with pytest.raises(ValueError, match="resident expert weights"):
        candidate._require_aiter_experts()
    offload.prefetch.offload_params = offload.uva.cpu_offload_params = ["self_attn"]
    candidate._require_aiter_experts()


def test_missing_update_preflight_rejected_before_loading(monkeypatch):
    monkeypatch.setattr(candidate, "_validate_moe", lambda _: None)
    monkeypatch.setattr(candidate, "_require_aiter_experts", lambda: None)
    monkeypatch.setattr(candidate, "require_update_preflight", Mock(side_effect=RuntimeError))
    with pytest.raises(RuntimeError, match="Core weight update preflight"):
        candidate.MiniMaxM2ChannelMethod(None, None, None)


def test_transfer_without_adapter_worker_rejected_at_construction(monkeypatch):
    from hcu_adapter.bridges.vllm_model_load import PostModelLoadError

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls="vllm.v1.worker.gpu_worker.Worker"),
        weight_transfer_config=SimpleNamespace(backend="ipc"),
    )
    monkeypatch.setattr(candidate, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(candidate, "_validate_moe", lambda _: None)
    monkeypatch.setattr(candidate, "_require_aiter_experts", lambda: None)
    monkeypatch.setattr(candidate, "require_update_preflight", lambda: None)
    with pytest.raises(PostModelLoadError, match="Adapter load seam"):
        candidate.MiniMaxM2ChannelMethod(None, None, None)


@pytest.mark.parametrize("load_format", ["auto", "dummy"])
def test_core_rejects_entire_missing_expert_layer(monkeypatch, load_format):
    from vllm.model_executor.model_loader.reload import layerwise

    def create(self, layer):
        for name in candidate._EXPERT_PARAMS:
            param = torch.nn.Parameter(torch.ones(1))
            param.weight_loader = Mock()
            layer.register_parameter(name, param)

    monkeypatch.setattr(candidate.CompressedTensorsW8A8Fp8MoEMethod,
                        "create_weights", create, raising=False)
    config = SimpleNamespace(load_config=SimpleNamespace(load_format=load_format))
    monkeypatch.setattr(candidate, "get_current_vllm_config_or_none", lambda: config)
    layer = torch.nn.Module()
    layer.layer_name = "layers.3.experts"
    method = object.__new__(candidate.MiniMaxM2ChannelMethod)
    method.create_weights(layer)
    info = layerwise.get_layerwise_info(layer)
    owners = dict(layer.named_parameters())

    # Core resets completed layers again during finalization. Neither reset
    # should disarm validation for a later checkpoint.
    info.kernel_tensors = (owners, {})
    info.load_numel = info.load_numel_total = 4
    info.reset()
    layerwise.finalize_layerwise_reload(layer, config)

    for target in (torch.nn.Module(), layer, layer):
        state = layerwise.get_layerwise_info(target)
        state.kernel_tensors = (owners, {})
        state.load_numel_total = 4
        for name in owners:
            target.register_parameter(name, torch.nn.Parameter(torch.empty(1, device="meta")))
        # No loader was called. Core restores the old owners without invoking
        # process_weights_after_loading, including on the unguarded layer.
        if target is layer:
            with pytest.raises(RuntimeError, match="missing expert layer.*layers.3.experts"):
                layerwise.finalize_layerwise_reload(target, config)
        else:
            layerwise.finalize_layerwise_reload(target, config)
        assert not state.can_load()
        assert all(getattr(target, name) is owner for name, owner in owners.items())


@torch.no_grad()
def test_missing_expert_failure_survives_finish_retries():
    from vllm.model_executor.model_loader.reload import layerwise

    def copy_weight(param, loaded_weight):
        param.copy_(loaded_weight)

    model = torch.nn.Module()
    model.ordinary = torch.nn.Linear(1, 1, bias=False)
    model.ordinary.weight.weight_loader = copy_weight
    model.experts = layer = torch.nn.Module()
    layer.layer_name = "layers.3.experts"
    for name in candidate._EXPERT_PARAMS:
        param = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        param.weight_loader = copy_weight
        layer.register_parameter(name, param)
    owners = dict(layer.named_parameters())
    candidate._guard_empty_reload(layer)
    layerwise.record_metadata_for_reloading(model)
    config = SimpleNamespace()

    def send(param, value):
        param.weight_loader(param, torch.full(param.shape, value, dtype=param.dtype))

    layerwise.initialize_layerwise_reload(model)
    send(model.ordinary.weight, 2)
    # NCCL and IPC both call this finalizer again on a bare finish retry.
    # Ordinary weights are already live, so accepting the old experts is unsafe.
    for _ in range(3):
        with pytest.raises(RuntimeError, match="missing expert layer.*layers.3.experts"):
            layerwise.finalize_layerwise_reload(model, config)
        info = layerwise.get_layerwise_info(layer)
        assert not info.can_load() and info.kernel_tensors is None
        assert model.ordinary.weight.item() == 2
        for name, param in owners.items():
            assert getattr(layer, name) is param and param.item() == 1

    # A new, complete reload must recover without replacing the live owners.
    layerwise.initialize_layerwise_reload(model)
    send(model.ordinary.weight, 3)
    for name in owners:
        send(getattr(layer, name), 3)
    layerwise.finalize_layerwise_reload(model, config)
    assert model.ordinary.weight.item() == 3
    for name, param in owners.items():
        assert getattr(layer, name) is param and param.item() == 3


@pytest.mark.parametrize("shards", [(), ("q",), ("q", "q", "v"), (0, 0, 2), (0, 1)])
@torch.no_grad()
def test_dense_coverage_required_even_without_abort_history(shards):
    from vllm.model_executor.model_loader.reload import layerwise

    def load(param, loaded_weight, loaded_shard_id=None):
        if loaded_shard_id is None:
            param.copy_(loaded_weight)
        else:
            row = {"q": 0, "k": 1, "v": 2}.get(loaded_shard_id, loaded_shard_id)
            param[row].copy_(loaded_weight)

    layer = torch.nn.Linear(1, 3, bias=False)
    layer.weight.weight_loader = load
    layerwise.record_metadata_for_reloading(layer)
    candidate.install_transfer_guard(layer)
    hook = layer._hcu_ple_weight_update
    for attempt in range(2):
        layerwise.initialize_layerwise_reload(layer)
        hook("start")
        for shard in shards:
            layer.weight.weight_loader(layer.weight, torch.tensor([2.0]), shard)
        with pytest.raises(RuntimeError, match="resending"):
            hook("validate")
        hook("abort")

        layerwise.initialize_layerwise_reload(layer)
        hook("start")
        if attempt == 0:
            for shard in ("v", "q", "k"):
                layer.weight.weight_loader(layer.weight, torch.tensor([3.0]), shard)
        else:
            layer.weight.weight_loader(layer.weight, torch.full((3, 1), 3.0))
        hook("validate")
        layerwise.finalize_layerwise_reload(layer, SimpleNamespace())
        hook("end")
        assert layer.weight.tolist() == [[3.0], [3.0], [3.0]]


@torch.no_grad()
def test_failed_copyback_requires_both_weight_and_scale(monkeypatch):
    from vllm.model_executor.model_loader.reload import layerwise

    def copy(param, loaded_weight):
        param.copy_(loaded_weight)

    layer = torch.nn.Module()
    for name in ("weight", "weight_scale"):
        param = torch.nn.Parameter(torch.ones(1))
        param.weight_loader = copy
        layer.register_parameter(name, param)
    layerwise.record_metadata_for_reloading(layer)
    candidate.install_transfer_guard(layer)
    hook = layer._hcu_ple_weight_update
    weight, scale = layer.weight, layer.weight_scale
    original = torch.Tensor.copy_

    def fail_scale(dst, src, *args, **kwargs):
        if dst.device.type == "cpu" and dst.data_ptr() == scale.data_ptr():
            raise RuntimeError("scale copy failed")
        return original(dst, src, *args, **kwargs)

    layerwise.initialize_layerwise_reload(layer)
    hook("start")
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "copy_", fail_scale)
        with pytest.raises(RuntimeError, match="scale copy failed"):
            for param in list(layer.parameters()):
                param.weight_loader(param, torch.tensor([2.0]))
    hook("abort")
    assert layer.weight is weight and layer.weight_scale is scale
    assert weight.item() == 2 and scale.item() == 1
    for names in ((), ("weight",), ("weight", "weight_scale")):
        layerwise.initialize_layerwise_reload(layer)
        hook("start")
        for name in names:
            param = getattr(layer, name)
            param.weight_loader(param, torch.tensor([3.0]))
        if len(names) < 2:
            with pytest.raises(RuntimeError, match="resending"):
                hook("validate")
            hook("abort")
        else:
            hook("validate")
            layerwise.finalize_layerwise_reload(layer, SimpleNamespace())
            hook("end")
    assert weight.item() == scale.item() == 3


@torch.no_grad()
def test_retry_rejects_equal_size_duplicate_fused_shard():
    from vllm.model_executor.model_loader.reload import layerwise

    def copy_shard(param, loaded_weight, loaded_shard_id):
        param[loaded_shard_id].copy_(loaded_weight)

    model = torch.nn.Linear(1, 3, bias=False)
    model.weight.weight_loader = copy_shard
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update
    info = layerwise.get_layerwise_info(model)
    original = info.reset

    def send(value, shards):
        layerwise.initialize_layerwise_reload(model)
        hook("start")
        for shard in shards:
            model.weight.weight_loader(model.weight, torch.tensor([value]), shard)

    send(2.0, (0, 1, 2))
    hook("abort")
    assert info.reset == original
    send(3.0, (0, 0, 2))
    with pytest.raises(RuntimeError, match="resending"):
        hook("validate")
    hook("abort")
    send(4.0, (2, 1, 0))
    hook("validate")
    layerwise.finalize_layerwise_reload(model, SimpleNamespace())
    hook("end")
    assert info.reset == original
    assert model.weight.tolist() == [[4.0], [4.0], [4.0]]


@torch.no_grad()
def test_interrupted_dense_copy_requires_complete_resend():
    from vllm.model_executor.model_loader.reload import layerwise

    def copy_weight(param, loaded_weight):
        param.copy_(loaded_weight)

    model = torch.nn.Sequential(torch.nn.Linear(1, 1))
    for param in model.parameters():
        param.weight_loader = copy_weight
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update

    for value in (2, 3, 4):
        layerwise.initialize_layerwise_reload(model)
        hook("start")
        weight = model[0].weight
        weight.weight_loader(weight, torch.full_like(weight, value, device="cpu"))
        if value == 3:
            # Core normally allows short layers for padding. A retry must
            # not accept fewer elements than were copied before the abort.
            with pytest.raises(RuntimeError, match="resending"):
                hook("validate")
            hook("abort")
            continue
        bias = model[0].bias
        bias.weight_loader(bias, torch.full_like(bias, value, device="cpu"))
        if value == 2:
            hook("abort")
        else:
            hook("validate")
            layerwise.finalize_layerwise_reload(model, SimpleNamespace())
            hook("end")
    assert model[0].weight.item() == model[0].bias.item() == 4


@pytest.mark.parametrize("fault", ["receive", "finish", "materialized"])
@torch.no_grad()
def test_transfer_abort_discards_shards_and_allows_fresh_reload(fault):
    from vllm.model_executor.model_loader.reload import layerwise

    def copy_weight(param, loaded_weight):
        param.copy_(loaded_weight)

    model = torch.nn.Module()
    model.dense = torch.nn.Linear(1, 1, bias=False)
    model.dense.weight.weight_loader = copy_weight
    model.experts = experts = torch.nn.Module()
    for name in candidate._EXPERT_PARAMS:
        param = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        param.weight_loader = copy_weight
        experts.register_parameter(name, param)
    owners = dict(experts.named_parameters())
    candidate._guard_empty_reload(experts)
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update
    info = layerwise.get_layerwise_info(experts)

    def start():
        layerwise.initialize_layerwise_reload(model)
        hook("start")

    def send(param, value):
        param.weight_loader(param, torch.full(param.shape, value, dtype=param.dtype))

    start()
    send(model.dense.weight, 2)
    first, *remaining = owners
    if fault == "finish":
        with pytest.raises(RuntimeError, match="missing expert layer"):
            hook("validate")
    else:
        send(getattr(experts, first), 2)
        assert info.loaded_weights
        if fault == "materialized":
            # A shard validation failure can occur after materialization,
            # with all elements counted but before copy-back to live owners.
            layerwise.materialize_layer(experts, info)
            info.load_numel = info.load_numel_total
    hook("abort")
    assert not info.can_load() and not info.loaded_weights and info.kernel_tensors is None
    assert experts not in layerwise.LOADING_LAYERS
    assert all(getattr(experts, name) is owner for name, owner in owners.items())

    start()
    send(model.dense.weight, 3)
    for name in remaining:
        send(getattr(experts, name), 3)
    # The first shard from the interrupted update must not complete this layer.
    assert info.can_load() and len(info.loaded_weights) == len(remaining)
    hook("abort")

    start()
    for name in owners:
        send(getattr(experts, name), 4)
    with pytest.raises(RuntimeError, match="resending"):
        hook("validate")
    hook("abort")

    start()
    send(model.dense.weight, 5)
    for name in owners:
        send(getattr(experts, name), 5)
    hook("validate")
    layerwise.finalize_layerwise_reload(model, SimpleNamespace())
    hook("end")
    assert model.dense.weight.item() == 5
    for name, owner in owners.items():
        assert getattr(experts, name) is owner and owner.item() == 5


@torch.no_grad()
@pytest.mark.parametrize("fault", ["missing", "duplicate", "shape", "loader"])
def test_routing_bias_required_once_per_transfer(fault):
    from vllm.model_executor.model_loader.reload import layerwise

    def load(param, loaded_weight):
        if loaded_weight.isnan().any():
            raise RuntimeError("loader rejected bias")
        param.copy_(loaded_weight)

    model = torch.nn.Module()
    bias = model.e_score_correction_bias = torch.nn.Parameter(torch.zeros(256))
    bias.weight_loader = load
    model.router = torch.nn.Module()
    model.router.e_score_correction_bias = bias
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update
    updated = torch.zeros_like(bias)
    updated[:8] = 2
    for attempt in range(2):
        layerwise.initialize_layerwise_reload(model)
        hook("start")
        assert not hook.ready
        if attempt == 0:
            if fault == "duplicate":
                bias.weight_loader(bias, updated)
                with pytest.raises(RuntimeError, match="duplicate routing bias"):
                    bias.weight_loader(bias, updated)
            else:
                if fault == "shape":
                    with pytest.raises(ValueError, match="shape"):
                        bias.weight_loader(bias, updated[:-1])
                if fault == "loader":
                    with pytest.raises(RuntimeError, match="loader rejected"):
                        bias.weight_loader(bias, torch.full_like(bias, float("nan")))
                with pytest.raises(RuntimeError, match="e_score_correction_bias"):
                    hook("validate")
            hook("abort")
            assert not hook.ready
        else:
            bias.weight_loader(bias, updated)
            hook("validate")
            layerwise.finalize_layerwise_reload(model, SimpleNamespace())
            hook("end")
            assert hook.ready
        assert bias.weight_loader is load
        assert model.router.e_score_correction_bias is model.e_score_correction_bias
    logits = torch.linspace(-2, 2, 256)
    assert (logits.sigmoid() + bias).topk(8).indices.tolist() == list(range(7, -1, -1))


@pytest.mark.parametrize("property_loader", [False, True])
@torch.no_grad()
def test_completed_gate_rejects_second_chunk_and_restores_loader(property_loader):
    from vllm.model_executor.model_loader.reload import layerwise

    def copy(param, loaded_weight):
        param.copy_(loaded_weight)

    model = torch.nn.Module()
    class GateParameter(torch.nn.Parameter):
        @property
        def weight_loader(self):
            return self._weight_loader

        @weight_loader.setter
        def weight_loader(self, loader):
            self._weight_loader = loader

    model.gate = torch.nn.Linear(1, 256, bias=False)
    if property_loader:
        model.gate.weight = GateParameter(model.gate.weight.detach())
    owner = model.gate.weight
    owner.weight_loader = copy
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update
    weight = torch.arange(256, dtype=torch.float32).reshape(-1, 1) * 0.01

    def send(value):
        param = model.gate.weight
        param.weight_loader(param, value)

    for duplicate in (True, False):
        layerwise.initialize_layerwise_reload(model)
        hook("start")
        send(weight)
        assert model.gate.weight is owner
        if duplicate:
            with pytest.raises(RuntimeError, match="duplicate completed"):
                send(-weight)
            with pytest.raises(RuntimeError, match="duplicate completed"):
                hook("validate")
            hook("abort")
            assert not hook.ready
        else:
            hook("validate")
            layerwise.finalize_layerwise_reload(model, SimpleNamespace())
            hook("end")
            assert hook.ready
        assert owner.weight_loader is copy
        assert owner[:, 0].sigmoid().topk(8).indices.tolist() == list(range(255, 247, -1))


@pytest.mark.parametrize("failed_rank", [0, 3])
def test_pp_dispatch_propagates_stage_failure_before_serving(monkeypatch, failed_rank):
    import vllm.distributed as dist
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    tp, pp = object(), object()
    monkeypatch.setattr(dist, "get_tp_group", lambda: SimpleNamespace(
        world_size=2, cpu_group=tp), raising=False)
    monkeypatch.setattr(dist, "get_pp_group", lambda: SimpleNamespace(
        world_size=2, cpu_group=pp), raising=False)
    config = SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2)
    for rank in range(4):
        calls = []
        guard = SimpleNamespace(ready=rank != failed_rank, pending_dispatch=True)
        check = Mock()
        worker = SimpleNamespace(_check_graph_dispatch=check, _start_weight_update=Mock())
        activation._guard_dispatch(worker, {"target": guard}, config)

        def gather(outputs, state, *, group):
            calls.append(group)
            if group is tp:
                peer_ready = recovering or (rank ^ 1) != failed_rank
            else:
                assert group is pp
                assert state["target"] == (recovering or rank // 2 != failed_rank // 2)
                peer_ready = recovering or rank // 2 == failed_rank // 2
            outputs[:] = [state, {"target": peer_ready}]

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        recovering = False
        for _ in range(2):
            with pytest.raises(RuntimeError, match="before serving"):
                worker._check_graph_dispatch()
        assert calls == [tp, pp] and not guard.ready
        check.assert_not_called()
        recovering = guard.ready = guard.pending_dispatch = True
        worker._check_graph_dispatch()
        worker._check_graph_dispatch()
        assert calls == [tp, pp, tp, pp] and check.call_count == 2


def test_worker_dispatch_requires_all_ranks_to_recover(monkeypatch):
    import vllm.distributed as dist
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    group = SimpleNamespace(cpu_group=object(), world_size=2)
    monkeypatch.setattr(dist, "get_tp_group", lambda: group, raising=False)
    votes = []

    def gather(outputs, state, *, group):
        outputs[:] = [state, votes.pop(0)]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    check = Mock()
    worker = SimpleNamespace(_check_graph_dispatch=check, _start_weight_update=Mock())
    target = SimpleNamespace(ready=True, pending_dispatch=False)
    draft = SimpleNamespace(ready=True, pending_dispatch=False)
    activation._guard_dispatch(worker, {"target": target, "draft": draft},
                               SimpleNamespace(tensor_parallel_size=2))
    worker._check_graph_dispatch()
    target.pending_dispatch = True
    votes.append({"target": False, "draft": True})
    for _ in range(2):
        with pytest.raises(RuntimeError, match="before serving"):
            worker._check_graph_dispatch()
    assert not target.ready and draft.ready and check.call_count == 1
    target.ready = target.pending_dispatch = True
    votes.append({"target": True, "draft": True})
    worker._check_graph_dispatch()
    worker._check_graph_dispatch()
    assert check.call_count == 3 and not votes
    # A rank may fail before the model hook sees "start".
    worker._start_weight_update(is_draft=True)
    votes.append({"target": True, "draft": True})
    with pytest.raises(RuntimeError, match="before serving"):
        worker._check_graph_dispatch()
    assert target.ready and not draft.ready


def test_transfer_guard_is_scoped_and_does_not_replace_foreign_hook():
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    model = torch.nn.Module()
    config = SimpleNamespace(model_config=SimpleNamespace(quantization=candidate.NAME))
    engine = SimpleNamespace(model=model)
    worker = SimpleNamespace(weight_transfer_engine=engine)
    context = SimpleNamespace(vllm_config=config, worker=worker)
    assert not activation._uses_checkpoint_transfer(context)
    config.weight_transfer_config = SimpleNamespace(backend="nccl")
    with pytest.raises(RuntimeError, match="abort support"):
        activation._install_transfer_guard(context)
    worker._abort_ple_update = Mock()
    with pytest.raises(RuntimeError, match="drain_pending"):
        activation._install_transfer_guard(context)
    assert not hasattr(model, "_hcu_ple_weight_update")
    engine.drain_pending = Mock()
    with pytest.raises(RuntimeError, match="dispatch checks"):
        activation._install_transfer_guard(context)
    config.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    worker._check_graph_dispatch = Mock()
    worker._start_weight_update = Mock()
    worker.update_weights = Mock()
    worker.finish_weight_update = Mock()
    worker.reload_weights = Mock()
    for backend in ("nccl", "ipc"):
        config.weight_transfer_config = SimpleNamespace(backend=backend)
        assert activation._uses_checkpoint_transfer(context)
        activation._install_transfer_guard(context)
    config.model_config.quantization = "other"
    assert not activation._uses_checkpoint_transfer(context)
    draft = torch.nn.Module()
    config.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(quantization=candidate.NAME)
    )
    engine.supports_draft_weight_update = True
    worker.get_draft_model = lambda: draft
    assert activation._uses_checkpoint_transfer(context)
    activation._install_transfer_guard(context)
    assert draft._hcu_ple_weight_update is not model._hcu_ple_weight_update
    foreign = model._hcu_ple_weight_update = Mock()
    with pytest.raises(RuntimeError, match="another owner"):
        candidate.install_transfer_guard(model)
    assert model._hcu_ple_weight_update is foreign


def test_reject_kernel_reload_before_mutation(monkeypatch):
    method = object.__new__(candidate.MiniMaxM2ChannelMethod)
    parent_check = Mock()
    monkeypatch.setattr(
        candidate.CompressedTensorsW8A8Fp8MoEMethod, "validate_weight_update",
        parent_check, raising=False,
    )
    layer = object()
    with pytest.raises(RuntimeError, match="requires checkpoint reload"):
        method.validate_weight_update(layer, operation="kernel_reload")
    parent_check.assert_not_called()
    with pytest.raises(RuntimeError, match="guarded Adapter Worker"):
        method.validate_weight_update(layer, operation="checkpoint_reload")
    parent_check.assert_not_called()
    token = candidate._RELOAD_LAYERS.set(frozenset([layer]))
    try:
        method.validate_weight_update(layer, operation="checkpoint_reload")
    finally:
        candidate._RELOAD_LAYERS.reset(token)
    parent_check.assert_called_once_with(layer, operation="checkpoint_reload")


@pytest.mark.parametrize("override", [True, False])
def test_nccl_drains_after_router_error_and_restores_loader(override):
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    writes = []

    class Model:
        def load_weights(self, name):
            writes.append(name)
            if name == "duplicate":
                raise ValueError("duplicate gate")
            return {name}

    model = Model()
    if override:
        model.load_weights = model.load_weights
    original = model.load_weights
    received = []
    with pytest.raises(RuntimeError, match="duplicate gate"):
        with activation._drain_broadcasts(model):
            load = model.load_weights
            for name in ("gate", "duplicate", "next"):
                received.append(name)
                assert load(name) == ({"gate"} if name == "gate" else set())
    assert received == ["gate", "duplicate", "next"]
    assert writes == ["gate", "duplicate"]
    assert model.load_weights == original
    assert ("load_weights" in vars(model)) == override


@pytest.mark.parametrize("backend", ["nccl", "ipc"])
@pytest.mark.parametrize("stage", ["start", "receive", "finish"])
@pytest.mark.parametrize("rank", [0, 1])
def test_transfer_peer_failure_allows_full_retry(monkeypatch, backend, stage, rank):
    import sys
    from contextlib import nullcontext

    from vllm import config
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    group = SimpleNamespace(cpu_group=object(), world_size=2, rank_in_group=rank)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state",
                        SimpleNamespace(get_world_group=lambda: group))
    parallel = SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=2,
                               world_size=2, distributed_executor_backend="mp")
    guard = SimpleNamespace(ready=True, pending_dispatch=False)
    model = SimpleNamespace(load_weights=Mock())
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(weight_transfer_config=SimpleNamespace(backend=backend)),
        weight_transfer_engine=SimpleNamespace(model=model),
        _weight_update_is_draft=False, _weight_update_active=False, _ple_update=None,
    )

    monkeypatch.setattr(config, "set_current_vllm_config", lambda _: nullcontext(), raising=False)

    def fail_local():
        if current == stage and rank == 0:
            raise ValueError("local error")

    def start(is_draft=False):
        assert not worker._weight_update_active
        worker._weight_update_active = True
        worker._ple_update = guard
        fail_local()

    def clear():
        worker._weight_update_active = False
        worker._ple_update = None

    def finish():
        clear()
        guard.ready = True
        fail_local()

    def vote(tensor, *, op, group):
        assert group is not None and op == torch.distributed.ReduceOp.MIN
        if current == stage:
            assert tensor.item() == (0 if rank == 0 else 2)
            tensor.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    worker._start_weight_update = start
    worker.update_weights = lambda _: fail_local()
    worker.finish_weight_update = finish
    worker._abort_ple_update = Mock(side_effect=clear)
    activation._guard_receives(worker, {"target": guard}, parallel)
    calls = [("start", worker._start_weight_update), ("receive", lambda: worker.update_weights({})),
             ("finish", worker.finish_weight_update)]
    for current, call in calls:
        if current == stage:
            with pytest.raises(RuntimeError, match="rank 0") if rank else nullcontext():
                call()
            break
        call()
    assert not guard.ready and guard.pending_dispatch
    assert not worker._weight_update_active and worker._ple_update is None
    assert worker._abort_ple_update.call_count == int(stage != "finish")
    current = "retry"
    for _, call in calls:
        call()
    assert guard.ready and not worker._weight_update_active


@pytest.mark.parametrize("transfer", [False, True])
@pytest.mark.parametrize("missing", ["bias", "gate", "duplicate"])
@torch.no_grad()
def test_worker_checkpoint_reload_validates_router_and_recovers(transfer, missing):
    from vllm.model_executor.model_loader.reload import layerwise
    from hcu_vllm_das.quantization import minimax_m2_activation as activation

    def copy(param, loaded_weight):
        param.copy_(loaded_weight)

    model = torch.nn.Module()
    model.gate = torch.nn.Linear(1, 256, bias=False)
    model.gate.weight.weight_loader = copy
    model.e_score_correction_bias = torch.nn.Parameter(torch.zeros(256))
    model.e_score_correction_bias.weight_loader = copy
    layerwise.record_metadata_for_reloading(model)
    method = object.__new__(candidate.MiniMaxM2ChannelMethod)

    def load(rows):
        for name, value in rows:
            param = model.gate.weight if name == "gate" else model.e_score_correction_bias
            param.weight_loader(param, value)

    model.load_weights = load

    def reload(rows):
        assert model in candidate._RELOAD_LAYERS.get()
        layerwise.initialize_layerwise_reload(model)
        model.load_weights(rows)
        layerwise.finalize_layerwise_reload(model, SimpleNamespace())

    config = SimpleNamespace(
        model_config=SimpleNamespace(quantization=candidate.NAME),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        weight_transfer_config=SimpleNamespace(backend="nccl") if transfer else None,
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(get_model=lambda: model),
        weight_transfer_engine=(
            SimpleNamespace(model=model, drain_pending=Mock()) if transfer else None
        ),
        _abort_ple_update=Mock(), _check_graph_dispatch=Mock(), _start_weight_update=Mock(),
        update_weights=Mock(), finish_weight_update=Mock(), reload_weights=reload,
    )
    activation._install_transfer_guard(SimpleNamespace(worker=worker, vllm_config=config))
    gate = torch.arange(256).float().view(-1, 1) * 0.01
    bias = torch.zeros(256)
    bias[:8] = 2
    rows = [("gate", gate), ("bias", bias)]
    bad = [row for row in rows if row[0] != missing]
    if missing == "duplicate":
        bad.append(("gate", -gate))
    with pytest.raises(RuntimeError, match="routing bias|resending|duplicate"):
        worker.reload_weights(bad)
    assert model.load_weights is load and not candidate._RELOAD_LAYERS.get()
    assert model.e_score_correction_bias.weight_loader is copy
    with pytest.raises(RuntimeError, match="before serving"):
        worker._check_graph_dispatch()
    worker.reload_weights(rows)
    worker._check_graph_dispatch()
    scores = model.gate.weight[:, 0].sigmoid() + model.e_score_correction_bias
    assert scores.topk(8).indices.tolist() == list(range(7, -1, -1))
    assert model.load_weights is load and not candidate._RELOAD_LAYERS.get()
    with pytest.raises(RuntimeError, match="guarded Adapter Worker"):
        method.validate_weight_update(model, operation="checkpoint_reload")


@torch.no_grad()
def test_abort_records_materialized_projection_before_reset():
    from vllm.model_executor.model_loader.reload import layerwise

    model = torch.nn.Module()
    model.projection = torch.nn.Parameter(torch.ones(3, 1))

    fail = True

    def load(param, loaded_weight, loaded_shard_id):
        if fail and loaded_shard_id == 1 and param is model.projection and not param.is_meta:
            raise RuntimeError("materialized shard failed")
        param[loaded_shard_id].copy_(loaded_weight)

    model.projection.weight_loader = load
    layerwise.record_metadata_for_reloading(model)
    candidate.install_transfer_guard(model)
    hook = model._hcu_ple_weight_update
    layerwise.initialize_layerwise_reload(model)
    hook("start")
    with pytest.raises(RuntimeError, match="materialized shard failed"):
        for shard in range(3):
            model.projection.weight_loader(model.projection, torch.tensor([2.0]), shard)
    hook("abort")
    fail = False
    layerwise.initialize_layerwise_reload(model)
    hook("start")
    with pytest.raises(RuntimeError, match="resending"):
        hook("validate")
    hook("abort")
    layerwise.initialize_layerwise_reload(model)
    hook("start")
    for shard in range(3):
        model.projection.weight_loader(model.projection, torch.tensor([3.0]), shard)
    hook("validate")
    layerwise.finalize_layerwise_reload(model, SimpleNamespace())
    hook("end")
    assert model.projection.tolist() == [[3.0]] * 3
