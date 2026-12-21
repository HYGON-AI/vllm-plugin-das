from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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


@pytest.mark.parametrize("reload", [False, True])
def test_kernel_retry_does_not_repack_or_publish_incomplete_state(monkeypatch, reload):
    from vllm.model_executor.model_loader.reload import layerwise

    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    layer = SimpleNamespace(
        **{name: object() for name in names},
        expert_map=None, apply_router_weight_on_input=False,
        _expert_routing_tables=lambda: None,
    )
    layer.register_parameter = lambda name, value: setattr(layer, name, value)
    owners = {name: object() if reload else getattr(layer, name) for name in names}
    info = SimpleNamespace(kernel_tensors=(owners, {}) if reload else None)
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
        prepared=None, moe=None, experts_cls=None, fp8_backend=None,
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
    method.validate_weight_update(layer, operation="checkpoint_reload")
    parent_check.assert_called_once_with(layer, operation="checkpoint_reload")
