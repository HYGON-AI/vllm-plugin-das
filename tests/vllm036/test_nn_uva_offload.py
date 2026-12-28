"""NN post-load must not replace Core's UVA-backed weight storage."""

import importlib
import importlib.util

import pytest
import torch


METHODS = [
    (module, method)
    for module, method in (
        ("distill_qwen_dense", "DistillNNLinearMethod"),
        ("qwq_dense", "QwQNNMethod"),
    )
    if importlib.util.find_spec("hcu_vllm_das." + module) is not None
]


@pytest.fixture(params=METHODS, ids=lambda value: value[0])
def method(request):
    module, name = request.param
    return getattr(importlib.import_module("hcu_vllm_das." + module), name)()


@pytest.mark.parametrize("shape", [(24, 16), (32, 16), (16, 32)])
@pytest.mark.parametrize("batch_shape", [(3,), (2, 3)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_uva_storage_layout_dispatch_values_and_reload(
    method, monkeypatch, shape, batch_shape, with_bias
):
    from vllm.model_executor.parameter import ModelWeightParameter

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    generator = torch.Generator().manual_seed(42)
    checkpoint = torch.randn(*shape, dtype=torch.bfloat16, generator=generator)
    backing = torch.empty(shape[0] + 1, shape[1], dtype=torch.bfloat16)
    backing[1:].copy_(checkpoint)
    weight = ModelWeightParameter(
        data=backing[1:], input_dim=1, output_dim=0,
        weight_loader=lambda parameter, loaded: parameter.data.copy_(loaded),
    )
    weight._vllm_is_uva_offloaded = True
    layer = torch.nn.Module()
    layer.register_parameter("weight", weight)
    storage = weight.untyped_storage()
    pointer = weight.data_ptr()
    stride = weight.stride()
    offset = weight.storage_offset()
    core_gemm = method._gemm_impl
    inputs = torch.randn(*batch_shape, shape[1], dtype=torch.bfloat16, generator=generator)
    bias = torch.randn(shape[0], dtype=torch.bfloat16, generator=generator) if with_bias else None

    for values in (checkpoint, torch.randn_like(checkpoint)):
        weight.weight_loader(weight, values)
        method.process_weights_after_loading(layer)
        assert layer.weight is weight
        assert weight._vllm_is_uva_offloaded is True
        assert weight.untyped_storage() is storage
        assert weight.data_ptr() == pointer
        assert weight.stride() == stride
        assert weight.storage_offset() == offset
        assert (weight.input_dim, weight.output_dim) == (1, 0)
        assert not getattr(weight, "_hcu_qwen2_nn_layout", False)
        assert method._gemm_impl is core_gemm
        torch.testing.assert_close(weight, values, rtol=0, atol=0)
        torch.testing.assert_close(backing[1:], values, rtol=0, atol=0)
        torch.testing.assert_close(
            method.apply(layer, inputs, bias),
            torch.nn.functional.linear(inputs, values, bias),
            rtol=0.02, atol=0.03125,
        )


def test_uva_storage_survives_real_core_device_loading_context(method, monkeypatch):
    from vllm.model_executor.model_loader import utils as core

    monkeypatch.setattr(core, "is_pin_memory_available", lambda: False)
    remaps = []

    def remap(tensor):
        remaps.append(tensor)
        return tensor

    monkeypatch.setattr(core.current_platform, "get_accelerator_view_from_cpu_tensor", remap)
    layer = torch.nn.Module()
    weight = torch.nn.Parameter(torch.empty(24, 16, dtype=torch.bfloat16, device="meta"))
    weight._vllm_is_uva_offloaded = True
    layer.register_parameter("weight", weight)
    storage = weight.untyped_storage()
    stride = weight.stride()
    core_gemm = method._gemm_impl
    for attempt in range(2):
        with core.device_loading_context(layer, torch.device("meta")):
            method.process_weights_after_loading(layer)
        assert layer.weight is weight
        assert weight._vllm_is_uva_offloaded is True
        assert weight.untyped_storage() is storage
        assert weight.stride() == stride
        assert not getattr(weight, "_hcu_qwen2_nn_layout", False)
        assert method._gemm_impl is core_gemm
    assert remaps == []


@pytest.mark.parametrize("offload_marker", [None, False])
def test_non_uva_weights_still_use_nn_layout(method, offload_marker):
    layer = torch.nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
    if offload_marker is not None:
        layer.weight._vllm_is_uva_offloaded = offload_marker
    weight = layer.weight
    storage = weight.untyped_storage()
    values = weight.detach().clone()
    method.process_weights_after_loading(layer)
    assert layer.weight is weight
    assert weight.untyped_storage() is not storage
    assert weight.stride() == (1, 24)
    assert weight._hcu_qwen2_nn_layout is True
    assert not getattr(weight, "_vllm_is_uva_offloaded", False)
    torch.testing.assert_close(weight, values, rtol=0, atol=0)
