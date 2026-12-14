# SPDX-License-Identifier: Apache-2.0
"""Real FC2 loader cases for the isolated HCU process."""
import os

import pytest
import torch


def initialize_hcu():
    # The CI parent disables plugins and may already have registered Core
    # linear layers. Load the real HCU platform before importing either owner.
    os.environ["VLLM_PLUGINS"] = "hcu"
    os.environ["VLLM_HCU_USE_CUSTOM_OPS"] = "1"
    os.environ["VLLM_HCU_USE_CUSTOM_QUANTIZATION_GEMM"] = "1"
    os.environ["VLLM_HCU_USE_FUSED_SILU_MUL_QUANT"] = "1"
    from vllm.platforms import current_platform

    assert type(current_platform).__module__ == "vllm_hcu.platforms.hcu"


def run_case(case, *args):
    with pytest.MonkeyPatch.context() as patch:
        case(*args, monkeypatch=patch)


def cached_native_weight_identity_survives_dispatch(inference, loader, route, monkeypatch):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8, gelu_quant_int8_padded
    from vllm_hcu.ops.vision_padded_linear import vision_padded_linear
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
    from contextlib import nullcontext
    from vllm_hcu.model_executor.layers.linear import RowParallelLinear
    from vllm_hcu.ops.vision_bias_residual import vision_bias_residual
    from vllm_hcu.runtime_compat.base_linear_parameter import install_base_linear_parameter_compat
    from vllm.model_executor import parameter as parameters

    # Real canonical loading implementations; only constructor TP metadata is
    # supplied as the component's actual TP1, without a distributed model.
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
    install_base_linear_parameter_compat(parameters)
    with torch.inference_mode() if inference else nullcontext():
        layer = object.__new__(RowParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.tp_size, layer.tp_rank, layer.is_quantization = 1, 0, True
        data = torch.randint(-20, 21, (1152, 4304), device="cuda", dtype=torch.int8)
        w = (parameters.RowvLLMParameter(data=data, input_dim=1, weight_loader=layer.weight_loader_v2)
             if loader == "weight_loader_v2" else torch.nn.Parameter(data, requires_grad=False))
        if loader == "weight_loader":w.weight_loader = layer.weight_loader
        load = w.weight_loader
        assert load.__self__ is layer and load.__func__ is getattr(RowParallelLinear, loader)
        load(w, w.clone())
        ws = torch.ones(1152, device="cuda", dtype=torch.float32) * .01
        x = torch.randn(8, 1, 4304, device="cuda", dtype=torch.bfloat16)
        fc1_bias = torch.randn(4304, device="cuda", dtype=torch.bfloat16) * .1
        fc2_bias = torch.randn(1152, device="cuda", dtype=torch.bfloat16) * .1
        residual = torch.randn(8, 1, 1152, device="cuda", dtype=torch.bfloat16)
        def padded():
            q, scale = gelu_quant_int8_padded(x, fc1_bias)
            raw = vision_padded_linear(q, scale, w, ws, fc2_bias if route == "ordinary" else None)
            return raw if route == "ordinary" else vision_bias_residual(raw, fc2_bias, residual)
        def reference():
            pair = gelu_quant_int8(x, fc1_bias)
            raw = apply_int8_linear(x, w, ws, torch.bfloat16,
                bias=fc2_bias if route == "ordinary" else None, x_and_scale_quanted=pair)
            return raw if route == "ordinary" else ((raw + fc2_bias).bfloat16() + residual).bfloat16()
        before = padded().clone()
        for _ in range(2):padded()
        cached = w._vllm_hcu_vision_padded_cache["padded"]
        pointer, weight_pointer = cached.data_ptr(), w.data_ptr()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):captured = padded()
        load(w, torch.full_like(w, 2))
        assert w.data_ptr() == weight_pointer and cached.data_ptr() == pointer
        assert cached[:, :4304].eq(2).all() and cached[:, 4304:].eq(0).all()
        graph.replay()
        expected = reference()
        torch.cuda.synchronize()
        assert not torch.equal(before, expected), "reload fixture must actually change outputs"
        assert torch.equal(captured, expected) and torch.equal(padded(), expected)



def actual_slimquant_triton_postprocess_default_reload_graph(inference, route, monkeypatch):
    """Actual production postprocess, not an artificially preserved loader."""
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8, gelu_quant_int8_padded
    from vllm_hcu.ops.vision_padded_linear import vision_padded_linear
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
    from contextlib import nullcontext
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.model_executor import parameter as parameters
    from vllm_hcu.model_executor.layers.linear import RowParallelLinear
    from vllm_hcu.model_executor.layers.quantization.slimquant_w4a8 import (
        SlimQuantW4A8Int8LinearMethod, CompressedTensorsW8A8Int8,
    )
    from vllm_hcu.patch.worker.op_opt import patch_compressed_tensors_w8a8_int8 as patch
    from vllm_hcu.ops.vision_bias_residual import vision_bias_residual
    from vllm_hcu.ops import vision_padded_linear as padded_module

    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "1" if route == "ordinary" else "0")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "0" if route == "ordinary" else "1")
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
    # Real patch installation/constructor/selector/processing: no guard or op mocks.
    patch.apply()
    with torch.inference_mode() if inference else nullcontext():
        layer = object.__new__(RowParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.tp_size, layer.tp_rank, layer.is_quantization = 1, 0, True
        layer.params_dtype = torch.bfloat16
        layer.scheme = CompressedTensorsW8A8Int8(QuantizationStrategy.CHANNEL, False, True)
        layer.quant_method = SlimQuantW4A8Int8LinearMethod(None)
        with torch.device("cuda"):
            layer.quant_method.create_weights(layer, 4304, [1152], 4304, 1152,
                torch.bfloat16, weight_loader=layer.weight_loader)
        assert type(layer.scheme.kernel) is TritonInt8ScaledMMLinearKernel
        previous = layer.weight
        assert previous.weight_loader.__self__ is layer
        initial = torch.randint(-20,21,previous.shape,device="cuda",dtype=torch.int8)
        previous.weight_loader(previous,initial)
        layer.weight_scale.data.fill_(.01)
        layer.quant_method.process_weights_after_loading(layer)
        w=layer.weight
        assert type(w) is torch.nn.Parameter and w is not previous
        assert type(w.weight_loader) is padded_module._TrackedDefaultWeightLoader
        assert w.weight_loader.attribute_was_missing and w.weight_loader.original is default_weight_loader
        assert padded_module.loader_tracked(w)
        x=torch.randn(8,1,4304,device="cuda",dtype=torch.bfloat16)
        b1=torch.randn(4304,device="cuda",dtype=torch.bfloat16)*.1
        b2=torch.randn(1152,device="cuda",dtype=torch.bfloat16)*.1
        residual=torch.randn(8,1,1152,device="cuda",dtype=torch.bfloat16)
        def padded():
            pair=gelu_quant_int8_padded(x,b1)
            raw=vision_padded_linear(*pair,w,layer.weight_scale,b2 if route=="ordinary" else None)
            return raw if route=="ordinary" else vision_bias_residual(raw,b2,residual)
        def reference():
            pair=gelu_quant_int8(x,b1)
            raw=apply_int8_linear(x,w,layer.weight_scale,torch.bfloat16,
                bias=b2 if route=="ordinary" else None,x_and_scale_quanted=pair)
            return raw if route=="ordinary" else ((raw+b2).bfloat16()+residual).bfloat16()
        before=padded().clone()
        assert torch.equal(before,reference())
        cached=w._vllm_hcu_vision_padded_cache["padded"]
        ptr,weight_ptr=cached.data_ptr(),w.data_ptr()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):captured=padded()
        w.weight_loader(w,torch.full_like(w,2))
        assert cached.data_ptr()==ptr and w.data_ptr()==weight_ptr
        assert cached[:,:4304].eq(2).all() and cached[:,4304:].eq(0).all()
        graph.replay();expected=reference();torch.cuda.synchronize()
        assert not torch.equal(before,expected)
        assert torch.equal(captured,expected) and torch.equal(padded(),expected)



def inference_cache_outside_reload_updates_graph(reload_route, route, monkeypatch):
    """Capture first; reload outside inference; replay without an eager refresh."""
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8, gelu_quant_int8_padded
    from vllm_hcu.ops.vision_padded_linear import vision_padded_linear
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
    from tests.fixtures.vision_weight_loader import real_kernel_reload
    from vllm_hcu.model_executor.layers.linear import RowParallelLinear
    from vllm_hcu.ops.vision_bias_residual import vision_bias_residual
    from vllm_hcu.runtime_compat.base_linear_parameter import install_base_linear_parameter_compat
    from vllm.model_executor import parameter as parameters

    monkeypatch.setattr(parameters, 'get_tensor_model_parallel_rank', lambda: 0)
    monkeypatch.setattr(parameters, 'get_tensor_model_parallel_world_size', lambda: 1)
    install_base_linear_parameter_compat(parameters)
    layer = object.__new__(RowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.tp_size, layer.tp_rank, layer.is_quantization = 1, 0, True
    data = torch.ones(1152, 4304, device='cuda', dtype=torch.int8)
    w = (parameters.RowvLLMParameter(data=data, input_dim=1, weight_loader=layer.weight_loader_v2)
         if reload_route == 'weight_loader_v2' else torch.nn.Parameter(data, requires_grad=False))
    if reload_route != 'weight_loader_v2':
        w.weight_loader = layer.weight_loader
    layer.weight = w
    w.weight_loader(w, w.clone())
    model = torch.nn.Sequential(layer)
    reload = real_kernel_reload(monkeypatch, model)
    x = torch.randn(8, 1, 4304, device='cuda', dtype=torch.bfloat16)
    ws = torch.full((1152,), .01, device='cuda', dtype=torch.float32)
    bias = torch.randn(1152, device='cuda', dtype=torch.bfloat16) * .1
    residual = torch.randn(8, 1, 1152, device='cuda', dtype=torch.bfloat16)
    monkeypatch.setenv('VLLM_HCU_VISION_GELU_SPLIT_LAYOUT', '1')

    def padded():
        q, s = gelu_quant_int8_padded(x)
        raw = vision_padded_linear(q, s, w, ws, bias if route == 'ordinary' else None)
        return raw if route == 'ordinary' else vision_bias_residual(raw, bias, residual)

    with torch.inference_mode():
        before = padded().clone()
        for _ in range(2):
            padded()
        cached = w._vllm_hcu_vision_padded_cache['padded']
        pointer, canonical_pointer = cached.data_ptr(), w.data_ptr()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = padded()
    assert cached.is_inference() and not torch.is_inference_mode_enabled()
    # A nonzero stale tail would perturb padded GEMM. Reload must zero all48.
    with torch.inference_mode():
        cached[:, 4304:].fill_(17)
    updated = torch.full_like(w, 2)
    if reload_route == 'kernel_format':
        reload([('0.weight', updated)])
    else:
        w.weight_loader(w, updated)
    assert cached.data_ptr() == pointer and w.data_ptr() == canonical_pointer
    assert cached[:, :4304].eq(2).all() and cached[:, 4304:].eq(0).all()
    graph.replay()
    # Independent original unpadded reference; do not call padded() until the
    # graph's captured buffer has been checked against the changed weight.
    pair = gelu_quant_int8(x)
    raw = apply_int8_linear(x, w, ws, torch.bfloat16,
                           bias=bias if route == 'ordinary' else None, x_and_scale_quanted=pair)
    expected = raw if route == 'ordinary' else ((raw + bias).bfloat16() + residual).bfloat16()
    torch.cuda.synchronize()
    assert not torch.equal(before, expected)
    assert torch.equal(captured, expected)


def sleep_mode_padding_guard(sleep, monkeypatch):
    from types import SimpleNamespace

    import vllm.config
    from vllm_hcu.model_executor.layers.linear import RowParallelLinear
    from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as patch

    config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=sleep))
    with monkeypatch.context() as construction:
        from vllm.model_executor import parameter as parameters

        construction.setattr(parameters, "get_tensor_model_parallel_rank", lambda: 0)
        construction.setattr(parameters, "get_tensor_model_parallel_world_size", lambda: 1)
        construction.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: config)
        layer = RowParallelLinear(
            4304, 1152, disable_tp=True, return_bias=False, params_dtype=torch.bfloat16
        )
    # Exercise the real layer guard after the model config scope has ended.
    layer.quant_method = type(
        "SlimQuantW4A8Int8LinearMethod", (),
        {"__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"},
    )()
    layer.is_quantization = True
    layer.bias = torch.nn.Parameter(torch.zeros(1152, device="cuda", dtype=torch.bfloat16))
    layer.weight_scale = torch.ones(1152, device="cuda")
    mlp = SimpleNamespace(linear_fc2=layer)
    for value in (1, 2):
        data = torch.full((1152, 4304), value, dtype=torch.int8, device="cuda")
        layer.weight = torch.nn.Parameter(torch.empty_like(data), requires_grad=False)
        layer.weight.weight_loader = layer.weight_loader
        layer.weight_loader(layer.weight, data)
        assert patch._supports_padded_fc2(mlp) is (not sleep)
        assert patch._supports_padded_fc2(mlp, require_loader_tracking=False)
