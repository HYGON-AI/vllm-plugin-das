import pytest
import torch

from vllm_hcu.ops.gelu_quant import gelu_quant_int8, gelu_quant_int8_padded
from vllm_hcu.ops.vision_padded_linear import vision_padded_linear
from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
)


@pytest.mark.parametrize("rows", [1, 1024, 8192, 65536, 262144])
@pytest.mark.parametrize("rank3", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("split", ["0", "1"])
def test_padded_fusion_preserves_quantization_and_native_output(rows, rank3, with_bias, split, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", split)
    shape = (rows, 1, 4304) if rank3 else (rows, 4304)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    bias = (
        torch.randn(4304, device="cuda", dtype=torch.bfloat16) * 0.1
        if with_bias
        else None
    )
    q, s = gelu_quant_int8(x, bias)
    pq, ps = gelu_quant_int8_padded(x, bias)
    assert (
        torch.equal(pq[..., :4304], q)
        and torch.equal(ps, s)
        and pq[..., 4304:].eq(0).all()
    )
    w = torch.randint(-127, 128, (1152, 4304), device="cuda", dtype=torch.int8)
    ws = torch.rand(1152, device="cuda", dtype=torch.float32) * 0.01
    b = torch.randn(1152, device="cuda", dtype=torch.bfloat16) if with_bias else None
    expected = apply_int8_linear(
        x, w, ws, torch.bfloat16, bias=b, x_and_scale_quanted=(q, s)
    )
    actual = vision_padded_linear(pq, ps, w, ws, b)
    assert torch.equal(actual, expected)


def test_padded_full_pipeline_graph_compile_and_weight_invalidation(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1")
    x = torch.randn(1024, 1, 4304, device="cuda", dtype=torch.bfloat16)
    w = torch.randint(-127, 128, (1152, 4304), device="cuda", dtype=torch.int8)
    ws = torch.rand(1152, device="cuda", dtype=torch.float32) * 0.01
    b = torch.randn(1152, device="cuda", dtype=torch.bfloat16)
    fc1_bias = torch.randn(4304, device="cuda", dtype=torch.bfloat16)

    def padded(value):
        q, s = gelu_quant_int8_padded(value, fc1_bias)
        return vision_padded_linear(q, s, w, ws, b)

    def original():
        q, s = gelu_quant_int8(x, fc1_bias)
        return apply_int8_linear(
            x, w, ws, torch.bfloat16, bias=b, x_and_scale_quanted=(q, s)
        )

    for _ in range(3):
        padded(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = padded(x)
    x.normal_()
    graph.replay()
    expected = original()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    compiled = torch.compile(padded, backend="eager", fullgraph=True)
    assert torch.equal(compiled(x), expected)
    w.add_(1)
    assert torch.equal(padded(x), original())


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("route", ["ordinary", "split_residual"])
def test_cached_native_weight_identity_survives_dispatch(inference, loader, route, monkeypatch):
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


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("route", ["ordinary", "split_residual"])
def test_actual_slimquant_triton_postprocess_default_reload_graph(inference, route, monkeypatch):
    """Actual production postprocess, not an artificially preserved loader."""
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
