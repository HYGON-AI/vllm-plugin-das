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
def test_cached_native_weight_identity_survives_dispatch(inference):
    from contextlib import nullcontext
    from vllm_hcu.ops.vision_padded_linear import _padded_weight

    with torch.inference_mode() if inference else nullcontext():
        w = torch.randint(-127, 128, (1152, 4304), device="cuda", dtype=torch.int8)
        ws = torch.ones(1152, device="cuda", dtype=torch.float32) * 0.01
        q = torch.zeros(8, 1, 4352, device="cuda", dtype=torch.int8)
        scale = torch.ones(8, 1, 1, device="cuda", dtype=torch.float32) * 0.01
        _padded_weight.cache_clear()
        for _ in range(3):
            vision_padded_linear(q, scale, w, ws)
        info = _padded_weight.cache_info()
        assert info.misses == 1 and info.hits == 2 and info.currsize == 1
        assert w.shape == (1152, 4304) and w.is_contiguous()
        _padded_weight.cache_clear()
