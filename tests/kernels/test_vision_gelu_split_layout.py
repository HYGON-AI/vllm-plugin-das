import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
    ),
]


@pytest.mark.parametrize("rows", [1, 17, 8192])
@pytest.mark.parametrize("peak_column", [4095, 4096, 4303])
def test_split_tail_participates_in_quantization_max(monkeypatch, rows, peak_column):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    x = torch.zeros(rows, 4304, dtype=torch.bfloat16, device="cuda")
    x[:, peak_column] = 80
    bias = torch.zeros(4304, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
    eq, es = gelu_quant_int8(x, bias)
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1")
    q, s = gelu_quant_int8(x, bias)
    assert torch.equal(q, eq) and torch.equal(s.view(torch.int32), es.view(torch.int32))


def test_split_graph_replays_changed_input(monkeypatch):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    x = torch.randn(8192, 1, 4304, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(4304, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1")
    gelu_quant_int8(x, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = gelu_quant_int8(x, bias)
    x.normal_()
    graph.replay()
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
    eq, es = gelu_quant_int8(x, bias)
    torch.cuda.synchronize()
    assert torch.equal(q, eq) and torch.equal(s.view(torch.int32), es.view(torch.int32))


def test_all_bf16_bit_patterns_match_original_layout(monkeypatch):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    bits = torch.arange(17 * 4304, device="cuda", dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16).reshape(17, 4304)
    bias = torch.zeros(4304, dtype=torch.bfloat16, device="cuda")
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "0")
    eq, es = gelu_quant_int8(x, bias)
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_SPLIT_LAYOUT", "1")
    q, s = gelu_quant_int8(x, bias)
    assert torch.equal(q, eq) and torch.equal(s.view(torch.int32), es.view(torch.int32))
