import pytest
import torch


def _supported_device():
    if not torch.cuda.is_available() or not torch.version.hip:
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.gcnArchName.split(":")[0] == "gfx936"


pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(not _supported_device(), reason="requires gfx936 HCU"),
]


@pytest.fixture(scope="module", autouse=True)
def _require_native_library():
    from vllm_hcu.ops.vision_layer_norm_quant import _library_available

    if not _library_available():
        pytest.skip("optional qualified gfx936 vision norm library is unavailable")


@pytest.mark.parametrize("waves", ["0", "1"])
@pytest.mark.parametrize("shape", [(1, 1152), (17, 1, 1152), (1023, 1152), (1024, 1152), (8192, 1, 1152), (262144, 1, 1152)])
@pytest.mark.parametrize("distribution", ["random", "constant", "tiny_variance"])
@torch.inference_mode()
def test_all_gemm_operands_and_bf16_output_bitwise(shape, distribution, waves, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_NORM_WAVES", waves)
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.vision_layer_norm_quant import vision_layer_norm_quant
    torch.manual_seed(20261211)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    if distribution == "constant": x.fill_(.1)
    if distribution == "tiny_variance": x = (x.float() * 1e-5 + .01).bfloat16()
    weight = (torch.randn(1152, device="cuda") * .2 + 1).bfloat16()
    bias = (torch.randn(1152, device="cuda") * .1).bfloat16()
    expected = torch.native_layer_norm(x, [1152], weight, bias, 1e-6)[0]
    eq, es = per_token_quant_int8(expected)
    y, q, scale = vision_layer_norm_quant(x, weight, bias)
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(q, eq) and torch.equal(scale.view(torch.int32), es.view(torch.int32))


@pytest.mark.parametrize("waves", ["0", "1"])
@torch.inference_mode()
def test_graph_replay_changed_input(waves, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_NORM_WAVES", waves)
    from lightop.quant import per_token_quant_int8
    from vllm_hcu.ops.vision_layer_norm_quant import vision_layer_norm_quant
    x = torch.randn(8192, 1, 1152, device="cuda", dtype=torch.bfloat16)
    w, b = torch.ones(1152, device="cuda", dtype=torch.bfloat16), torch.zeros(1152, device="cuda", dtype=torch.bfloat16)
    vision_layer_norm_quant(x, w, b)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): y,q,s=vision_layer_norm_quant(x,w,b)
    x.normal_(); graph.replay()
    expected=torch.native_layer_norm(x,[1152],w,b,1e-6)[0]
    eq,es=per_token_quant_int8(expected)
    torch.cuda.synchronize()
    assert torch.equal(y.view(torch.int16),expected.view(torch.int16))
    assert torch.equal(q,eq) and torch.equal(s.view(torch.int32),es.view(torch.int32))


@pytest.mark.parametrize("waves", ["0", "1"])
@pytest.mark.parametrize("operand", [0, 1, 2], ids=["input", "weight", "bias"])
@pytest.mark.parametrize("offset", [1, 2, 3])
@torch.inference_mode()
def test_unaligned_contiguous_view_graph_replay(monkeypatch, waves, operand, offset):
    from vllm_hcu.ops.vision_layer_norm_quant import vision_layer_norm_quant

    monkeypatch.setenv("VLLM_HCU_VISION_NORM_WAVES", waves)
    args = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for shape in ((1024, 1152), (1152,), (1152,))
    ]
    original = args[operand]
    view = original.new_empty(original.numel() + offset)[offset:].view_as(original)
    args[operand] = view.copy_(original)
    assert view.is_contiguous() and view.data_ptr() % 8 == offset * 2

    def check(actual):
        expected = vision_layer_norm_quant(*(t.clone() for t in args))
        for result, ref in zip(actual, expected):
            assert torch.equal(result.view(torch.uint8), ref.view(torch.uint8))

    check(vision_layer_norm_quant(*args))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = vision_layer_norm_quant(*args)
    view.normal_()
    graph.replay()
    check(outputs)
