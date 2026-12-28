import pytest
import torch

from tests.fixtures.vision_rotary import require_rotary_kernel
from vllm_hcu.ops.vision_strided_rotary import vision_strided_rotary

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.fixture(scope="module")
def apply_rotary():
    rotary = require_rotary_kernel()
    if not callable(getattr(rotary, "apply_rotary", None)):
        pytest.skip("FlashAttention apply_rotary reference is unavailable")
    return rotary.apply_rotary


@pytest.mark.parametrize("tile8", [False, True])
@pytest.mark.parametrize("rows", [1, 7, 1024, 8192, 65536, 262144, 393216])
def test_installed_rotary_bitwise_equal_and_preserves_inputs(
    monkeypatch, tile8, rows, apply_rotary
):
    monkeypatch.setenv("VLLM_HCU_VISION_ROPE_TILE8", "1" if tile8 else "0")
    qkv = torch.randn(rows, 1, 3456, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(rows, 36, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    qk = qkv.view(rows, 3, 16, 72)[:, :2].permute(1, 0, 2, 3)
    reference = apply_rotary(qk.contiguous(), cos, sin, interleaved=False)
    version = qkv._version
    result = vision_strided_rotary(qkv, cos, sin)
    assert torch.equal(result.view(torch.int16), reference.view(torch.int16))
    assert qkv._version == version
    assert result.is_contiguous()
    assert result.untyped_storage().data_ptr() != qkv.untyped_storage().data_ptr()


@pytest.mark.parametrize("tile8", [False, True])
def test_changed_input_graph_compile_and_audit(monkeypatch, tile8, apply_rotary):
    monkeypatch.setenv("VLLM_HCU_VISION_ROPE_TILE8", "1" if tile8 else "0")
    qkv = torch.randn(8192, 1, 3456, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(8192, 36, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    for _ in range(3):
        vision_strided_rotary(qkv, cos, sin)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = vision_strided_rotary(qkv, cos, sin)
    qkv.normal_()
    cos.normal_()
    sin.normal_()
    graph.replay()
    qk = qkv.view(8192, 3, 16, 72)[:, :2].permute(1, 0, 2, 3)
    reference = apply_rotary(qk.contiguous(), cos, sin, interleaved=False)
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), reference.view(torch.int16))
    compiled = torch.compile(vision_strided_rotary, backend="eager", fullgraph=True)
    assert torch.equal(
        compiled(qkv, cos, sin).view(torch.int16), reference.view(torch.int16)
    )
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE_AUDIT", "1")
    assert torch.equal(
        vision_strided_rotary(qkv, cos, sin).view(torch.int16),
        reference.view(torch.int16),
    )
