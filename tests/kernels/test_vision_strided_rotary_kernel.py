# SPDX-License-Identifier: Apache-2.0
"""Check strided and bias-fused vision rotary against FlashAttention."""

from importlib import import_module

import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.fixture(scope="module")
def rotary():
    name = "flash_attn.ops.triton.rotary"
    try:
        module = import_module(name)
    except ModuleNotFoundError as exc:
        # A broken installation or an unrelated missing dependency should fail.
        if exc.name != name and not name.startswith(f"{exc.name}."):
            raise
        pytest.skip(f"optional {name} is unavailable")
    kernel = getattr(module, "rotary_kernel", None)
    if not callable(getattr(kernel, "__getitem__", None)):
        pytest.skip(f"{name} has no launchable rotary_kernel")
    return module


@pytest.fixture(scope="module")
def apply_rotary(rotary):
    if not callable(getattr(rotary, "apply_rotary", None)):
        pytest.skip("FlashAttention apply_rotary reference is unavailable")
    return rotary.apply_rotary


@pytest.fixture(autouse=True, params=["0", "1"], ids=["tile4", "tile8"])
def _tile_size(monkeypatch, request):
    monkeypatch.setenv("VLLM_HCU_VISION_ROPE_TILE8", request.param)


def _inputs(rows, *, with_bias=False):
    qkv = torch.randn(rows, 1, 3456, device="cuda", dtype=torch.bfloat16)
    if with_bias:
        bias = torch.randn(3456, device="cuda", dtype=torch.bfloat16)
    cos = torch.randn(rows, 36, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    return (qkv, bias, cos, sin) if with_bias else (qkv, cos, sin)


def _replay_changed_inputs(kernel, inputs):
    for _ in range(3):
        kernel(*inputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel(*inputs)
    for tensor in inputs:
        tensor.normal_()
    graph.replay()
    torch.cuda.synchronize()
    return captured


def _strided_reference(apply_rotary, qkv, cos, sin):
    qk = qkv.view(-1, 3, 16, 72)[:, :2].permute(1, 0, 2, 3)
    return apply_rotary(qk.contiguous(), cos, sin, interleaved=False)


def _bias_reference(qkv, bias, cos, sin):
    from vllm_hcu.ops.vision_strided_rotary import _rotary_contiguous_output

    biased = qkv + bias
    return (
        _rotary_contiguous_output(biased, cos, sin),
        biased.view(-1, 3, 16, 72)[:, 2].unsqueeze(0),
    )


def _assert_bitwise(actual, expected):
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert actual.is_contiguous()


@pytest.mark.parametrize("rows", [1, 7, 1024, 8192, 65536, 262144, 393216])
def test_installed_rotary_bitwise_equal_and_preserves_inputs(rows, apply_rotary):
    from vllm_hcu.ops.vision_strided_rotary import vision_strided_rotary

    qkv, cos, sin = _inputs(rows)
    reference = _strided_reference(apply_rotary, qkv, cos, sin)
    version = qkv._version
    result = vision_strided_rotary(qkv, cos, sin)
    _assert_bitwise(result, reference)
    assert qkv._version == version
    assert result.untyped_storage().data_ptr() != qkv.untyped_storage().data_ptr()


def test_changed_input_graph_compile_and_audit(monkeypatch, apply_rotary):
    from vllm_hcu.ops.vision_strided_rotary import vision_strided_rotary

    inputs = _inputs(8192)
    captured = _replay_changed_inputs(vision_strided_rotary, inputs)
    reference = _strided_reference(apply_rotary, *inputs)
    _assert_bitwise(captured, reference)
    compiled = torch.compile(vision_strided_rotary, backend="eager", fullgraph=True)
    _assert_bitwise(compiled(*inputs), reference)
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE_AUDIT", "1")
    _assert_bitwise(vision_strided_rotary(*inputs), reference)


@pytest.mark.parametrize("rows", [1, 7, 8192, 65536, 262144, 393216])
def test_bf16_bias_rounding_and_both_outputs_bitwise(rows, rotary):
    from vllm_hcu.ops.vision_bias_rotary import vision_bias_rotary

    inputs = _inputs(rows, with_bias=True)
    expected_qk, expected_v = _bias_reference(*inputs)
    actual_qk, actual_v = vision_bias_rotary(*inputs)
    _assert_bitwise(actual_qk, expected_qk)
    _assert_bitwise(actual_v, expected_v)


def test_compiled_changed_input_graph(rotary):
    from vllm_hcu.ops.vision_bias_rotary import vision_bias_rotary

    inputs = _inputs(8192, with_bias=True)
    captured_qk, captured_v = _replay_changed_inputs(vision_bias_rotary, inputs)
    expected_qk, expected_v = _bias_reference(*inputs)
    _assert_bitwise(captured_qk, expected_qk)
    _assert_bitwise(captured_v, expected_v)
    compiled = torch.compile(vision_bias_rotary, backend="eager", fullgraph=True)
    compiled_qk, compiled_v = compiled(*inputs)
    _assert_bitwise(compiled_qk, expected_qk)
    _assert_bitwise(compiled_v, expected_v)
