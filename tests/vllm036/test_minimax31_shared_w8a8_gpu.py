# SPDX-License-Identifier: Apache-2.0
"""VERIFY projections must agree with their references at BF16 boundaries."""

from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das.parallel import minimax31_w8a8_fused as fused

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.gfx938,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required"),
]


@pytest.fixture
def device():
    dev = torch.device("cuda", torch.cuda.current_device())
    if not fused.supports_w8a8_fusion(dev):
        pytest.skip("shared VERIFY requires gfx938")
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        yield dev
    stream.synchronize()


def native_reference(q, weight, scales, ws):
    # Stock channelwise hipBLASLt multiplies both FP32 scales first.
    # FP64 gives the exact integer sum even for ragged rows outside _int_mm.
    acc = (q.double() @ weight.double()).float()
    return (acc * (scales * ws.t())).bfloat16()


@pytest.mark.parametrize("rows", [1, 2, 4, 7, 64, 72, 80, 96, 128, 144, 257])
@torch.inference_mode()
def test_shared_verify_matches_reference_on_graph_replay(device, rows):
    from vllm.models.minimax_m3.amd.ops.swiglu_oai import swiglu_oai_split

    rng = torch.Generator(device=device).manual_seed(8002)
    kernel = fused.VerifyTransposeInt8Kernel.__new__(fused.VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    kernel._row_major = True
    kernel.config = SimpleNamespace(input_symmetric=True)
    kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj")

    def projection(width):
        return SimpleNamespace(
            weight=torch.randint(
                -127, 128, (6144, width), dtype=torch.int8, device=device, generator=rng
            ).t(),
            weight_scale=torch.rand((6144, 1), device=device, generator=rng) * 0.0005,
            scheme=SimpleNamespace(kernel=kernel),
            tp_size=1,
            bias=None,
            gather_output=False,
            input_is_parallel=True,
        )

    mlp = SimpleNamespace(
        gate_up_proj=projection(6144),
        down_proj=projection(3072),
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    x = torch.randn((rows, 6144), device=device, generator=rng, dtype=torch.bfloat16)
    assert fused.shared_w8a8_kernels(mlp, x[:0]) is None
    assert fused.shared_w8a8_kernels(mlp, x[:, :-1]) is None
    assert kernel.supports_input(mlp.gate_up_proj, x)
    up, down = fused.shared_w8a8_kernels(mlp, x)

    def reference(layer, inputs):
        from vllm import _custom_ops as ops

        q, scales, _ = ops.scaled_int8_quant(inputs, None, None, symmetric=True)
        return native_reference(q, layer.weight, scales, layer.weight_scale)

    def check(y, count):
        gate = reference(mlp.gate_up_proj, x[:count])
        act = swiglu_oai_split(gate, alpha=1.702, beta=1.0, limit=7.0)
        expected = reference(mlp.down_proj, act)
        assert y.shape == x.shape and y.is_contiguous() and y.dtype == x.dtype
        torch.testing.assert_close(y[:count], expected, rtol=0, atol=0)

    def run():
        gate = fused.project_shared_gate_up(mlp, x, up)
        return fused.project_shared_down(mlp, gate, down)

    check(run(), rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = run()
    x.normal_(generator=rng)
    x[0].zero_()
    graph.replay()
    check(out, min(rows, 80))


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 7, 64, 72, 80, 96, 128, 132, 144, 257])
@pytest.mark.parametrize("width", [8192, 12288], ids=["attention_o", "dense_down"])
@torch.inference_mode()
def test_verify_native_output_on_graph_replay(device, width, rows, monkeypatch):

    rng = torch.Generator(device=device).manual_seed(682)
    kernel = object.__new__(fused.VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    kernel._row_major = True
    kernel.config = SimpleNamespace(input_symmetric=True)
    kernel.layer_param_names = ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj")
    w = torch.randint(-127, 128, (6144, width), dtype=torch.int8, device=device, generator=rng)
    ws = torch.rand((6144, 1), device=device, generator=rng) * 0.005
    from hcu_vllm_das.parallel.minimax31_decode_ops.verify_output import bind_projector

    monkeypatch.setenv("M31_CROSS_VERIFY_LT", "{}")
    projector = bind_projector()
    layer = SimpleNamespace(weight=w.t(), weight_scale=ws, tp_size=1, bias=None,
                            scheme=SimpleNamespace(kernel=kernel))
    x = torch.randn((rows, width), device=device, generator=rng, dtype=torch.bfloat16)
    # Construct a rounding tie on the real GEMM: 2*127**2 + 105*127 + 66 = 45659.
    x[0].zero_()
    x[0, :4] = torch.tensor([127, 127, 105, 66], device=device) / 127
    w[0, :4] = torch.tensor([127, 127, 127, 1], device=device)
    ws[0] = 0.0027
    q, scales = kernel._quantize(x)

    def run():
        if width == 8192:
            # The attention producer already emitted INT8 values and token scales.
            return projector(layer, q, scales)
        return kernel.apply_weights(layer, x)

    def check(out):
        expected = native_reference(q, layer.weight, scales, ws)
        assert out.shape == (rows, 6144) and out.dtype == x.dtype and out.is_contiguous()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    actual = run()
    check(actual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replayed = run()
    x.normal_(generator=rng)
    x[0].zero_()
    ws.mul_(0.5)
    new_q, new_scales = kernel._quantize(x)
    q.copy_(new_q)
    scales.copy_(new_scales)
    graph.replay()
    check(replayed)


@pytest.mark.parametrize("width,rows", [(3072, 15), (6144, 81), (8192, 129), (12288, 128)])
@torch.inference_mode()
def test_default_w8a8_ipc_projection(device, width, rows, monkeypatch):
    """Exercise the target checkpoint loader without offline kernel replacement."""
    from vllm.model_executor.kernels.linear.int8.triton import TritonInt8LinearKernel
    from vllm.model_executor.utils import weights_already_processed

    from hcu_vllm_das.parallel import minimax31_blas as blas
    from hcu_vllm_das.quantization.minimax31 import MiniMax31W8A8LinearMethod
    from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel

    rng = torch.Generator(device=device).manual_seed(682 + rows)
    src = object.__new__(TritonInt8LinearKernel)
    src.config = SimpleNamespace(is_channelwise=True, is_static_input_scheme=False, input_symmetric=True)
    src.layer_param_names = ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj")
    w = torch.randint(-127, 128, (6144, width), dtype=torch.int8, device=device, generator=rng)
    ws = torch.rand((6144, 1), device=device, generator=rng) * 0.005
    layer = SimpleNamespace(weight=w.t(), weight_scale=ws, scheme=SimpleNamespace(kernel=src),
                            tp_size=1, bias=None, logical_widths=[6144], input_size_per_partition=width)
    config = SimpleNamespace(w8a8_backend="hipblaslt_v1", w8a8_fallback="error")
    method = SimpleNamespace(quantization_config=config)
    with weights_already_processed():
        MiniMax31W8A8LinearMethod.process_weights_after_loading(method, layer)
    kernel = layer.scheme.kernel
    assert type(kernel) is MiniMax31HipBlasLtInt8Kernel and kernel.use_plan
    assert w.data_ptr() == layer.weight.data_ptr()
    x = torch.randn((rows, width), device=device, generator=rng, dtype=torch.bfloat16)
    q, qs = fused.VerifyTransposeInt8Kernel._quantize(x)
    expected = native_reference(q, layer.weight, qs, ws)
    calls = []
    native = blas.native_mm

    def record(*args):
        calls.append(args[0].shape)
        return native(*args)

    monkeypatch.setattr(blas, "native_mm", record)
    actual = kernel.apply_weights(layer, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == [(rows, width)]
    if width == 8192:
        from hcu_vllm_das.parallel.minimax31_decode_ops.verify_output import bind_projector

        monkeypatch.setenv("M31_CROSS_VERIFY_LT", "{}")
        torch.testing.assert_close(bind_projector()(layer, q, qs), expected, rtol=0, atol=0)
        assert len(calls) == 2
    from hcu_vllm_das.parallel.minimax31_int8_runtime import select_qualified_int8

    model = SimpleNamespace(named_modules=lambda: [("projection", layer)])
    assert select_qualified_int8(model) == 1
    assert type(layer.scheme.kernel) is fused.VerifyTransposeInt8Kernel
    torch.testing.assert_close(layer.scheme.kernel.apply_weights(layer, x), expected, rtol=0, atol=0)
    layer.scheme.kernel = kernel
    assert select_qualified_int8(model, verify_transpose=False) == 1
    assert type(layer.scheme.kernel) is TritonInt8LinearKernel
    config.w8a8_backend = "triton"
    with weights_already_processed():
        MiniMax31W8A8LinearMethod.process_weights_after_loading(method, layer)
    assert type(layer.scheme.kernel) is TritonInt8LinearKernel


@pytest.mark.parametrize("rows,n", [(112, 9216), (112, 24576), (128, 24576)])
@torch.inference_mode()
def test_native_draft_and_dense_gate_up_preserve_stock_rounding(device, rows, n):
    """Check the unmodified projection shapes too."""
    from lightop._lmslim_native.quantize.quant_ops import hipblaslt_w8a8_channelwise_gemm

    k = 6144
    rng = torch.Generator(device=device).manual_seed(682 + k + rows)
    q = torch.randint(-127, 128, (rows, k), dtype=torch.int8, device=device, generator=rng)
    w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device, generator=rng)
    qs = torch.empty((rows, 1), device=device).uniform_(0.0005, 0.005, generator=rng)
    ws = torch.empty((n, 1), device=device).uniform_(0.0005, 0.005, generator=rng)
    acc = torch._int_mm(w, q.t()).t().float()
    original = (acc * (qs * ws.t())).bfloat16()
    # Ensure this input exposes an accidental epilogue change.
    assert not torch.equal(original, ((acc * qs) * ws.t()).bfloat16())
    ok, out = hipblaslt_w8a8_channelwise_gemm(q, w, qs, ws, rows, n, k, "NT", torch.bfloat16, None)
    assert ok
    torch.testing.assert_close(out.view(rows, n), original, rtol=0, atol=0)


@pytest.mark.parametrize("width,rows", [(3072, 1), (6144, 65), (8192, 128), (12288, 143)])
@torch.inference_mode()
def test_missing_plan_preserves_native_rounding(device, width, rows, monkeypatch):
    from hcu_vllm_das.parallel import minimax31_blas as blas

    monkeypatch.setattr(blas, "_solution", lambda *args: None)
    rng = torch.Generator(device=device).manual_seed(682)
    q = torch.randint(-127, 128, (rows, width), dtype=torch.int8, device=device, generator=rng)
    w = torch.randint(-127, 128, (6144, width), dtype=torch.int8, device=device, generator=rng).t()
    qs = torch.rand(rows, 1, device=device, generator=rng) * 0.005
    ws = torch.rand(6144, 1, device=device, generator=rng) * 0.005
    q[0].zero_()
    q[0, :4] = q.new_tensor([127, 127, 105, 66])
    w[:4, 0] = w.new_tensor([127, 127, 127, 1])
    qs[0] = 1 / 127
    ws[0] = 0.0027
    with pytest.warns(RuntimeWarning, match="No qualified"):
        out = blas.native_mm(q, w, qs, ws)
    torch.testing.assert_close(out, native_reference(q, w, qs, ws), atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        replayed = blas.native_mm(q, w, qs, ws)
    q[-1].zero_()
    graph.replay()
    torch.testing.assert_close(replayed, native_reference(q, w, qs, ws), atol=0, rtol=0)


@torch.inference_mode()
def test_fallback_reuses_one_variant_across_rows(device):
    from hcu_vllm_das.parallel.minimax31_w8a8_direct import _gemm_direct, scaled_mm_row_major

    k = 3072
    q = torch.ones((257, k), dtype=torch.int8, device=device)
    w = torch.ones((6144, k), dtype=torch.int8, device=device).t()
    qs = torch.ones((257, 1), device=device)
    ws = torch.ones((6144, 1), device=device)
    cache = _gemm_direct.device_caches[torch.cuda.current_device()][0]
    before = len(cache)
    for m in (1, 7, 16, 63, 64, 65, 80, 128, 143, 257):
        out = scaled_mm_row_major(q[:m], w, qs[:m], ws)
        assert out.shape == (m, 6144)
        assert (out == k).all().item()
    print(f"MiniMax W8A8 variants for K={k}, 10 row counts: {len(cache) - before} new")
    assert len(cache) - before <= 1


@torch.inference_mode()
def test_large_m_native_submission_failure(device, monkeypatch):
    """Leave the output unwritten and let the installed project() check status."""
    from lightop.minimax31_decode_lt import _library

    from hcu_vllm_das.parallel import minimax31_blas as blas

    q = torch.zeros(6144, 3072, dtype=torch.int8, device=device)
    w = torch.zeros_like(q).t()
    qs = torch.ones(6144, 1, device=device)
    ws = torch.ones_like(qs)
    monkeypatch.setattr(_library(None), "run_plan", lambda *args: 6)
    with pytest.raises(RuntimeError, match="status 6"):
        blas.native_mm(q, w, qs, ws)
