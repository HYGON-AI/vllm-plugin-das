import pytest
import torch

from vllm_hcu.ops.gelu_quant import gelu_quant_int8, gelu_quant_int8_padded
from vllm_hcu.ops.vision_padded_linear import vision_padded_linear
from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.version.hip, reason="requires HCU"
    ),
]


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



@pytest.fixture(scope="module")
def loader_worker():
    # A spawned process keeps Core and HCU registrations independent and
    # avoids inheriting a live HIP context via fork.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from tests.fixtures.vision_fc2_cases import initialize_hcu, run_case

    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_hcu,
    ) as pool:
        def run(case, *args):
            pool.submit(run_case, case, *args).result(timeout=240)

        yield run


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("loader", ["weight_loader", "weight_loader_v2"])
@pytest.mark.parametrize("route", ["ordinary", "split_residual"])
def test_cached_native_weight_identity_survives_dispatch(
    inference, loader, route, loader_worker,
):
    from tests.fixtures.vision_fc2_cases import cached_native_weight_identity_survives_dispatch

    loader_worker(cached_native_weight_identity_survives_dispatch, inference, loader, route)


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("route", ["ordinary", "split_residual"])
def test_actual_slimquant_triton_postprocess_default_reload_graph(
    inference, route, loader_worker,
):
    from tests.fixtures.vision_fc2_cases import actual_slimquant_triton_postprocess_default_reload_graph

    loader_worker(actual_slimquant_triton_postprocess_default_reload_graph, inference, route)


@pytest.mark.parametrize('reload_route', ['weight_loader', 'weight_loader_v2', 'kernel_format'])
@pytest.mark.parametrize('route', ['ordinary', 'split_residual'])
def test_inference_cache_outside_reload_updates_graph(
    reload_route, route, loader_worker,
):
    from tests.fixtures.vision_fc2_cases import inference_cache_outside_reload_updates_graph

    loader_worker(inference_cache_outside_reload_updates_graph, reload_route, route)


@pytest.mark.parametrize("sleep", [True, False])
def test_sleep_policy_survives_fc2_weight_replacement(loader_worker, sleep):
    from tests.fixtures.vision_fc2_cases import sleep_mode_padding_guard

    loader_worker(sleep_mode_padding_guard, sleep)
