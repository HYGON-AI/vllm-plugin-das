# SPDX-License-Identifier: Apache-2.0
"""Numerical and graph regression checks for native W4A8 route preparation."""

import pytest

pytestmark = pytest.mark.hcu


@pytest.fixture(scope="module")
def backend():
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("HCU required")
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import _unique_padded_route_ids
    from hcu_vllm_das.models.hy_v4_flash.w4a8_route_prepare import prepare_native_w4a8_routes

    from functools import partial
    return torch, partial(prepare_native_w4a8_routes, experts=512), _unique_padded_route_ids


def inputs(torch, rows, dtype, strided):
    torch.manual_seed(20261204 + rows)
    stride = 2 if strided else 1
    x = torch.randn(rows, 1536 * stride, device="cuda", dtype=torch.bfloat16)[:, ::stride]
    weights = torch.rand(rows, 16 * stride, device="cuda")[:, ::stride]
    ids = ((torch.arange(16, device="cuda")[None, :] +
            torch.randint(0, 512, (rows, 1), device="cuda")) % 512).to(dtype)
    ids = ids.gather(1, torch.rand(rows, 16, device="cuda").argsort(1))
    padded = torch.rand(rows, 16, device="cuda") < .3
    padded[0] = True
    if rows > 1:
        ids[1] = torch.arange(16, device="cuda", dtype=dtype)
        padded[1, ::2] = False
        padded[1, 1::2] = True
    if rows > 2:
        padded[2] = False
        weights[2] = 0
    ids.masked_fill_(padded, -1)
    weights.masked_fill_(padded, float("nan"))
    x[0] = float("nan")
    if strided:
        storage = torch.empty(rows, 32, device="cuda", dtype=dtype)
        storage[:, ::2] = ids
        ids = storage[:, ::2]
    return x, weights, ids


def reference(backend, x, weights, ids):
    torch, _, unique_padded_route_ids = backend
    valid = ids >= 0
    active = (valid & (weights != 0)).any(1, keepdim=True)
    return (torch.where(active, x, 0), torch.where(valid, weights, 0),
            unique_padded_route_ids(ids), active)


def check(torch, actual, expected, source_ids):
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    routes = actual[2]
    ordered = routes.sort(1).values
    assert bool((ordered[:, 1:] != ordered[:, :-1]).all())
    valid = source_ids >= 0
    assert torch.equal(routes[valid].long(), source_ids[valid].long())


@pytest.mark.parametrize("rows", [1, 6, 16, 48, 64, 128, 129, 256, 1024, 8192])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("strided", [False, True])
def test_route_prepare_matches_torch_padding_contract(backend, rows, dtype, strided):
    torch, prepare_routes, _ = backend
    x, weights, ids = inputs(torch, rows, getattr(torch, dtype), strided)
    check(torch, prepare_routes(x, weights, ids), reference(backend, x, weights, ids), ids)


@pytest.mark.parametrize("rows", [1, 128, 129, 513])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_validation_covers_strided_padding_and_inactive_rows(backend, rows, dtype):
    from hcu_vllm_das.models.hy_v4_flash.w4a8_route_prepare import _launch

    torch, _, _ = backend
    x, weights, ids = inputs(torch, rows, getattr(torch, dtype), True)
    ids.fill_(-1)
    weights.zero_()
    for experts in (16, 137, 512):
        ids[-1, -1] = experts - 1
        _, ok = _launch(x, weights, ids, experts)
        assert ok.item()
        for bad in (-2, experts, 2**32 if dtype == "int64" else 2**30):
            ids[-1, -1] = bad
            result, ok = _launch(x, weights, ids, experts)
            assert not ok.item()
            assert torch.all((result[2] >= 0) & (result[2] < experts)).item()
        ids[-1, -1] = -1


@pytest.mark.parametrize("rows", [6, 64, 129])
def test_route_prepare_graph_reads_changed_padding_and_values(backend, rows):
    torch, prepare_routes, _ = backend
    x, weights, ids = inputs(torch, rows, torch.int32, False)
    prepare_routes(x, weights, ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = prepare_routes(x, weights, ids)
    graph.replay()
    check(torch, actual, reference(backend, x, weights, ids), ids)
    ids.copy_((torch.arange(16, device="cuda")[None, :] + 32).expand(rows, -1))
    weights.fill_(1 / 16)
    x.fill_(2)
    graph.replay()
    check(torch, actual, reference(backend, x, weights, ids), ids)
