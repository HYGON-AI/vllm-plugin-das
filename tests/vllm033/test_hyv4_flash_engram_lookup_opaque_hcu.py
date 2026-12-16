# SPDX-License-Identifier: Apache-2.0
"""UVA byte-copy correctness and compiler/Graph behavior on an assigned HCU."""

import importlib.util
import os
from pathlib import Path
import sys

import pytest
import torch

pytestmark = pytest.mark.hcu


@pytest.fixture(scope="module")
def production():
    assert torch.version.hip and torch.cuda.is_available(), "assigned HIP device required"
    source = Path(os.environ.get("HCU_ENGRAM_LOOKUP_SOURCE", str(
        Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/engram_ops.py")))
    spec = importlib.util.spec_from_file_location("hcu_engram_opaque_candidate", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case(dtype, host, tokens=7, rows=257):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    start = 1023
    torch.manual_seed(20261209)
    table = torch.empty((rows, 96), dtype=dtype, device="cpu" if host else "cuda",
                        pin_memory=host)
    table.copy_(torch.randn(table.shape).to(device=table.device, dtype=dtype))
    view = get_accelerator_view_from_cpu_tensor(table) if host else table
    ids = torch.randint(start - 2, start + rows + 2, (tokens, 16), device="cuda")
    if tokens:
        ids[0, :4] = torch.tensor([-1, start - 1, start, start + rows], device="cuda")
    return table, view, ids, start


def reference(table, ids, start):
    cpu_ids = ids.cpu()
    valid = (cpu_ids >= start) & (cpu_ids < start + table.shape[0])
    result = torch.zeros((*cpu_ids.shape, 192 if table.dtype == torch.bfloat16 else 96),
                         dtype=torch.uint8)
    result[valid] = table.cpu().view(torch.uint8)[cpu_ids[valid] - start]
    return result


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("tokens", [0, 1, 7])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_exact_bytes_including_partition_and_padding(production, dtype, host, tokens, index_dtype):
    table, view, ids, start = case(dtype, host, tokens)
    ids = ids.to(index_dtype)
    output = torch.empty((*ids.shape, 96), dtype=dtype, device="cuda")
    production.lookup_rows(view, ids, output, start, start + table.shape[0])
    assert torch.equal(output.cpu().view(torch.uint8), reference(table, ids, start))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fullgraph_compile_then_graph_replay_reads_live_host_table(production, dtype):
    table, view, ids, start = case(dtype, True)

    def invoke(weight, indices):
        output = torch.empty((*indices.shape, 96), dtype=dtype, device=indices.device)
        production.lookup_rows(weight, indices, output, start, start + weight.shape[0])
        return output

    compiled = torch.compile(invoke, fullgraph=True, dynamic=True)
    for tokens in (3, 19):
        changed = torch.full((tokens, 16), start + 2, dtype=torch.int32, device="cuda")
        result = compiled(view, changed)
        assert torch.equal(result.cpu().view(torch.uint8), reference(table, changed, start))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            compiled(view, ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = compiled(view, ids)
    pointer = output.data_ptr()
    for step in range(3):
        torch.cuda.synchronize()
        table.copy_(torch.full(table.shape, step + 2).to(table.dtype))
        ids.fill_(-1 if step == 1 else start + step)
        graph.replay()
        assert output.data_ptr() == pointer
        assert torch.equal(output.cpu().view(torch.uint8), reference(table, ids, start))


@pytest.mark.parametrize("host", [False, True])
def test_one_dimensional_row_scales(production, host):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    table = torch.arange(17, dtype=torch.bfloat16, device="cpu" if host else "cuda")
    table = table.pin_memory() if host else table
    view = get_accelerator_view_from_cpu_tensor(table) if host else table
    ids = torch.tensor([-1, 1023, 1027, 1039, 1040], dtype=torch.int32, device="cuda")
    output = torch.empty(ids.shape, dtype=table.dtype, device="cuda")
    compiled = torch.compile(production.lookup_rows, fullgraph=True)
    compiled(view, ids, output, 1023, 1040)
    assert torch.equal(output.cpu(), torch.tensor([0, 0, 4, 16, 0], dtype=table.dtype))


def test_fullgraph_does_not_allocate_a_table_sized_gpu_autotune_example(production):
    # The old inline Triton path creates a device example for this entire UVA
    # input. The opaque op needs only the small gathered output on device.
    table, view, ids, start = case(torch.bfloat16, True, rows=699051)
    assert table.numel() * table.element_size() > 128 * 1024**2

    def invoke(weight, indices):
        output = torch.empty((*indices.shape, 96), dtype=weight.dtype, device=indices.device)
        production.lookup_rows(weight, indices, output, start, start + weight.shape[0])
        return output

    graphs = []
    from torch._inductor.compile_fx import compile_fx

    def backend(graph, inputs):
        graphs.append(graph)
        return compile_fx(graph, inputs)

    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = torch.compile(invoke, backend=backend, fullgraph=True)(view, ids)
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - before
    assert len(graphs) == 1
    assert "hcu_hyv4_flash_engram_lookup_rows" in graphs[0].code
    assert peak_extra < 32 * 1024**2, peak_extra
    assert torch.equal(output.cpu().view(torch.uint8), reference(table, ids, start))
    print(f"ENGRAM_UVA_BYTES={table.numel() * table.element_size()} COMPILE_GPU_PEAK_EXTRA={peak_extra}")


def test_fake_full_size_table_has_only_output_mutation(production):
    from torch._subclasses.fake_tensor import FakeTensorMode

    operation = torch.ops.vllm.hcu_hyv4_flash_engram_lookup_rows
    schema = operation.default._schema
    assert [a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write] == ["output"]
    assert not schema.returns
    with FakeTensorMode():
        weight = torch.empty((164994380, 96), dtype=torch.bfloat16, device="cuda")
        indices = torch.empty((8192, 16), dtype=torch.int32, device="cuda")
        output = torch.empty((8192, 16, 96), dtype=torch.bfloat16, device="cuda")
        production.lookup_rows(weight, indices, output, 0, weight.shape[0])
