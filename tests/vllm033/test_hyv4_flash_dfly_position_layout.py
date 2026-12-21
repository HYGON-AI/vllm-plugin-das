# SPDX-License-Identifier: Apache-2.0
"""CPU regression for the actual DFly query call's varying M-RoPE width.

Model/capture boundaries are explicit doubles; this does not qualify HIP Graph.
"""

from __future__ import annotations

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


SOURCE = (Path(__file__).resolve().parents[2] / "adapter_extension/src/hcu_vllm_das"
          / "models/hy_v4_flash/dfly_speculator.py")


def query_method():
    tree = ast.parse(SOURCE.read_text())
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "HYV4DFlySpeculator")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_run_query_model")
    sizing = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_dfly_padded_batch")
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), sizing, method], type_ignores=[])
    scope = {"set_forward_context": lambda *a, **k: nullcontext(),
             "CUDAGraphMode": NS(PIECEWISE="piecewise"),
             "BatchDescriptor": NS}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), scope)
    return scope[method.name]


@pytest.mark.parametrize("capacity", [64, 96, 192])
@pytest.mark.parametrize("mode", ["none", "piecewise", "full"])
@pytest.mark.parametrize("mrope", [False, True])
def test_positions_match_dynamic_contiguous_graph_contract(capacity, mode, mrope):
    observed = []

    def query(**inputs):
        positions = inputs["positions"]
        count = inputs["input_ids"].numel()
        assert positions.is_contiguous()
        if mrope:
            # Same relation as the failing Inductor input guard (3, s18),
            # stride (s18, 1), observed at count=78 with capacity=96.
            assert positions.shape == (3, count)
            assert positions.stride() == (count, 1)
            expected = instance.mrope_positions[:, :count]
        else:
            expected = instance.input_buffers.positions[:count]
        torch.testing.assert_close(positions, expected, rtol=0, atol=0)
        observed.append(positions.clone())

    instance = NS(
        query_model=query, num_query_per_req=6, max_num_reqs=capacity // 6,
        input_buffers=NS(positions=torch.arange(capacity), input_ids=torch.arange(capacity),
                         is_padding=torch.zeros(capacity, dtype=torch.bool)),
        mrope_positions=torch.arange(3 * capacity).reshape(3, capacity) if mrope else None,
        target_hidden_states=torch.zeros(capacity // 6, 7), active_requests=torch.ones(capacity // 6),
        _draft_vllm_config=object(),
        cudagraph_manager=NS(run_pw_graph=lambda model, inputs: model(**inputs)),
    )
    call = query_method()
    query_capacity = capacity // 6 * 6
    for count in (query_capacity, query_capacity - 18, 6, query_capacity - 6):
        call(instance, count, None, None, mode)
        if mrope:
            instance.mrope_positions.add_(1000)
        else:
            instance.input_buffers.positions.add_(1000)
    assert len(observed) == 4
    assert observed[-1].min() >= 3000
