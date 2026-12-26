# SPDX-License-Identifier: Apache-2.0
"""MiniMax automatic Lt dispatch and error propagation without HIP devices."""
import ctypes as ct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das.parallel import minimax31_blas as blas


def _library(*, version=1000, status=0, count=1, state=0, workspace=0, solution=27208):
    lib = Mock()
    lib.create_plan.return_value = 55
    lib.plan_count.return_value = 3
    lib.solution_id.side_effect = lambda plan, i: (27278, 27201, 27208)[i]
    lib.solution_workspace.side_effect = lambda plan, i: (0, 4096, 0)[i]

    def set_int(ptr, value):
        ct.cast(ptr, ct.POINTER(ct.c_int))[0] = value
        return 0

    def heuristic(handle, desc, a, b, c, d, pref, requested, result, found):
        assert requested == 1
        result._obj.state = state
        result._obj.workspace = workspace
        set_int(found, count)
        return status

    def read_id(algo, key, value, size, written):
        assert key == 0 and size.value == ct.sizeof(ct.c_int)
        ct.cast(written, ct.POINTER(ct.c_size_t))[0] = size.value
        return set_int(value, solution)

    for name in ("Create", "Destroy", "MatmulDescCreate", "MatmulDescDestroy",
                 "MatmulDescSetAttribute", "MatmulPreferenceCreate", "MatmulPreferenceDestroy",
                 "MatmulPreferenceSetAttribute", "MatrixLayoutCreate", "MatrixLayoutDestroy"):
        getattr(lib, "hipblasLt" + name).return_value = 0
    lib.hipblasLtGetVersion.side_effect = lambda handle, ptr: set_int(ptr, version)
    lib.hipblasLtMatmulAlgoGetHeuristic.side_effect = heuristic
    lib.hipblasLtMatmulAlgoConfigGetAttribute.side_effect = read_id
    return lib


def test_large_m_checks_submission(monkeypatch):
    lib = _library()
    project = Mock(side_effect=RuntimeError("Lt submission failed with status 6"))
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt",
                        SimpleNamespace(_library=lambda _: lib, project=project))
    monkeypatch.setattr(blas, "_solution", blas._solution.__wrapped__)
    q = torch.empty(6144, 3072, dtype=torch.int8, device="meta")
    w = torch.empty_like(q)
    qs, ws = torch.ones(6144, 1, device=q.device), torch.ones(6144, 1, device=q.device)
    # A valid-looking, unwritten tensor used to pass the legacy output guards.
    legacy = Mock(return_value=(True, torch.empty(1, 6144, 6144, dtype=torch.bfloat16, device=q.device)))
    monkeypatch.setitem(sys.modules, "lightop._lmslim_native.quantize.quant_ops",
                        SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=legacy))
    with pytest.raises(RuntimeError, match="status 6"):
        blas.native_mm(q, w.t(), qs, ws)
    legacy.assert_not_called()
    project.assert_called_once()
    assert project.call_args.args[-1] == 27208
    assert lib.hipblasLtMatrixLayoutDestroy.call_count == 4
    lib.destroy_plan.assert_called_once_with(55)


@pytest.mark.parametrize("options", [
    {"version": 2000}, {"status": 7}, {"count": 0}, {"state": 7}, {"workspace": 4096},
    {"solution": 27201}, {"solution": 99999},
])
def test_no_compatible_default(options):
    lib = _library(**options)
    assert blas._select(lib, 97, 8192, 100, 200) is None
    lib.hipblasLtDestroy.assert_called_once()
    lib.destroy_plan.assert_called_once_with(55)


def test_heuristic_error_releases_resources():
    lib = _library(status=6)
    with pytest.raises(RuntimeError, match="status 6"):
        blas._select(lib, 6144, 8192, 100, 200)
    assert lib.hipblasLtMatrixLayoutDestroy.call_count == 4
    lib.hipblasLtMatmulPreferenceDestroy.assert_called_once()
    lib.hipblasLtMatmulDescDestroy.assert_called_once()
    lib.hipblasLtDestroy.assert_called_once()
    lib.destroy_plan.assert_called_once_with(55)


@pytest.mark.parametrize("missing", [
    "Create", "Destroy", "GetVersion",
    "MatmulDescCreate", "MatmulDescDestroy", "MatmulDescSetAttribute",
    "MatmulPreferenceCreate", "MatmulPreferenceDestroy", "MatmulPreferenceSetAttribute",
    "MatrixLayoutCreate", "MatrixLayoutDestroy",
    "MatmulAlgoGetHeuristic", "MatmulAlgoConfigGetAttribute",
])
def test_missing_heuristic_symbol_falls_back_before_allocation(monkeypatch, missing):
    lib = _library()
    create = lib.hipblasLtCreate
    delattr(lib, "hipblasLt" + missing)
    lt = SimpleNamespace(_library=lambda _: lib, project=Mock())
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    monkeypatch.setattr(blas, "_solution", blas._solution.__wrapped__)
    fallback = Mock()
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.parallel.minimax31_w8a8_direct",
                        SimpleNamespace(scaled_mm_row_major=fallback))

    q = torch.empty(97, 3072, dtype=torch.int8, device="meta")
    w = torch.empty(6144, 3072, dtype=torch.int8, device=q.device).t()
    qs = torch.ones(97, 1, device=q.device)
    ws = torch.ones(6144, 1, device=q.device)
    with pytest.warns(RuntimeWarning, match="No qualified hipBLASLt plan"):
        assert blas.native_mm(q, w, qs, ws) is fallback.return_value
    fallback.assert_called_once_with(q, w, qs, ws)
    lt.project.assert_not_called()
    create.assert_not_called()
    lib.destroy_plan.assert_called_once_with(55)
    # Small-row selection only depends on the basic LightOp plan interface.
    assert blas._select(lib, 96, 3072, 100, 200) == 27278


def test_error_inside_available_heuristic_is_not_a_missing_symbol():
    lib = _library()
    lib.hipblasLtMatmulAlgoGetHeuristic.side_effect = AttributeError("query internal error")
    with pytest.raises(AttributeError, match="query internal error"):
        blas._select(lib, 97, 3072, 100, 200)
    lib.hipblasLtDestroy.assert_called_once()
    lib.destroy_plan.assert_called_once_with(55)


@pytest.mark.parametrize("unavailable", [None, OSError("unresolved symbol")])
def test_unavailable_query_entry(unavailable):
    from unittest.mock import PropertyMock

    lib = _library()
    type(lib).hipblasLtMatmulAlgoGetHeuristic = PropertyMock(side_effect=unavailable, return_value=None)
    assert blas._select(lib, 6144, 8192, 100, 200) is None
    lib.hipblasLtCreate.assert_not_called()
    lib.destroy_plan.assert_called_once_with(55)
