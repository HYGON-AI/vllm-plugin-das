# SPDX-License-Identifier: Apache-2.0
"""Decode launch geometry and feature gates without device allocation."""
import inspect
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.moe.minimax31_ll import MaskedExperts
from hcu_vllm_das.parallel.minimax31_decode_ops import attention_bs128, attention_expanded
from hcu_vllm_das.parallel.minimax31_dspark_decode import DSparkDecodeRuntime
from triton_tmp_dir import minimax31_hisparse_triton as metadata


@pytest.mark.parametrize("requests", [0, -1, True, 1.5, 2**19])
def test_dspark_rejects_invalid_indptr(requests):
    with pytest.raises(ValueError, match="int32"):
        DSparkDecodeRuntime(None, requests=requests, fake_zero_history=True)


def test_default_dspark_batch_and_history():
    assert inspect.signature(DSparkDecodeRuntime).parameters["requests"].default == 16
    with pytest.raises(ValueError, match="history"):
        DSparkDecodeRuntime(None)


@pytest.mark.parametrize("count", [1, 7, 10, 16, 18, 23])
def test_launch_uses_live_batch(monkeypatch, count):
    grids = []

    class Launch:
        def __getitem__(self, grid):
            grids.append(grid)
            return lambda *args, **kwargs: None

    monkeypatch.setattr(metadata, "_prepare_dspark", Launch())
    monkeypatch.setattr(metadata, "_store_dspark_context", Launch())
    prefix = torch.empty(count, dtype=torch.int32)
    positions = torch.empty(count * 8, dtype=torch.int64)
    hidden = torch.empty(count * 8, 512, device="meta")
    metadata.prepare_dspark(prefix, positions, None)
    metadata.store_dspark_context(hidden, hidden, positions, prefix, None, None)
    assert grids == [(count,), (8 * count,)]


@pytest.mark.parametrize("count", [1, 8, 13, 18])
def test_reject_stale_context(count):
    state = SimpleNamespace(requests=count, width=7)
    with pytest.raises(ValueError, match="prefix length"):
        DSparkDecodeRuntime.prepare(state, torch.empty(count + 1))
    with pytest.raises(ValueError, match="context metadata"):
        DSparkDecodeRuntime.update_context(state, [], torch.empty(count * 8), torch.empty(count + 1))
    with pytest.raises(ValueError, match="auxiliary"):
        DSparkDecodeRuntime.update_context(state, [], torch.empty(count * 8), torch.empty(count))


@pytest.mark.parametrize("name", ["prefix", "positions", "accepted"])
def test_dspark_rejects_strided_metadata(name):
    state = SimpleNamespace(requests=2, width=7)
    sliced = torch.arange(32)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        if name == "prefix":
            DSparkDecodeRuntime.prepare(state, sliced[:2])
        else:
            positions = sliced if name == "positions" else sliced.contiguous()
            accepted = sliced[:2] if name == "accepted" else sliced[:2].contiguous()
            DSparkDecodeRuntime.update_context(state, [], positions, accepted)


def test_dspark_rejects_strided_alias_of_internal_positions():
    storage = torch.arange(28)
    state = SimpleNamespace(requests=2, width=7, positions=storage[:14])
    hidden = torch.empty(14, 6144, device="meta")
    with pytest.raises(ValueError, match="stable request"):
        DSparkDecodeRuntime.attend(state, None, 0, storage[::2], hidden)


@pytest.mark.parametrize("rows", [64, 80, 96, 128, 144])
@pytest.mark.parametrize("transposed", [False, True])
def test_qkv_fallback_before_quantization(monkeypatch, rows, transposed):
    import sys

    from hcu_vllm_das.parallel import minimax31_attention_w8a8 as ops
    from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel

    monkeypatch.setitem(sys.modules, "vllm.models.minimax_m3.amd.model", SimpleNamespace(
        fused_allreduce_gemma_rms_norm=lambda x, residual, norm: (x, residual)))
    kernel = object.__new__(MiniMax31HipBlasLtInt8Kernel)
    calls = []
    hidden = torch.empty(rows, 6144, dtype=torch.bfloat16, device="meta")
    decoder = SimpleNamespace(
        input_layernorm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
        self_attn=SimpleNamespace(qkv_proj=None), post_attention_layernorm=None,
        is_moe_layer=False, mlp=lambda x: x,
    )

    def quantize(*args):
        calls.append("quantize")
        return hidden, None, None

    def original(*args):
        calls.append("original")
        return hidden, None

    monkeypatch.setattr(ops, "supports_gemma_quant", lambda *a, verify_rows: verify_rows == rows)
    monkeypatch.setattr(ops, "gemma_rmsnorm_quant", quantize)
    monkeypatch.setattr(kernel, "apply_prequantized_qkv", lambda *a: calls.append("standard"))
    state = SimpleNamespace(
        requests=rows // 8, attend=lambda *a, **kw: hidden,
        qkv_column_major=(lambda *a: calls.append("transposed")) if transposed else None,
    )
    forward = attention_expanded.Verify8Runtime._qkv_forward(state, original, 0, kernel)
    forward(decoder, None, hidden, None)
    if transposed:
        assert calls == ["quantize", "transposed"]
    elif rows in (64, 128):
        assert calls == ["quantize", "standard"]
    else:
        assert calls == ["original"]


@pytest.mark.parametrize("module", [attention_bs128, attention_expanded])
def test_flash_mla_requires_explicit_span_contract(module, monkeypatch):
    monkeypatch.delenv("M31_VERIFY8_ATTN_IMPL", raising=False)
    kwargs = dict(index_native=None, decode_native=None, page_native=None)
    with pytest.raises(ValueError, match="direct spans"):
        module.Verify8Runtime(**kwargs, msa_selector="flash_mla")
    with pytest.raises(ValueError, match="fake_zero_history"):
        module.Verify8Runtime(**kwargs)


@pytest.mark.parametrize("requests", [1, 2, 4, 5, 6])
def test_small_batch_requires_flash_mla_and_full_cache(monkeypatch, requests):
    import sys

    kwargs = dict(index_native=None, decode_native=None, page_native=None,
                  requests=requests, fake_zero_history=True)
    with pytest.raises(ValueError, match="require the FlashMLA selector"):
        attention_expanded.Verify8Runtime(**kwargs)

    monkeypatch.setenv("M31_VERIFY8_ATTN_IMPL", "direct_spans")
    monkeypatch.setenv("M31_FUSE_ATTN_OUTPUT_QUANT", "1")
    ops = SimpleNamespace(Verify8PageSelector=None, msa128_verify8_spans_int8=None)
    monkeypatch.setitem(sys.modules, "flash_mla", SimpleNamespace(cuda=ops))
    with pytest.raises(ValueError, match="cache capacity"):
        attention_expanded.Verify8Runtime(
            **kwargs, msa_selector="flash_mla", host_slots=128 + requests * 148608 - 1)


def test_adaptive_launch_config_is_scoped(monkeypatch):
    workspace = object.__new__(MaskedExperts)
    workspace.gemm = original = object()
    workspace.geometry = (16, 6144, 3072, 1024)
    workspace.gateup = SimpleNamespace(device="cuda:0")
    device = SimpleNamespace(gcnArchName="gfx938:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: device)
    workspace.configure_adaptive_verify(72)
    assert workspace.gemm is original
    assert workspace._verify_gemm_rows == (72,)
    assert workspace._verify_gate_config == {"MODE": 1662, "PERSISTENT_MULTIPLIER": 12}
    assert workspace.verify_gemm_config == {"MODE": 1662, "PERSISTENT_MULTIPLIER": 5}
    for invalid in (0, 9, 136, True):
        with pytest.raises(ValueError, match="row count"):
            workspace.configure_adaptive_verify(invalid)
    device.gcnArchName = "gfx936"
    with pytest.raises(ValueError, match="gfx938"):
        workspace.configure_adaptive_verify(64)


@pytest.mark.parametrize("plans", [{6144: -1}, {6144: True}, {8192: 27123}, {8192: 2**31}, {1: 1}, {"6144": 1}])
def test_verify_plan_validation(plans):
    from hcu_vllm_das.parallel.minimax31_verify_int8 import bind_verify_plans

    assert bind_verify_plans(None, {}, None) == 0
    with pytest.raises(ValueError, match="width or solution"):
        bind_verify_plans(None, plans, "cuda:0")


def test_verify_plan_binding(monkeypatch):
    import sys
    from contextlib import nullcontext

    from hcu_vllm_das.parallel.minimax31_verify_int8 import VerifyTransposeInt8Kernel, bind_verify_plans

    # LightOp probes the installed driver at import time. This CPU test only
    # needs to check stream selection and publication after a successful warmup.
    lt = SimpleNamespace(warmup=None)
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    device = torch.device("cuda:0")
    auxiliary = SimpleNamespace(device=device)
    kernel = object.__new__(VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    layer = SimpleNamespace(scheme=SimpleNamespace(kernel=kernel), weight=SimpleNamespace(shape=(6144, 6144)))
    model = SimpleNamespace(modules=lambda: [None, layer])
    monkeypatch.setattr(VerifyTransposeInt8Kernel, "supports_shape", lambda *args: False)
    with pytest.raises(ValueError, match="layout"):
        bind_verify_plans(model, {6144: 27278}, device)
    with pytest.raises(ValueError, match="No matching"):
        bind_verify_plans(model, {8192: 27278}, device)
    monkeypatch.setattr(VerifyTransposeInt8Kernel, "supports_shape", lambda *args: True)
    with pytest.raises(ValueError, match="different device"):
        bind_verify_plans(model, {6144: 27278}, device, shared_stream=SimpleNamespace(device=torch.device("cuda:1")))
    streams = []
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext(streams.append(s)))

    def fail_on_second_stream(*args):
        if len(streams) == 2:
            raise RuntimeError("unavailable")

    monkeypatch.setattr(lt, "warmup", fail_on_second_stream)
    with pytest.raises(RuntimeError, match="unavailable"):
        bind_verify_plans(model, {6144: 27278}, device, shared_stream=auxiliary)
    assert kernel._verify_solution is None
    assert streams == [None, auxiliary]
    calls = []
    monkeypatch.setattr(lt, "warmup", lambda *args: calls.append(args))
    assert bind_verify_plans(model, {6144: 27278}, device, shared_stream=auxiliary) == 1
    assert calls == [(None, device, 6144, 128, 6144, 27278)] * 2
    assert kernel._verify_solution == (6144, 27278)


@pytest.mark.parametrize("m,n,k,supported,expected", [
    (128, 6144, 8192, True, True),
    (128, 6144, 12288, True, True),
    (80, 6144, 8192, True, True),
    (1, 6144, 8192, True, True),
    (129, 6144, 12288, True, True),
    (0, 6144, 8192, True, False),
    (128, 3072, 8192, True, False),
    (128, 6144, 3072, True, True),
    (128, 6144, 6144, True, True),
    (128, 6144, 12288, False, False),
])
def test_native_verify_shapes(monkeypatch, m, n, k, supported, expected):
    from hcu_vllm_das.parallel import minimax31_verify_int8 as verify

    monkeypatch.setattr(verify, "supports_w8a8_fusion", lambda device: supported)
    assert verify.supports_native_verify_mm(m, n, k, torch.device("cuda")) is expected
    assert not verify.supports_native_verify_mm(m, n, k, torch.device("cpu"))


@pytest.mark.parametrize("k", [6144, 8192])
@pytest.mark.parametrize("row_major", [True, False])
def test_bound_plan_dispatch(monkeypatch, k, row_major):
    import sys
    from contextlib import nullcontext
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_verify_int8 as verify

    device = torch.device("cpu")
    kernel = object.__new__(verify.VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    weight = torch.empty(6144, k, dtype=torch.int8).t()
    ws = torch.empty(6144, 1)
    layer = SimpleNamespace(weight=weight, scheme=SimpleNamespace(kernel=kernel))
    model = SimpleNamespace(modules=lambda: [layer])
    lt = SimpleNamespace(warmup=Mock(), project=Mock())
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(kernel, "supports_shape", lambda *a: True)
    monkeypatch.setattr(kernel, "_get_layer_params", lambda layer: (weight, ws, None, None, None))
    q, scales = torch.empty(128, k, dtype=torch.int8), torch.empty(128, 1)
    from hcu_vllm_das.parallel import minimax31_w8a8_fused as fused

    direct = Mock()
    native = Mock(return_value=(True, torch.empty(6144, 128, dtype=torch.bfloat16)))
    monkeypatch.setitem(sys.modules, "hcu_vllm_das.parallel.minimax31_w8a8_direct",
                        SimpleNamespace(scaled_mm_row_major=direct))
    monkeypatch.setitem(sys.modules, "lightop._lmslim_native.quantize.quant_ops",
                        SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=native))
    kernel.apply_prequantized(layer, q, scales, torch.bfloat16, row_major=row_major)
    expect_direct = row_major and k == 6144
    assert direct.called == expect_direct
    assert native.called == (not expect_direct)
    lt.project.assert_not_called()
    assert verify.bind_verify_plans(model, {k: 27278}, device) == 1
    out = kernel.apply_prequantized(layer, q, scales, torch.bfloat16, row_major=row_major)
    assert out is lt.project.return_value
    assert direct.call_count + native.call_count == 1
    lt.project.assert_called_once()
    assert lt.project.call_args.args[-1] == 27278
    if k == 6144:
        mlp = SimpleNamespace(gate_up_proj=layer, down_proj=layer)
        assert fused.shared_w8a8_kernels(mlp, q) is None


def test_m128_shared_down_uses_smooth(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_w8a8_fused as fused

    gate = torch.empty(6144, 128, dtype=torch.bfloat16).t()
    down = SimpleNamespace(weight=torch.empty(3072, 6144, device="meta"), weight_scale=object())
    mlp = SimpleNamespace(down_proj=down, swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0)
    q, scales = torch.empty(128, 3072, dtype=torch.int8), torch.empty(128, 1)
    monkeypatch.setattr(fused, "_swiglu_oai_int8_tiled", lambda *args: (q, scales))
    output = torch.empty(128, 6144, dtype=gate.dtype)
    smooth = Mock(return_value=(True, output))
    monkeypatch.setitem(sys.modules, "lightop.gemmopt", SimpleNamespace(gemm_w8a8_smooth=smooth))
    kernel = Mock()
    assert fused.project_shared_down(mlp, gate, kernel) is output
    smooth.assert_called_once_with(q, down.weight, scales, down.weight_scale, None, gate.dtype)
    kernel.apply_prequantized.assert_not_called()


@pytest.mark.parametrize("rows,expected", [
    (32, 27223), (33, 27290), (64, 27290), (65, 27301), (96, 27301),
    (97, None), (128, None), (144, None), (6144, None),
])
def test_automatic_blas_dispatch(monkeypatch, rows, expected):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_blas as blas
    from hcu_vllm_das.parallel import minimax31_blas_heuristic as heuristic

    ids = (27097, 27278, 27301, 27290, 27223, 27208)
    lib = SimpleNamespace(
        create_plan=Mock(return_value=55), plan_count=lambda plan: len(ids),
        solution_id=lambda plan, i: ids[i],
        solution_workspace=lambda plan, i: 0, destroy_plan=Mock(),
    )
    lt = SimpleNamespace(_library=lambda _: lib, project=Mock())
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    monkeypatch.setattr(blas, "_solution", blas._solution.__wrapped__)
    default = Mock(return_value=27208)
    monkeypatch.setattr(heuristic, "default_solution", default)
    q = torch.empty(rows, 8192, dtype=torch.int8, device="meta")
    w = torch.empty(6144, 8192, dtype=torch.int8, device=q.device)
    qs, ws = torch.ones(rows, 1, device=q.device), torch.ones(6144, 1, device=q.device)

    assert blas.native_mm(q, w.t(), qs, ws) is lt.project.return_value
    assert lib.create_plan.call_args.args[:3] == (6144, rows, 8192)
    lib.destroy_plan.assert_called_once_with(55)
    if expected is None:
        # The heuristic wins over both the first enumerated ID and 27278.
        default.assert_called_once_with(lib, *lib.create_plan.call_args.args[:-1])
        expected = 27208
    else:
        default.assert_not_called()
    lt.project.assert_called_once()
    path, left, left_scale, right, right_scale, solution = lt.project.call_args.args
    assert path is None and left.shape == w.shape and left.is_contiguous()
    assert left_scale is ws and right is q and right_scale is qs and solution == expected


def test_ignore_qkv_and_nonzero_workspace_solutions(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_blas as blas

    lib = SimpleNamespace(
        create_plan=lambda *args: 55, plan_count=lambda plan: 3,
        solution_id=lambda plan, idx: (27123, 27278, 27278)[idx],
        solution_workspace=lambda plan, idx: (0, 4096, 0)[idx],
        destroy_plan=Mock(),
    )
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", SimpleNamespace(_library=lambda _: lib))
    assert blas._solution.__wrapped__(torch.device("cpu"), 79, 8192) == 27278
    lib.destroy_plan.assert_called_once_with(55)
    lib.plan_count = lambda plan: 2
    assert blas._solution.__wrapped__(torch.device("cpu"), 79, 8192) is None
    lib.create_plan = lambda *args: None
    assert blas._solution.__wrapped__(torch.device("cpu"), 79, 8192) is None
    assert lib.destroy_plan.call_count == 2
    lib.create_plan = lambda *args: 56
    lib.solution_workspace = lambda plan, idx: 4096
    assert blas._solution.__wrapped__(torch.device("cpu"), 6144, 8192) is None
    lib.destroy_plan.assert_called_with(56)


def test_attention_rejects_qkv_solution(monkeypatch):
    from hcu_vllm_das.parallel.minimax31_decode_ops.verify_output import warmup

    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27123}')
    with pytest.raises(ValueError, match="Invalid VERIFY"):
        warmup(128, "cpu")


def test_verify_default_uses_blas_and_allows_explicit_triton():
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from hcu_vllm_das.parallel.minimax31_int8_runtime import select_qualified_int8
    from hcu_vllm_das.parallel.minimax31_verify_int8 import VerifyTransposeInt8Kernel
    from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel

    src = object.__new__(MiniMax31HipBlasLtInt8Kernel)
    src.config = SimpleNamespace(is_channelwise=True, is_static_input_scheme=False, input_symmetric=True)
    src.layer_param_names = ("weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj")
    layer = SimpleNamespace(weight=torch.empty(6144, 8192, dtype=torch.int8, device="meta").t(),
                            scheme=SimpleNamespace(kernel=src))
    model = SimpleNamespace(named_modules=lambda: [("o_proj", layer)])
    assert select_qualified_int8(model) == 1
    assert type(layer.scheme.kernel) is VerifyTransposeInt8Kernel
    assert not layer.scheme.kernel._row_major
    layer.scheme.kernel = src
    assert select_qualified_int8(model, verify_transpose=False) == 1
    assert type(layer.scheme.kernel) is TritonInt8ScaledMMLinearKernel


def test_attention_legacy_plan_is_unbound_m128_only(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_blas as blas, minimax31_verify_int8 as verify
    from hcu_vllm_das.parallel.minimax31_decode_ops import verify_output

    kernel = object.__new__(verify.VerifyTransposeInt8Kernel)
    kernel._verify_solution = None
    w = torch.empty((6144, 8192), dtype=torch.int8, device="meta").t()
    ws = torch.empty((6144, 1), device=w.device)
    layer = SimpleNamespace(scheme=SimpleNamespace(kernel=kernel), tp_size=1, bias=None)
    monkeypatch.setattr(kernel, "_get_layer_params", lambda _: (w, ws, None, None, None))
    monkeypatch.setattr(kernel, "supports_shape", lambda *args: True)
    monkeypatch.setattr(verify, "supports_w8a8_fusion", lambda _: True)
    monkeypatch.setattr(verify, "supports_native_verify_mm", lambda *args: True)
    native = Mock()
    monkeypatch.setattr(blas, "native_mm", native)
    lt = SimpleNamespace(warmup=Mock(), project=Mock())
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    monkeypatch.delenv("M31_CROSS_LT_DIR", raising=False)
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27301}')
    project = verify_output.bind_projector()
    q = torch.empty((128, 8192), dtype=torch.int8, device=w.device)
    qs = torch.empty((128, 1), device=w.device)
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27290}')
    monkeypatch.setenv("M31_CROSS_LT_DIR", "/missing-after-bind")
    assert verify_output.warmup(128, w.device, proj=layer, projector=project) is project
    lt.warmup.assert_called_once_with(None, w.device, 6144, 128, 8192, 27301)
    assert project(layer, q, qs) is lt.project.return_value
    assert lt.project.call_args.args[-1] == 27301

    # Binding can happen after the runtime has captured the environment.
    kernel._verify_solution = (8192, 27278)
    project.warmup(128, w.device, proj=layer)
    project(layer, q, qs)
    assert lt.project.call_args.args[-1] == 27278
    for bound in (True, False):
        if not bound:
            kernel._verify_solution = None
        project.warmup(80, w.device, proj=layer)
        project(layer, q[:80], qs[:80])
    assert native.call_count == 2
    assert lt.project.call_count == 2 and lt.warmup.call_count == 1

    # An irrelevant stale map must not break a bound or non-M128 graph.
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", "invalid")
    project = verify_output.bind_projector()
    verify_output.warmup(80, w.device)
    project(layer, q[:80], qs[:80])
    kernel._verify_solution = (8192, 27278)
    project(layer, q, qs)
    assert lt.project.call_args.args[-1] == 27278


def test_selected_plan_execution_errors_propagate(monkeypatch):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_blas as blas

    monkeypatch.setattr(blas, "_solution", lambda *args: 27278)
    lt = SimpleNamespace(project=Mock(side_effect=RuntimeError("launch failed")))
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    q = torch.empty((80, 8192), dtype=torch.int8, device="meta")
    w = torch.empty((6144, 8192), dtype=torch.int8, device=q.device).t()
    with pytest.raises(RuntimeError, match="launch failed"):
        blas.native_mm(q, w, torch.ones(80, 1, device=q.device), torch.ones(6144, 1, device=q.device))


def test_warmup_returns_the_frozen_projector(monkeypatch, tmp_path):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel.minimax31_decode_ops import verify_output

    path = tmp_path / "lt_plans.so"
    path.touch()
    monkeypatch.setenv("M31_CROSS_LT_DIR", str(tmp_path))
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27290}')
    lt = SimpleNamespace(warmup=Mock(), project=Mock())
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", lt)
    project = verify_output.warmup(128, "meta")
    lt.warmup.assert_called_once_with(path, torch.device("meta"), 6144, 128, 8192, 27290)
    monkeypatch.delenv("M31_CROSS_LT_DIR")
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27301}')
    w = torch.empty((6144, 8192), device="meta", dtype=torch.int8).t()
    ws = torch.empty((6144, 1), device="meta")
    kernel = SimpleNamespace(_get_layer_params=lambda _: (w, ws, None, None, None))
    layer = SimpleNamespace(scheme=SimpleNamespace(kernel=kernel), tp_size=1, bias=None)
    q = torch.empty((128, 8192), device="meta", dtype=torch.int8)
    qs = torch.ones((128, 1), device="meta")
    project(layer, q, qs)
    assert lt.project.call_args.args[0] == path and lt.project.call_args.args[-1] == 27290
    verify_output.bind_projector()(layer, q, qs)
    assert lt.project.call_args.args[0] is None and lt.project.call_args.args[-1] == 27301


def _bind_fused_verify_runtime(module, proj, q, scales):
    """Exercise the actual bind and attend paths with a single stubbed attention layer."""
    from unittest.mock import MagicMock, Mock

    class MiniMaxM3SparseAttention(SimpleNamespace):
        __module__ = "vllm.models.minimax_m3.amd.model"

    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    layer = MiniMaxM3SparseAttention(
        num_heads=64, num_kv_heads=4, num_idx_heads=4, head_dim=128,
        skip_index_topk=False, _k_scale=torch.ones(()), _v_scale=torch.ones(()),
        rotary_emb=SimpleNamespace(rotary_dim=64, cos_sin_cache=None),
        q_norm=norm, k_norm=norm, index_q_norm=norm, index_k_norm=norm,
        forward=None, o_proj=proj,
    )
    runtime = object.__new__(module.Verify8Runtime)
    runtime.bound = []
    runtime.layers, runtime.requests = 1, 16
    runtime.fuse_qkv_input, runtime.fuse_attn_output = False, True
    runtime.positions = torch.arange(128, device=q.device)
    runtime.bind(SimpleNamespace(modules=lambda: [layer]))

    # Bypass paging and FlashMLA, retaining the real fused O projection.
    runtime.main = [MagicMock()]
    runtime.index = [MagicMock()]
    runtime.states = [MagicMock()]
    runtime.backing = MagicMock()
    runtime.locations = runtime.mapping = runtime.ends = runtime.unit = None
    runtime.stitched_paging = runtime.delta_swap = runtime.original_spans = None
    runtime.msa_page_selector = MagicMock()
    runtime.qk_fp8_cache = Mock(return_value=(q, MagicMock()))
    runtime.original_span_plan = Mock()
    runtime.original_span_attention = Mock(return_value=(q, scales))
    hidden = torch.empty(128, 6144, device=q.device, dtype=torch.bfloat16)
    return lambda: runtime.attend(layer, 0, runtime.positions, hidden, qkv=object())


@pytest.mark.parametrize("module", [attention_bs128, attention_expanded])
@pytest.mark.parametrize("legacy,bound,expected", [
    ('{"8192":27301}', None, 27301),
    ('{"8192":27301}', (8192, 27278), 27278),
    ('{}', None, None),
])
def test_fused_verify_entrypoint_plan(monkeypatch, module, legacy, bound, expected):
    import sys
    from unittest.mock import Mock

    from hcu_vllm_das.parallel import minimax31_verify_int8 as verify

    kernel = object.__new__(verify.VerifyTransposeInt8Kernel)
    kernel._verify_solution = bound
    proj = SimpleNamespace(scheme=SimpleNamespace(kernel=kernel), tp_size=1, bias=None)
    w = torch.empty(6144, 8192, device="meta", dtype=torch.int8).t()
    ws = torch.empty(6144, 1, device=w.device)
    monkeypatch.setattr(kernel, "_get_layer_params", lambda _: (w, ws, None, None, None))
    monkeypatch.setattr(kernel, "supports_shape", lambda *args: True)
    monkeypatch.setattr(verify, "supports_w8a8_fusion", lambda _: True)
    project = Mock(return_value=torch.empty(128, 6144, device=w.device, dtype=torch.bfloat16))
    gemm = Mock(return_value=(True, torch.empty(6144, 128, device=w.device, dtype=torch.bfloat16)))
    monkeypatch.setitem(sys.modules, "lightop.minimax31_decode_lt", SimpleNamespace(project=project))
    monkeypatch.setitem(sys.modules, "lightop._lmslim_native.quantize.quant_ops",
                        SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=gemm))
    monkeypatch.delenv("M31_CROSS_LT_DIR", raising=False)
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", legacy)
    q = torch.empty(16, 8, 64, 128, device=w.device, dtype=torch.int8)
    scales = torch.empty(128, 1, device=w.device)
    run = _bind_fused_verify_runtime(module, proj, q, scales)
    monkeypatch.setenv("M31_CROSS_VERIFY_LT", '{"8192":27290}')
    out = run()
    assert out.shape == (128, 6144) and out.is_contiguous()
    if expected is None:
        project.assert_not_called()
        gemm.assert_called_once()
    else:
        gemm.assert_not_called()
        project.assert_called_once()
        assert project.call_args.args[-1] == expected
