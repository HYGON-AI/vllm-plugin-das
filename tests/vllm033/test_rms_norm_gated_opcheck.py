# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Layout contracts using production functions and a CPU native-kernel double.

Only device admission and the vendor kernel are substituted. Real/fake output
allocation, reshaping and FLA fallback handling execute the Plugin source.
Actual HCU registration is covered separately in test_rms_norm_gated_hcu.py.
"""
from __future__ import annotations

import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


def _reference(x, z, weight, eps):
    xf = x.float()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (normed * weight.float() * F.silu(z.float())).to(x.dtype)


@pytest.fixture(params=["lightop", "ineligible", "missing-kernel"])
def gated_op(request, monkeypatch):
    # Resolve the installed package in installed CI, and the source package in
    # source CI, without importing the Core/device-dependent norm module.
    spec = importlib.util.find_spec("hcu_vllm_das")
    source = Path(spec.origin).parent / "rms_norm_gated.py"
    names = {
        "_rows_per_block", "_vllm_qwen_rmsnorm_gated_fallback",
        "_hcu_lightop_qwen_rmsnorm_gated_impl",
        "_hcu_lightop_qwen_rmsnorm_gated_fake",
    }
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    calls = []

    def kernel(x, output, weight, bias, z, residual, rstd,
               x_stride, output_stride, z_stride, rows, width, eps, *args):
        assert bias is None
        assert x.ndim == z.ndim == 2
        assert x.is_contiguous() and z.is_contiguous()
        calls.append("lightop")
        output.copy_(_reference(x, z, weight, eps))

    def fallback(x, weight, bias, *, z, eps, **kwargs):
        assert bias is None
        calls.append("fla")
        # Deliberately preserve x's layout; the custom op owns its advertised
        # contiguous contract even if a fallback implementation changes layout.
        output = torch.empty_like(x)
        output.copy_(_reference(x, z, weight, eps))
        return output

    fla = ModuleType("vllm.third_party.flash_linear_attention.ops.layernorm_guard")
    fla.rmsnorm_fn = fallback
    monkeypatch.setitem(sys.modules, fla.__name__, fla)
    namespace["_is_lightop_runtime_tensor_eligible"] = lambda *args: request.param != "ineligible"
    namespace["_lightop_layer_norm_fwd_1pass_opt"] = lambda: (
        None if request.param == "missing-kernel" else kernel
    )
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda *args: SimpleNamespace(multi_processor_count=64))
    lib = torch.library.Library("hcu_gated_norm_layout_test", "DEF")
    try:
        lib.define("gated(Tensor x, Tensor z, Tensor weight, float eps) -> Tensor")
        lib.impl("gated", namespace["_hcu_lightop_qwen_rmsnorm_gated_impl"], "CPU")
        torch.library.register_fake("hcu_gated_norm_layout_test::gated",
                                   namespace["_hcu_lightop_qwen_rmsnorm_gated_fake"], lib=lib)
        yield torch.ops.hcu_gated_norm_layout_test.gated.default, calls, request.param
    finally:
        lib._destroy()


def _inputs(layout, width):
    if layout == "transpose":
        x = torch.randn(4, 16, width, dtype=torch.bfloat16).transpose(0, 1)
        assert x.stride() == (width, 16 * width, 1)
    elif layout == "strided-last":
        x = torch.randn(4, 16, width * 2, dtype=torch.bfloat16)[..., ::2]
    else:
        x = torch.randn(64, width, dtype=torch.bfloat16)
    z = torch.randn(*x.shape[:-1], width * 2, dtype=x.dtype)[..., ::2]
    return x, z, torch.randn(width, dtype=x.dtype), 1e-6


@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize("layout", ["transpose", "strided-last", "contiguous"])
def test_gated_norm_opcheck(gated_op, layout, width):
    op, calls, branch = gated_op
    args = _inputs(layout, width)
    before = [value.clone() for value in args[:3]]
    output = op(*args)
    assert output.is_contiguous()
    assert output.shape == args[0].shape
    assert output.dtype == args[0].dtype and output.device == args[0].device
    if layout == "transpose":
        assert output.stride() == (4 * width, width, 1)
    torch.testing.assert_close(output, _reference(*args))
    result = torch.library.opcheck(op, args)
    assert set(result.values()) == {"SUCCESS"}
    assert set(calls) == {"lightop" if branch == "lightop" else "fla"}
    for value, snapshot in zip(args[:3], before):
        torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


def test_gated_norm_compiled_transpose_consumer(gated_op):
    op, _, _ = gated_op

    def consumer(x, z, weight):
        # view requires the contiguous rows advertised by the fake kernel.
        output = op(x, z, weight, 1e-6)
        return output.view(-1, x.shape[-1])[:, ::2] + 1

    compiled = torch.compile(consumer, backend="aot_eager", fullgraph=True)
    args = _inputs("transpose", 128)[:3]
    torch.testing.assert_close(compiled(*args), consumer(*args))
