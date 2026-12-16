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


@pytest.mark.parametrize("module", [attention_bs128, attention_expanded])
def test_flash_mla_requires_explicit_span_contract(module, monkeypatch):
    monkeypatch.delenv("M31_VERIFY8_ATTN_IMPL", raising=False)
    kwargs = dict(index_native=None, decode_native=None, page_native=None)
    with pytest.raises(ValueError, match="direct spans"):
        module.Verify8Runtime(**kwargs, msa_selector="flash_mla")
    with pytest.raises(ValueError, match="fake_zero_history"):
        module.Verify8Runtime(**kwargs)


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


@pytest.mark.parametrize("plans", [{6144: -1}, {6144: True}, {8192: 2**31}, {1: 1}, {"6144": 1}])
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
        bind_verify_plans(model, {6144: 9}, device)
    with pytest.raises(ValueError, match="No matching"):
        bind_verify_plans(model, {8192: 9}, device)
    monkeypatch.setattr(VerifyTransposeInt8Kernel, "supports_shape", lambda *args: True)
    with pytest.raises(ValueError, match="different device"):
        bind_verify_plans(model, {6144: 9}, device, shared_stream=SimpleNamespace(device=torch.device("cuda:1")))
    streams = []
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext(streams.append(s)))

    def fail_on_second_stream(*args):
        if len(streams) == 2:
            raise RuntimeError("unavailable")

    monkeypatch.setattr(lt, "warmup", fail_on_second_stream)
    with pytest.raises(RuntimeError, match="unavailable"):
        bind_verify_plans(model, {6144: 9}, device, shared_stream=auxiliary)
    assert kernel._verify_solution is None
    assert streams == [None, auxiliary]
    calls = []
    monkeypatch.setattr(lt, "warmup", lambda *args: calls.append(args))
    assert bind_verify_plans(model, {6144: 9}, device, shared_stream=auxiliary) == 1
    assert calls == [(None, device, 6144, 128, 6144, 9)] * 2
    assert kernel._verify_solution == (6144, 9)
