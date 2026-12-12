# SPDX-License-Identifier: Apache-2.0
"""Portable CPU unit tests for DSV4.1 Split-N compressor GEMM and runtime patch."""
from __future__ import annotations

import functools
import linecache
import textwrap
import weakref
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.dsv41 import compressor_gemm, prefill_runtime


@pytest.fixture(autouse=True)
def _reset_compressor_state(monkeypatch):
    monkeypatch.delenv(compressor_gemm.MODE_ENV, raising=False)
    monkeypatch.setattr(compressor_gemm, "_last_backend", "none")
    monkeypatch.setattr(compressor_gemm._runner, "_disabled", False)
    yield


def _patch_cpu_cuda_tensor(monkeypatch, orig_mm):
    def cpu_mm(a, b, *, out_dtype=None):
        if out_dtype is not None:
            return orig_mm(a.float(), b.float()).to(out_dtype)
        return orig_mm(a, b)

    monkeypatch.setattr(torch, "mm", cpu_mm)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


class _FakeCudaDevice:
    def __init__(self, target_device, active_log, stack):
        self._target = target_device
        self._active_log = active_log
        self._stack = stack

    def __enter__(self):
        self._active_log.append(self._target)
        self._stack.append(self._target)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stack.pop()
        return False


def _stub_cuda_device_and_capture(monkeypatch, *, capturing_devices=()):
    entered_devices = []
    device_stack = []
    capture_checks = []

    monkeypatch.setattr(
        torch.cuda,
        "device",
        lambda dev: _FakeCudaDevice(dev, entered_devices, device_stack),
    )

    def fake_capturing():
        current = device_stack[-1] if device_stack else None
        capture_checks.append(current)
        return current in capturing_devices

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake_capturing)
    return entered_devices, capture_checks


def test_split_n_parity_against_fp32_reference(monkeypatch):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    entered, checks = _stub_cuda_device_and_capture(monkeypatch)
    monkeypatch.setattr(
        compressor_gemm, "caching_allocator_headroom_bytes", lambda _dev: 256 * 1024 * 1024
    )

    torch.manual_seed(0)
    x = torch.randn((832, 32), dtype=torch.bfloat16)
    weight = torch.randn((1024, 32), dtype=torch.bfloat16)

    actual = compressor_gemm.compressor_kv_score_mm(x, weight)
    split_ref = torch.cat(
        (
            orig_mm(x.float(), weight[:512].T.float()),
            orig_mm(x.float(), weight[512:].T.float()),
        ),
        dim=1,
    )
    expected = orig_mm(x.float(), weight.T.float())

    assert compressor_gemm.get_last_backend() == "split_n"
    assert actual.dtype == torch.float32
    assert actual.shape == (832, 1024)
    assert torch.equal(actual, split_ref)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert entered == [x.device]
    assert checks == [x.device]


@pytest.mark.parametrize("failure", ["second_mm", "cat"])
def test_split_n_releases_partial_outputs_on_oom(monkeypatch, failure):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    _stub_cuda_device_and_capture(monkeypatch)
    monkeypatch.setattr(
        compressor_gemm, "caching_allocator_headroom_bytes", lambda _dev: 256 * 1024 * 1024
    )
    cpu_mm = torch.mm
    partials = []

    def failing_split_mm(a, b, *, out_dtype=None):
        if b.shape[1] == 1024:
            assert len(partials) == (1 if failure == "second_mm" else 2)
            assert all(ref() is None for ref in partials)
        elif failure == "second_mm" and partials:
            raise torch.OutOfMemoryError("injected second GEMM OOM")
        out = cpu_mm(a, b, out_dtype=out_dtype)
        if b.shape[1] == 512:
            partials.append(weakref.ref(out))
        return out

    def failing_cat(tensors, *, dim):
        assert len(tensors) == 2 and dim == 1
        raise torch.OutOfMemoryError("injected concatenation OOM")

    monkeypatch.setattr(torch, "mm", failing_split_mm)
    monkeypatch.setattr(torch, "cat", failing_cat)
    x = torch.randn((832, 16), dtype=torch.bfloat16)
    weight = torch.randn((1024, 16), dtype=torch.bfloat16)

    actual = compressor_gemm.compressor_kv_score_mm(x, weight)

    assert compressor_gemm.get_last_backend() == "torch"
    assert torch.equal(actual, orig_mm(x.float(), weight.T.float()))


@pytest.mark.parametrize(
    ("mode", "m", "n", "k", "headroom", "dtype", "contiguous", "expected_backend"),
    [
        ("split_n", 0, 1024, 16, 256 * 1024 * 1024, torch.bfloat16, True, "empty"),
        ("split_n", 832, 1024, 0, 256 * 1024 * 1024, torch.bfloat16, True, "torch"),
        ("split_n", 831, 1024, 16, 256 * 1024 * 1024, torch.bfloat16, True, "torch"),
        ("split_n", 832, 512, 16, 256 * 1024 * 1024, torch.bfloat16, True, "torch"),
        ("split_n", 832, 1024, 16, 0, torch.bfloat16, True, "torch"),
        ("split_n", 832, 1024, 16, 256 * 1024 * 1024, torch.float16, True, "torch"),
        ("split_n", 832, 1024, 16, 256 * 1024 * 1024, torch.bfloat16, False, "torch"),
        ("torch", 832, 1024, 16, 256 * 1024 * 1024, torch.bfloat16, True, "torch"),
    ],
)
def test_split_n_fallback_guards(
    monkeypatch, mode, m, n, k, headroom, dtype, contiguous, expected_backend
):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    _stub_cuda_device_and_capture(monkeypatch)
    monkeypatch.setenv(compressor_gemm.MODE_ENV, mode)
    monkeypatch.setattr(
        compressor_gemm, "caching_allocator_headroom_bytes", lambda _dev: headroom
    )

    x = torch.randn((m, k), dtype=dtype)
    if not contiguous:
        x = torch.randn((k, m), dtype=dtype).T
    weight = torch.randn((n, k), dtype=dtype)

    actual = compressor_gemm.compressor_kv_score_mm(x, weight)
    expected = (
        torch.empty((0, n), dtype=torch.float32)
        if m == 0
        else orig_mm(x.float(), weight.T.float())
    )

    assert compressor_gemm.get_last_backend() == expected_backend
    assert actual.dtype == torch.float32
    if m == 0:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_capture_guard_enters_tensor_device_for_split_n_and_hipblaslt(monkeypatch):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    monkeypatch.setattr(
        compressor_gemm, "caching_allocator_headroom_bytes", lambda _dev: 256 * 1024 * 1024
    )
    x = torch.randn((832, 16), dtype=torch.bfloat16)
    weight = torch.randn((1024, 16), dtype=torch.bfloat16)

    # Capturing on x.device triggers fallback to torch.mm inside split_n.
    entered, checks = _stub_cuda_device_and_capture(
        monkeypatch, capturing_devices=(x.device,)
    )
    out = compressor_gemm.compressor_kv_score_mm(x, weight)
    assert compressor_gemm.get_last_backend() == "torch"
    assert torch.equal(out, orig_mm(x.float(), weight.T.float()))
    assert entered == [x.device]
    assert checks == [x.device]

    # Same device-scoped check applies inside _HipBlasLtRunner.matmul before _load_library.
    monkeypatch.setattr(torch.version, "hip", "6.0.0")
    monkeypatch.setenv(compressor_gemm.MODE_ENV, "hipblaslt")
    monkeypatch.setattr(
        compressor_gemm._runner,
        "_load_library",
        lambda: pytest.fail("_load_library must not run when x.device is capturing"),
    )
    entered.clear()
    checks.clear()
    out_lt = compressor_gemm.compressor_kv_score_mm(x, weight)
    assert compressor_gemm.get_last_backend() == "torch"
    assert torch.equal(out_lt, orig_mm(x.float(), weight.T.float()))
    assert checks == [x.device, x.device]



def test_hipblaslt_handle_is_pinned_to_one_stream(monkeypatch):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    _stub_cuda_device_and_capture(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "6.0.0")
    monkeypatch.setenv(compressor_gemm.MODE_ENV, "hipblaslt")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    streams = iter((101, 202, 101))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda dev: NS(cuda_stream=next(streams))
    )
    created = []
    submissions = []

    def create_handle(ptr):
        created.append(7)
        ptr._obj.value = 7
        return 0

    def submit(handle, *args):
        submissions.append((handle.value, args[-1]))
        return 0

    runner = compressor_gemm._HipBlasLtRunner()
    lib = NS(hipblasLtCreate=create_handle, hipblasLtMatmul=submit)
    monkeypatch.setattr(runner, "_load_library", lambda: lib)
    monkeypatch.setattr(runner, "_get_layouts", lambda *args: (None, None, None))
    monkeypatch.setattr(compressor_gemm, "_runner", runner)

    x = torch.randn((4, 16), dtype=torch.bfloat16)
    weight = torch.randn((32, 16), dtype=torch.bfloat16)
    compressor_gemm.compressor_kv_score_mm(x, weight)
    assert compressor_gemm.get_last_backend() == "hipblaslt"

    actual = compressor_gemm.compressor_kv_score_mm(x, weight)
    assert compressor_gemm.get_last_backend() == "torch"
    assert torch.equal(actual, orig_mm(x.float(), weight.T.float()))

    compressor_gemm.compressor_kv_score_mm(x, weight)
    assert compressor_gemm.get_last_backend() == "hipblaslt"
    assert created == [7]
    assert submissions == [(7, 101), (7, 101)]


def test_use_fast_compressor_gemm_rewrite_and_foreign_wrapper_rejection(monkeypatch):
    orig_mm = torch.mm
    _patch_cpu_cuda_tensor(monkeypatch, orig_mm)
    _stub_cuda_device_and_capture(monkeypatch)
    monkeypatch.setattr(
        compressor_gemm, "caching_allocator_headroom_bytes", lambda _dev: 256 * 1024 * 1024
    )

    method_src = textwrap.dedent(
        """\
        def _run_parallel_input_projections(self, hidden_states, compressor):
            if True:
                def compressor_kv_score() -> torch.Tensor:
                    return torch.mm(
                        hidden_states,
                        compressor.fused_wkv_wgate.weight.T,
                        out_dtype=torch.float32,
                    )

                return compressor_kv_score()
        """
    )
    filename = "<test_compressor_gemm_rewrite>"
    linecache.cache[filename] = (
        len(method_src),
        None,
        method_src.splitlines(keepends=True),
        filename,
    )
    ns = {"torch": torch}
    exec(compile(method_src, filename, "exec"), ns)
    raw_method = ns["_run_parallel_input_projections"]

    rewritten = prefill_runtime._use_fast_compressor_gemm(raw_method)
    assert rewritten.__name__ == "_run_parallel_input_projections"
    x = torch.randn((832, 16), dtype=torch.bfloat16)
    comp = NS(fused_wkv_wgate=NS(weight=torch.randn((1024, 16), dtype=torch.bfloat16)))
    res = rewritten(object(), x, comp)
    assert compressor_gemm.get_last_backend() == "split_n"
    split_ref = torch.cat(
        (
            orig_mm(x.float(), comp.fused_wkv_wgate.weight[:512].T.float()),
            orig_mm(x.float(), comp.fused_wkv_wgate.weight[512:].T.float()),
        ),
        dim=1,
    )
    assert torch.equal(res, split_ref)
    torch.testing.assert_close(
        res,
        orig_mm(x.float(), comp.fused_wkv_wgate.weight.T.float()),
        rtol=1e-5,
        atol=1e-5,
    )

    @functools.wraps(raw_method)
    def foreign(self, *args, **kwargs):
        return raw_method(self, *args, **kwargs)

    with pytest.raises(RuntimeError, match="already wrapped"):
        prefill_runtime._use_fast_compressor_gemm(foreign)
