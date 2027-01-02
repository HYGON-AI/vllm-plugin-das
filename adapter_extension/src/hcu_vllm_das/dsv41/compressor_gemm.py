# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Fast BF16xBF16 -> FP32 compressor KV/score GEMM for DeepSeek-V4.1 on HCU.

Under the serving rocBLAS Tensile tuning library (`ROCBLAS_TENSILE_LIBPATH`),
`torch.mm(x, w.T, out_dtype=torch.float32)` for CR2 (`N=1024, K=5120`) falls
back to an unoptimized `ISA000` `128x64x16` kernel (~6.02 ms at `M=4096`).

The default Split-N backend uses two 512-column torch.mm calls, then
concatenates their FP32 outputs. The optional hipBLASLt backend is selected
only by VLLM_HCU_COMPRESSOR_GEMM_MODE=hipblaslt.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)

MODE_ENV = "VLLM_HCU_COMPRESSOR_GEMM_MODE"

# ROCm / hipBLASLt C enum constants (verified against /opt/dtk/include).
_HIP_R_32F = 0
_HIP_R_16BF = 14
_HIPBLAS_COMPUTE_32F = 2
_HIPBLAS_OP_N = 111
_HIPBLAS_OP_T = 112
_HIPBLASLT_MATMUL_DESC_TRANSA = 0
_HIPBLASLT_MATMUL_DESC_TRANSB = 1

_MAX_CACHED_LAYOUTS = 128
_SPLIT_N_MIN_M = 832
_SPLIT_N_MARGIN_BYTES = 16 * 1024 * 1024

_alpha = ctypes.c_float(1.0)
_beta = ctypes.c_float(0.0)
_alpha_ptr = ctypes.byref(_alpha)
_beta_ptr = ctypes.byref(_beta)


def caching_allocator_headroom_bytes(device: torch.device) -> int:
    """Return usable GPU bytes including PyTorch caching allocator free blocks.

    Under vLLM's `gpu_memory_utilization=0.85`, raw `torch.cuda.mem_get_info`
    frequently reports near-zero free bytes even when PyTorch's caching
    allocator holds hundreds of MiB of reusable reserved blocks.
    """
    free_raw, _ = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    allocated = torch.cuda.memory_allocated(device)
    cached_free = max(0, reserved - allocated)
    return int(free_raw) + int(cached_free)


class _HipBlasLtRunner:
    """Zero-JIT, zero-workspace ctypes wrapper around libhipblaslt.so.0."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._desc: ctypes.c_void_p | None = None
        self._handles: dict[int, tuple[torch.cuda.Stream, ctypes.c_void_p]] = {}
        self._layouts: OrderedDict[
            tuple[int, int, int],
            tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        ] = OrderedDict()
        self._disabled = False

    def _load_library(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        last_exc: Exception | None = None
        for name in ("libhipblaslt.so.0", "libhipblaslt.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_exc = exc
        else:
            raise RuntimeError(
                f"unable to load libhipblaslt shared library: {last_exc}"
            )

        lib.hipblasLtCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.hipblasLtCreate.restype = ctypes.c_int

        lib.hipblasLtMatmulDescCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.hipblasLtMatmulDescCreate.restype = ctypes.c_int

        lib.hipblasLtMatmulDescSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.hipblasLtMatmulDescSetAttribute.restype = ctypes.c_int

        lib.hipblasLtMatrixLayoutCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int64,
        ]
        lib.hipblasLtMatrixLayoutCreate.restype = ctypes.c_int

        lib.hipblasLtMatrixLayoutDestroy.argtypes = [ctypes.c_void_p]
        lib.hipblasLtMatrixLayoutDestroy.restype = ctypes.c_int

        lib.hipblasLtMatmul.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.c_void_p,  # matmulDesc
            ctypes.c_void_p,  # alpha
            ctypes.c_void_p,  # A
            ctypes.c_void_p,  # Adesc
            ctypes.c_void_p,  # B
            ctypes.c_void_p,  # Bdesc
            ctypes.c_void_p,  # beta
            ctypes.c_void_p,  # C
            ctypes.c_void_p,  # Cdesc
            ctypes.c_void_p,  # D
            ctypes.c_void_p,  # Ddesc
            ctypes.c_void_p,  # algo
            ctypes.c_void_p,  # workspace
            ctypes.c_size_t,  # workspaceSizeInBytes
            ctypes.c_void_p,  # stream
        ]
        lib.hipblasLtMatmul.restype = ctypes.c_int

        desc = ctypes.c_void_p()
        st = lib.hipblasLtMatmulDescCreate(
            ctypes.byref(desc), _HIPBLAS_COMPUTE_32F, _HIP_R_32F
        )
        if st != 0:
            raise RuntimeError(f"hipblasLtMatmulDescCreate failed: {st}")
        ta = ctypes.c_int32(_HIPBLAS_OP_T)
        tb = ctypes.c_int32(_HIPBLAS_OP_N)
        st = lib.hipblasLtMatmulDescSetAttribute(
            desc, _HIPBLASLT_MATMUL_DESC_TRANSA, ctypes.byref(ta), 4
        )
        if st != 0:
            raise RuntimeError(f"hipblasLtMatmulDescSetAttribute TRANSA failed: {st}")
        st = lib.hipblasLtMatmulDescSetAttribute(
            desc, _HIPBLASLT_MATMUL_DESC_TRANSB, ctypes.byref(tb), 4
        )
        if st != 0:
            raise RuntimeError(f"hipblasLtMatmulDescSetAttribute TRANSB failed: {st}")

        self._desc = desc
        self._lib = lib
        return lib

    def _get_handle(
        self, lib: ctypes.CDLL, device: torch.device, stream: torch.cuda.Stream
    ) -> ctypes.c_void_p | None:
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        entry = self._handles.get(dev_idx)
        if entry is not None:
            owner, handle = entry
            # The lock serializes submissions. Only the owning stream also
            # orders their asynchronous execution, without another handle.
            return handle if stream == owner else None
        with torch.cuda.device(device):
            h = ctypes.c_void_p()
            st = lib.hipblasLtCreate(ctypes.byref(h))
            if st != 0:
                raise RuntimeError(f"hipblasLtCreate failed on device {dev_idx}: {st}")
            self._handles[dev_idx] = (stream, h)
            return h

    def _get_layouts(
        self, lib: ctypes.CDLL, m: int, k: int, n: int
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        key = (m, k, n)
        layouts = self._layouts.get(key)
        if layouts is not None:
            self._layouts.move_to_end(key)
            return layouts

        la = ctypes.c_void_p()
        lb = ctypes.c_void_p()
        lc = ctypes.c_void_p()
        st = lib.hipblasLtMatrixLayoutCreate(ctypes.byref(la), _HIP_R_16BF, k, n, k)
        if st != 0:
            raise RuntimeError(f"hipblasLtMatrixLayoutCreate(A) failed: {st}")
        st = lib.hipblasLtMatrixLayoutCreate(ctypes.byref(lb), _HIP_R_16BF, k, m, k)
        if st != 0:
            lib.hipblasLtMatrixLayoutDestroy(la)
            raise RuntimeError(f"hipblasLtMatrixLayoutCreate(B) failed: {st}")
        st = lib.hipblasLtMatrixLayoutCreate(ctypes.byref(lc), _HIP_R_32F, n, m, n)
        if st != 0:
            lib.hipblasLtMatrixLayoutDestroy(la)
            lib.hipblasLtMatrixLayoutDestroy(lb)
            raise RuntimeError(f"hipblasLtMatrixLayoutCreate(C) failed: {st}")

        layouts = (la, lb, lc)
        self._layouts[key] = layouts
        while (
            len(self._layouts) > _MAX_CACHED_LAYOUTS
            and not torch.cuda.is_current_stream_capturing()
        ):
            _, (old_a, old_b, old_c) = self._layouts.popitem(last=False)
            lib.hipblasLtMatrixLayoutDestroy(old_a)
            lib.hipblasLtMatrixLayoutDestroy(old_b)
            lib.hipblasLtMatrixLayoutDestroy(old_c)
        return layouts

    def matmul(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
        m, k = x.shape
        n = weight.shape[0]
        try:
            with torch.cuda.device(x.device), self._lock:
                if self._disabled or torch.cuda.is_current_stream_capturing():
                    return None
                stream = torch.cuda.current_stream(x.device)
                lib = self._load_library()
                handle = self._get_handle(lib, x.device, stream)
                if handle is None:
                    return None
                la, lb, lc = self._get_layouts(lib, m, k, n)
                desc = self._desc

                y = torch.empty((m, n), dtype=torch.float32, device=x.device)
                st = lib.hipblasLtMatmul(
                    handle,
                    desc,
                    _alpha_ptr,
                    weight.data_ptr(),
                    la,
                    x.data_ptr(),
                    lb,
                    _beta_ptr,
                    y.data_ptr(),
                    lc,
                    y.data_ptr(),
                    lc,
                    None,
                    None,
                    0,
                    stream.cuda_stream,
                )
            if st != 0:
                raise RuntimeError(f"hipblasLtMatmul returned status {st}")
            return y
        except Exception as exc:
            with self._lock:
                self._disabled = True
            logger.warning(
                "HCU compressor hipBLASLt path disabled after error; "
                "falling back to Split-N/torch.mm: %s",
                exc,
            )
            return None


_runner = _HipBlasLtRunner()
_mmac_disabled = False
_last_backend = "none"


def _try_mmac(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    global _mmac_disabled
    if _mmac_disabled:
        return None
    from ..environment import optional_custom_ops_allowed

    if not optional_custom_ops_allowed():
        return None
    try:
        from vllm import envs

        if envs.VLLM_BATCH_INVARIANT:
            return None
    except Exception:
        pass
    from . import bf16_fp32_mmac

    # Pre-warm JIT compilation outside capture even when profile_run only
    # exercises large M > 64, so subsequent small-M decode graph captures hit.
    arch = bf16_fp32_mmac._device_arch(x.device.index or 0)
    if arch not in bf16_fp32_mmac._MAX_M_BY_ARCH:
        return None
    can_run = bf16_fp32_mmac.supported(x, weight)
    needs_warmup = (
        not can_run
        and not bf16_fp32_mmac._is_compiled(arch)
        and weight.shape[0] in bf16_fp32_mmac.SUPPORTED_N
        and x.shape[1] >= 128
        and x.shape[1] % 128 == 0
    )
    if not can_run and not needs_warmup:
        return None
    with torch.cuda.device(x.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if not capturing and not bf16_fp32_mmac._is_compiled(arch):
        try:
            bf16_fp32_mmac.warmup(x.device)
        except Exception as exc:
            _mmac_disabled = True
            logger.warning(
                "HCU compressor MMAC warmup failed; falling back to Split-N/torch.mm: %s",
                exc,
            )
            return None
    if not can_run:
        return None
    if capturing and not bf16_fp32_mmac._is_compiled(arch):
        return None
    try:
        return bf16_fp32_mmac.linear_bf16_fp32_mmac(x, weight)
    except Exception as exc:
        _mmac_disabled = True
        logger.warning(
            "HCU compressor MMAC BF16->FP32 path disabled after error; "
            "falling back to Split-N/torch.mm: %s",
            exc,
        )
        return None


def get_last_backend() -> str:
    """Return the backend used by the most recent `compressor_kv_score_mm` call."""
    return _last_backend


def _try_split_n(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    m = x.shape[0]
    n = weight.shape[0]
    if n != 1024 or m < _SPLIT_N_MIN_M:
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
    # Both half outputs and the concatenation are live during the copy.
    needed_bytes = 2 * m * n * 4 + _SPLIT_N_MARGIN_BYTES
    if caching_allocator_headroom_bytes(x.device) < needed_bytes:
        return None
    half = n // 2
    y0 = y1 = None
    try:
        y0 = torch.mm(x, weight[:half].T, out_dtype=torch.float32)
        y1 = torch.mm(x, weight[half:].T, out_dtype=torch.float32)
        return torch.cat((y0, y1), dim=1)
    except torch.OutOfMemoryError:
        # Release the partial outputs before the caller retries one full GEMM.
        del y0, y1
        return None


def compressor_kv_score_mm(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Compute `x @ weight.T` in FP32 for DeepSeek-V4.1 compressor KV/score.

    Args:
        x: Activation tensor `[M, K]`.
        weight: Unquantized compressor weight `[N, K]` (NT layout, e.g. `[1024, 5120]`).
    """
    global _last_backend

    raw_mode = os.getenv(MODE_ENV)
    mode = (raw_mode or "split_n").strip().lower()
    allow_mmac = not raw_mode or mode in ("auto", "mmac")
    eligible = (
        mode in ("split_n", "hipblaslt", "auto", "mmac")
        and x.ndim == 2
        and weight.ndim == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.shape[1] == weight.shape[1]
        and x.shape[1] > 0
        and weight.shape[0] > 0
    )
    if not eligible:
        _last_backend = "torch"
        return torch.mm(x, weight.T, out_dtype=torch.float32)

    if x.shape[0] == 0:
        _last_backend = "empty"
        return torch.empty((0, weight.shape[0]), dtype=torch.float32, device=x.device)

    if allow_mmac:
        out = _try_mmac(x, weight)
        if out is not None:
            _last_backend = "mmac"
            return out

    if mode == "hipblaslt" and torch.version.hip is not None:
        out = _runner.matmul(x, weight)
        if out is not None:
            _last_backend = "hipblaslt"
            return out

    if mode in ("hipblaslt", "split_n", "auto", "mmac"):
        out = _try_split_n(x, weight)
        if out is not None:
            _last_backend = "split_n"
            return out

    _last_backend = "torch"
    return torch.mm(x, weight.T, out_dtype=torch.float32)
