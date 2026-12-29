# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Native calls are local to the device, thread and HIP stream that own a plan."""

import ctypes as ct
import os
import threading
import weakref
from functools import lru_cache
from pathlib import Path

import torch

from .config import GRID3, MM, Q4, QUANT
from .kernels import prepare3, q27_prep, q27_signed

tls = threading.local()
INTEGRATED = os.getenv("VLLM_HCU_Q27_INTEGRATED") == "1"
if INTEGRATED:
    MM = {**MM, (64, 16384, 5120): [(16384, 26705)], (8, 34816, 5120): [(34816, 26702)]}


def _compat_plans(plans):
    # gfx946, pinned Lt table. Decide before plan creation, never retry a
    # failed device launch. Preserve existing column splits and tail kernels.
    result = plans.copy()
    for shape, stripes in plans.items():
        if any(idx == 26634 for _, idx in stripes):
            m, _, k = shape
            replacement = 26577 if m == 256 else (26633 if k == 17408 else 26592)
            result[shape] = [
                (width, replacement if idx == 26634 else idx) for width, idx in stripes
            ]
    return result


if os.getenv("VLLM_HCU_Q27_LT_COMPAT") == "1":
    MM = _compat_plans(MM)


@lru_cache(maxsize=1)
def load_libraries():
    root = Path(__file__).resolve().parent
    engine = ct.CDLL(str(root / "engine.so"))
    grid = ct.CDLL(str(root / "grid.so"))
    ptr = ct.c_void_p
    integer = ct.c_int
    engine.make_plan.argtypes = [integer] * 4 + [ptr, ptr, integer, integer]
    engine.make_plan.restype = ptr
    engine.mem_plan.argtypes = [ptr]
    engine.mem_plan.restype = ct.c_size_t
    engine.free_plan.argtypes = [ptr]
    engine.free_plan.restype = None
    engine.q27_run.argtypes = [ptr] * 8
    engine.q27_run.restype = integer
    for lib in (engine, grid):
        lib.q27_compute4.argtypes = [integer] + [ptr] * 8 + [integer] * 4 + [ptr]
        lib.q27_compute4.restype = integer
    return engine, grid


def ptr(t):
    return t.data_ptr() if t is not None else None


class _Plan:
    def __init__(self, lib, handle):
        self.handle = handle
        weakref.finalize(self, lib.free_plan, handle).atexit = False
        self.workspace = lib.mem_plan(handle)


def matmul(x, w, sa=None, sb=None):
    # Callers have verified dtype, stride, shape, scale layout and bias.
    m, k = x.shape
    n = w.size(1)
    stripes = MM.get((m, n, k))
    if not stripes or torch.cuda.current_device() != x.device.index:
        return None
    lib, _ = load_libraries()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    cache = getattr(tls, "cache", None)
    if cache is None:
        tls.cache = cache = {}
    # Resolve every stripe before writing anything. Never create a plan during capture.
    work = []
    col = 0
    for width, algo in stripes:
        bscale = ptr(sb[col:]) if sb is not None else None
        key = (x.device.index, stream, m, n, k, width, algo)
        if key not in cache:
            if torch.cuda.is_current_stream_capturing():
                return None
            handle = lib.make_plan(
                m, width, k, int(sa is None), ptr(sa), bscale, algo, n
            )
            cache[key] = _Plan(lib, handle) if handle else None
        plan = cache[key]
        if plan is None:
            return None
        work.append((col, plan, bscale))
        col += width
    if col != n:
        raise RuntimeError("Invalid Shaobo output column partition")
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    scratch = torch.empty(
        max(1, max(p.workspace for _, p, _ in work)), device=x.device, dtype=torch.uint8
    )
    for col, plan, bscale in work:
        ret = lib.q27_run(
            plan.handle,
            ptr(x),
            ptr(w) + col * k * w.element_size(),
            ptr(y) + col * 2,
            ptr(scratch),
            stream,
            ptr(sa),
            bscale,
        )
        if ret:
            raise RuntimeError(f"hipBLASLt {(m, n, k)} column {col} failed with {ret}")
    return y


def quantize(x):
    cfg = QUANT.get(tuple(x.shape))
    if not cfg or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return
    m, k = x.shape
    h = 16384 if k > 16384 else 4096
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    mode, warps = cfg
    q27_signed[(m,)](x, y, s, h, k - h, mode, num_warps=warps, enable_fp_fusion=False)
    return y, s


def update(n, q, k, v, a, b, alog, bias, indices, accepted, cu, state, out):
    if (
        n not in Q4
        or q.stride(1) != 16384
        or a.stride(0) != 96
        or not indices.is_contiguous()
        or state.stride(0) % 4
        or state.data_ptr() % 16
        or state.stride(0) >= 2**31
        or state.shape[0] >= 2**31
        or q.stride()[2:] != (128, 1)
        or k.stride() != q.stride()
        or v.stride()[1:] != (16384, 128, 1)
        or b.stride() != a.stride()
        or not out.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.shape != (4 * n, 48, 128)
        or out.device != q.device
        or torch.cuda.current_device() != q.device.index
    ):
        return False
    norm = torch.empty((4 * n, 16, 256), device=q.device, dtype=torch.float32)
    gate = torch.empty((4 * n, 48, 2), device=q.device, dtype=torch.float32)
    idx, pcfg = GRID3.get(n, (-1, None))
    if pcfg:
        nr, nw, inter = pcfg
        q27_prep[(4 * n * 16 // nr,)](
            q, k, a, b, alog, bias, norm, gate, nr, inter, num_warps=nw, num_stages=1
        )
    else:
        prepare3[(4 * n * 16,)](q, k, a, b, alog, bias, norm, gate, num_warps=1)
    lib, gridlib = load_libraries()
    impl = gridlib if idx >= 0 else lib
    rc = impl.q27_compute4(
        idx if idx >= 0 else Q4[n],
        ptr(norm),
        ptr(gate),
        ptr(v),
        ptr(indices),
        ptr(accepted),
        ptr(cu),
        ptr(state),
        ptr(out),
        state.stride(0),
        v.stride(1),
        n,
        state.shape[0],
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"q4 launch failed with {rc}")
    return True
