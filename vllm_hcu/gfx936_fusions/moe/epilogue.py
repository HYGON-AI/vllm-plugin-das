"""Fuse the gfx936 Marlin SwiGLU and W4A8 down-projection input quantizer."""

from dataclasses import dataclass
import os

import torch
import triton
from triton.language import constexpr

from ..aot import binary_kernel


WIDTH = 512
TOP_K = 8
HIP_DEFAULT_LIMIT = 25_000_000


@dataclass(frozen=True)
class Schedule:
    rows: int
    warps: int
    lanes: int
    vector: int
    precise_div: bool = False

    def legal(self):
        rows_per_cta = self.warps * 64 // self.lanes
        return (
            self.lanes in (16, 32, 64)
            and self.warps in (1, 2, 4, 8)
            and self.rows in (1, 2, 4, 8, 16, 32)
            and self.rows >= rows_per_cta
            and self.vector in (2, 4, 8)
            and self.vector * self.lanes <= WIDTH
        )


def native_quant_backend(rows):
    mode = os.environ.get("AITER_PTQ_I8_BACKEND", "auto")
    if mode == "auto":
        limit = int(os.environ.get("AITER_PTQ_I8_HIP_MAX_ELEMS", HIP_DEFAULT_LIMIT))
        return "hip" if rows * WIDTH < limit else "triton"
    return "hip" if mode == "hip" else "triton"


@binary_kernel("49c940fbd230a3872718a278480565c47ef19975d3578012acde6b89afd70385")
def _swiglu_int8(X, Q, S, nrows, ROWS: constexpr, WARPS: constexpr,
                 LANES: constexpr, VECTOR: constexpr, FULL: constexpr,
                 PRECISE_DIV: constexpr, TRITON_SCALE: constexpr):
    ...


def fuse(gemm1, schedule, backend):
    rows = gemm1.numel() // (2 * WIDTH)
    quant = torch.empty((rows, WIDTH), device=gemm1.device, dtype=torch.int8)
    scale = torch.empty((rows, 1), device=gemm1.device, dtype=torch.float32)
    _swiglu_int8[(triton.cdiv(rows, schedule.rows),)](
        gemm1, quant, scale, rows, schedule.rows, schedule.warps,
        schedule.lanes, schedule.vector, rows % schedule.rows == 0,
        schedule.precise_div, backend == "triton", num_warps=schedule.warps, num_stages=1,
        enable_fp_fusion=False)
    return quant, scale
