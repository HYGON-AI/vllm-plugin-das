# SPDX-License-Identifier: Apache-2.0
"""BF16 Qwen3-VL-8B projections. The routing decision uses unflattened weight dimensions."""

import torch
from torch import Tensor
from torch.nn import functional as F

# Logical [out_features, in_features] of the live weight.
TEXT_SHAPES = frozenset({(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)})
VISION_SHAPES = frozenset({(3456, 1152), (4304, 1152), (1152, 4304)})
PROJECTION_SHAPES = TEXT_SHAPES | VISION_SHAPES
MAX_NATIVE_ROWS = 256


def eligible(weight: Tensor) -> bool:
    return (
        weight.dtype == torch.bfloat16
        and weight.is_cuda
        and tuple(weight.shape) in PROJECTION_SHAPES
    )


def _packed_mm(x: Tensor, weight_kn: Tensor, bias: Tensor | None = None) -> Tensor:
    k, n = weight_kn.shape
    # Column-major activations and output preserve the profiled NT rocBLAS keys.
    a = x.reshape(-1, k).t().contiguous().t()
    col = x.new_empty((n, a.shape[0])).t()
    if bias is None:
        torch.mm(a, weight_kn, out=col)
    else:
        # Include bias in the accumulation before the BF16 output is written.
        torch.addmm(bias, a, weight_kn, out=col)
    return col.contiguous().view(*x.shape[:-1], n)


@torch.library.custom_op("vllm_hcu::qwen3_vl_phase_linear_v3", mutates_args=())
def project(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Dispatch inside the op so dynamic M does not specialize the AOT graph."""
    if x.shape[-1] != weight.shape[1]:
        raise ValueError("Unexpected Qwen3-VL projection input width")
    if (
        tuple(weight.shape) in TEXT_SHAPES
        and x.numel() // x.shape[-1] <= MAX_NATIVE_ROWS
    ):
        return F.linear(x, weight, bias)
    # A .data write can bypass version counters, and inference tensors may
    # have none. Keep the transpose inside the op so graph replay reads the
    # live storage on every invocation. Never retain a second weight snapshot.
    return _packed_mm(x, weight.t().contiguous(), bias)


@project.register_fake
def _fake_project(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))
