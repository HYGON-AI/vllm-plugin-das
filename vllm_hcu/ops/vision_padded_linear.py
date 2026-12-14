"""Run the unchanged native W8A8 GEMM with exact zero-padded K=4352."""

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=64)
def _padded_weight(weight, pointer, version):
    # Keep the original Parameter/layout intact; cache by object and version.
    return F.pad(weight, (0, 48)).contiguous()


@torch.library.custom_op("vllm_hcu::vision_padded_linear", mutates_args=())
def vision_padded_linear(
    q: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (
        q.ndim in (2, 3)
        and q.shape[-1] == 4352
        and q.dtype == torch.int8
        and q.is_cuda
        and q.is_contiguous()
        and weight.shape == (1152, 4304)
        and weight.dtype == torch.int8
        and weight.device == q.device
        and weight.is_contiguous()
        and scale.shape == (*q.shape[:-1], 1)
        and scale.dtype == torch.float32
        and scale.device == q.device
        and scale.is_contiguous()
        and weight_scale.dtype == torch.float32
        and weight_scale.numel() == 1152
        and weight_scale.device == q.device
        and weight_scale.is_contiguous()
    ):
        raise ValueError("unsupported qualified vision padded W8A8 operands")
    if bias is not None and not (
        bias.shape == (1152,)
        and bias.dtype == torch.bfloat16
        and bias.device == q.device
        and bias.is_contiguous()
    ):
        raise ValueError("unsupported qualified vision FC2 bias")
    from lightop.gemm_ops import hipblaslt_w8a8_gemm

    rows = q.numel() // 4352
    try:
        version = weight._version
    except RuntimeError:
        # Inference tensors are immutable model weights without a version counter.
        version = None
    padded = _padded_weight(weight, weight.data_ptr(), version)
    status, output = hipblaslt_w8a8_gemm(
        q.reshape(rows, 4352),
        padded,
        scale.reshape(rows, 1),
        weight_scale.reshape(1152),
        rows,
        1152,
        4352,
        "NT",
        torch.bfloat16,
    )
    if status is not True or output.shape != (rows, 1152):
        raise RuntimeError("native padded vision W8A8 GEMM failed")
    if bias is not None:
        output = output + bias
    return output.reshape(*q.shape[:-1], 1152)


@vision_padded_linear.register_fake
def _fake(q, scale, weight, weight_scale, bias=None):
    return torch.empty((*q.shape[:-1], 1152), device=q.device, dtype=torch.bfloat16)
