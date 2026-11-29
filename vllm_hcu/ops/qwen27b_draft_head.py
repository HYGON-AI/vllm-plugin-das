"""FP8 short-list followed by BF16 reranking for a single-rank draft vocabulary."""

import torch

from .qwen27b_small_m_fp8 import row_major_fp8
from vllm import _custom_ops as ops

@torch.inference_mode()
def requantize_weight_(
    weight: torch.Tensor, quantized: torch.Tensor, scales: torch.Tensor
) -> None:
    for begin in range(0, weight.shape[0], 4096):
        chunk = slice(begin, begin + 4096)
        rows = weight[chunk].float()
        scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 448.0
        quantized[chunk] = (rows / scale).clamp(-448.0, 448.0).to(quantized.dtype)
        scales[chunk] = scale


def prepare_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
    scales = torch.empty((weight.shape[0], 1), device=weight.device, dtype=torch.float32)
    requantize_weight_(weight, quantized, scales)
    return quantized, scales


def fp8_logits(hidden: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    fp8, scale = ops.scaled_fp8_quant(hidden.contiguous(), use_per_token_if_dynamic=True)
    return row_major_fp8(fp8, weight, scale, scales)


def top_tokens(hidden: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor,
               scales: torch.Tensor) -> torch.Tensor:
    logits = fp8_logits(hidden, packed, scales)
    indices = logits.topk(16, dim=-1, sorted=False).indices
    # Sorting token IDs preserves first-index argmax for ties, including NaNs.
    indices = indices.sort(dim=-1).values
    bf16_rows = weight[indices]
    precise = torch.bmm(hidden.unsqueeze(1), bf16_rows.transpose(1, 2)).squeeze(1)
    return indices.gather(-1, precise.argmax(dim=-1, keepdim=True)).squeeze(-1)
