# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qualified channel-wise FP8 tiles for the gfx946 Qwen projection shapes."""

from functools import lru_cache
import os

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
)


logger = init_logger(f"vllm.{__name__}")
SELECTED_TILES = {
    (64, 14336, 5120): (64, 64, 128, 4),
    (64, 16384, 5120): (64, 64, 128, 4),
    (64, 34816, 5120): (64, 128, 128, 4),
    (128, 5120, 6144): (64, 128, 256, 4),
    (128, 14336, 5120): (128, 64, 128, 4),
    (128, 16384, 5120): (128, 64, 128, 4),
    (128, 34816, 5120): (128, 64, 128, 4),
    (256, 5120, 6144): (64, 128, 256, 4),
    (256, 14336, 5120): (64, 128, 128, 4),
    (256, 34816, 5120): (128, 64, 128, 4),
}


@lru_cache(maxsize=8)
def _is_gfx946(device):
    architecture = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return architecture.split(":", 1)[0] == "gfx946"


def try_gfx946_qwen_fp8(activation, weight, activation_scale, weight_scale, output_dtype, bias):
    if os.getenv("VLLM_HCU_GFX946_QWEN_FP8_TILES", "0") != "1":
        return None
    rows, inner = activation.shape
    channels = weight.shape[1]
    tile = SELECTED_TILES.get((rows, channels, inner))
    if (
        tile is None
        or bias is not None
        or output_dtype != torch.bfloat16
        or not activation.is_cuda
        or not activation.is_contiguous()
        or weight.stride() != (1, inner)
        or activation_scale.shape != (rows, 1)
        or weight_scale.shape != (channels, 1)
        or not activation_scale.is_contiguous()
        or not weight_scale.is_contiguous()
        or not _is_gfx946(activation.device)
    ):
        return None
    tile_m, tile_n, tile_k, warps = tile
    output = torch.empty((rows, channels), device=activation.device, dtype=output_dtype)
    grid = (triton.cdiv(rows, tile_m) * triton.cdiv(channels, tile_n),)
    scaled_mm_kernel[grid](
        activation, weight, activation_scale, weight_scale, output, None,
        rows, channels, inner, *activation.stride(), *weight.stride(),
        *output.stride(), tl.float32, BLOCK_SIZE_M=tile_m, BLOCK_SIZE_N=tile_n,
        BLOCK_SIZE_K=tile_k, BLOCK_SIZE_SCALE_A=tile_m, BLOCK_SIZE_SCALE_B=tile_n,
        USE_TD=False, B_T=True, num_warps=warps,
    )
    logger.info_once("gfx946 tuned channel-wise FP8 M=%s N=%s K=%s, tile=%s",
                     rows, channels, inner, tile)
    return output
