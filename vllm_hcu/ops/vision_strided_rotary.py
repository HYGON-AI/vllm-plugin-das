# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Use the installed rotary implementation without materializing Q/K inputs."""

import os

import torch
import triton
from vllm.logger import init_logger

logger = init_logger("vllm." + __name__)


def _rotary_block_m(rows):
    enabled = os.environ.get("VLLM_HCU_VISION_ROPE_TILE8", "0").lower() in (
        "1",
        "true",
    )
    return 8 if enabled and rows >= 1024 else 4


def _rotary_contiguous_output(qkv, cos, sin):
    # Installed Triton kernel: original tile4, qualified opt-in tile8.
    # empty_like(strided_qk) would preserve a different dimension order; provide
    # the original contiguous output explicitly so downstream FA is unchanged.
    from flash_attn.ops.triton.rotary import rotary_kernel

    rows = qkv.shape[0]
    block_m = _rotary_block_m(rows)
    qk = qkv.view(rows, 3, 16, 72)[:, :2].permute(1, 0, 2, 3)
    output = torch.empty((2, rows, 16, 72), device=qkv.device, dtype=qkv.dtype)
    with torch.cuda.device(qkv.device.index):
        rotary_kernel[(triton.cdiv(rows, block_m), 2, 16)](
            output,
            qk,
            cos,
            sin,
            None,
            0,
            rows,
            72,
            rows,
            *output.stride(),
            *qk.stride(),
            128,
            False,
            False,
            False,
            False,
            block_m,
            num_warps=4,
        )
    if block_m == 8:
        logger.info_once("HCU vision rotary tile8 selected from %s", __file__)
    return output


@torch.library.custom_op("vllm_hcu::vision_strided_rotary", mutates_args=())
def vision_strided_rotary(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rows = qkv.shape[0]
    if not (
        qkv.ndim == 3
        and qkv.shape[1:] == (1, 3456)
        and qkv.dtype == torch.bfloat16
        and qkv.is_cuda
        and qkv.is_contiguous()
        and 0 < rows <= 524280
        and cos.shape == sin.shape == (rows, 36)
        and cos.dtype == sin.dtype == qkv.dtype
        and cos.device == sin.device == qkv.device
        and cos.is_contiguous()
        and sin.is_contiguous()
    ):
        raise ValueError("unsupported qualified Qwen BF16 strided vision rotary")
    from flash_attn.ops.triton.rotary import apply_rotary

    qk = qkv.view(rows, 3, 16, 72)[:, :2].permute(1, 0, 2, 3)
    output = _rotary_contiguous_output(qkv, cos, sin)
    if not output.is_contiguous():
        raise RuntimeError("installed rotary did not return contiguous Q/K")
    if os.environ.get("VLLM_HCU_VISION_STRIDED_ROPE_AUDIT") == "1":
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        reference = apply_rotary(qk.contiguous(), cos, sin, interleaved=False)
        with gpu_sync_allowed():
            if not torch.equal(output.view(torch.int16), reference.view(torch.int16)):
                raise RuntimeError("strided vision rotary changed output bits")
        logger.info(
            "HCU vision strided rotary audit bitwise equal rows=%d tile_m=%d",
            rows,
            _rotary_block_m(rows),
        )
    return output


@vision_strided_rotary.register_fake
def _fake(qkv, cos, sin):
    return torch.empty((2, qkv.shape[0], 16, 72), device=qkv.device, dtype=qkv.dtype)
