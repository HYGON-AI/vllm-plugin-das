# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""SiTU staging whose only consumer is the masked W4A8 down GEMM."""

from __future__ import annotations

import os

import torch
from vllm.logger import init_logger

from vllm_hcu.platforms import envs as henvs

logger = init_logger(__name__)


def masked_situ_mul_quant(
    input: torch.Tensor,
    masked_m: torch.Tensor,
    situ_beta: float,
    situ_linear_beta: float,
    expect_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize valid rows without initializing the unused scale padding.

    LightOP writes every scale in ``[0, masked_m[e])`` and leaves padding
    untouched. The immediately following masked down GEMM uses the same
    counts and reads only those valid rows. Supplying an empty scale buffer
    avoids LightOP's otherwise unconditional ``torch.full(..., 1.0)``.
    This helper must not be used for a consumer that scans padded rows.
    """
    from lightop.activation import fuse_situ_mul_quant_ep

    kwargs = {}
    if henvs.optional_custom_op_enabled(
        os.environ.get("VLLM_HCU_K3_MOE_SKIP_SCALE_FILL", "1").strip().lower()
        in ("1", "true")
    ):
        kwargs["scales"] = torch.empty(
            (*input.shape[:2], 1), dtype=torch.float32, device=input.device
        )
        logger.info_once("Kimi masked SiTU quantization: skipping padding scale fill")
    return fuse_situ_mul_quant_ep(
        input,
        masked_m=masked_m,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        expect_m=expect_m,
        **kwargs,
    )
