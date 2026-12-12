# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Select the qualified gfx946 GDN kernel using the active verifier shape."""

from functools import lru_cache
import os

import torch


@lru_cache(maxsize=8)
def _is_gfx946(device):
    architecture = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return architecture.split(":", 1)[0] == "gfx946"


def prefer_boltops_qwen_verification(arguments):
    if os.getenv("VLLM_HCU_GFX946_QWEN_GDN_AUTO", "0") != "1":
        return False
    state_indices = arguments["ssm_state_indices"]
    state = arguments["initial_state"]
    q = arguments["q"]
    v = arguments["v"]
    return (
        state_indices is not None
        and state_indices.ndim == 2
        and state_indices.shape[1] == 4
        and 16 <= state_indices.shape[0] <= 64
        and arguments["num_accepted_tokens"] is not None
        and state is not None
        and state.dtype == torch.float32
        and q.dtype == torch.bfloat16
        and q.ndim == v.ndim == 4
        and q.shape[-2:] == (16, 128)
        and v.shape[-2:] == (48, 128)
        and q.is_cuda
        and _is_gfx946(q.device)
    )
