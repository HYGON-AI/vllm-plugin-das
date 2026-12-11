# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from . import rotary_embedding
from . import silu_and_mul
from . import gemma_rms_norm
from . import rms_norm
from . import rms_norm_gated

from vllm_hcu.platforms import envs as _gemm_envs

if _gemm_envs.VLLM_HCU_MLP_DOWN_SPLITK:
    from . import qwen3_vl_down_splitk

    qwen3_vl_down_splitk.activate()

if _gemm_envs.VLLM_HCU_ATTN_GEMM_TUNED:
    from . import qwen3_vl_attn_gemm_tuned

    qwen3_vl_attn_gemm_tuned.activate()
