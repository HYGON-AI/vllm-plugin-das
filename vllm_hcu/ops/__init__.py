# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import os

from . import rotary_embedding
from . import silu_and_mul
from . import gemma_rms_norm
from . import rms_norm
from . import rms_norm_gated

if os.getenv("VLLM_HCU_VISION_ROPE") == "1":
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from .vision_rope import HcuApplyRotaryEmb

    ApplyRotaryEmb.register_oot(HcuApplyRotaryEmb)
