# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from vllm_hcu.platforms import envs as henvs

from . import rotary_embedding
from . import silu_and_mul
from . import gemma_rms_norm
from . import rms_norm
from . import rms_norm_gated

if henvs.vision_rope_enabled():
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from .vision_rope import HcuApplyRotaryEmb

    ApplyRotaryEmb.register_oot(HcuApplyRotaryEmb)
