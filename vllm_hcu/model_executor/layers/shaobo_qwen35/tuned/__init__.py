# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep optional native and Triton imports out of the default plugin path."""

import logging
import os
from importlib.metadata import version

logger = logging.getLogger(__name__)


def load_for_runner(config, properties, hip_version):
    """Called only after binding._eligible and the channel-FP8 projection checks."""
    if (
        os.getenv("VLLM_HCU_SHAOBO_QWEN35_FP8") != "1"
        or os.getenv("VLLM_HCU_SHAOBO_QWEN35_TUNED") != "1"
    ):
        return None
    text = config.model_config.hf_text_config
    if (
        properties.gcnArchName.split(":")[0] != "gfx946"
        or getattr(properties, "multi_processor_count", None) != 96
        or getattr(text, "intermediate_size", None) != 17408
        or getattr(text, "num_key_value_heads", None) != 4
        or getattr(text, "head_dim", None) != 256
        or getattr(text, "linear_num_value_heads", None) != 48
        or getattr(text, "linear_num_key_heads", None) != 16
    ):
        return None
    try:
        # The algorithm IDs and launch signatures were measured with this build.
        if hip_version != "7.2.26492" or "b95ba2" not in version("vllm"):
            logger.warning(
                "Untested HIP/vLLM build, retaining the original Shaobo path"
            )
            return None
        # Resolve optional imports before installing any per-instance bindings.
        from vllm.model_executor.layers.fused_qk_norm_rope import (
            fused_qk_rmsnorm_rope_gate,  # noqa: F401
        )
        from vllm.v1.kv_cache_interface import KVQuantMode

        from . import conv, runtime, segment  # noqa: F401

        if not hasattr(KVQuantMode, "FP8_PER_TENSOR"):
            return None

        runtime.load_libraries()
    except (ImportError, AttributeError, OSError) as error:
        logger.warning(
            "Shaobo tuned kernels unavailable, retaining original path: %s", error
        )
        return None
    return runtime
