# SPDX-License-Identifier: Apache-2.0
"""Use vLLM's HYV4 Flash types for both get_config and AutoConfig.

The model registry owns runtime selection on v0.36. Parsing or unpickling
checkpoint metadata must not register a second model implementation.
"""
from vllm.models.hy_v4_flash.configs import (
    HYV4FlashConfig,
    HYV4FlashVLConfig,
    SLIDING_ATTENTION,
    SPARSE_ATTENTION,
)

__all__ = [
    "HYV4FlashConfig",
    "HYV4FlashVLConfig",
    "SLIDING_ATTENTION",
    "SPARSE_ATTENTION",
]
