# SPDX-License-Identifier: Apache-2.0
"""Bound temporary FP32 MQA logits independently of the scheduler budget.

The larger choices are opt-in experiments. This module changes neither the
native ABI nor the admission rules for the DeepGEMM P scorer.
"""
import os


def logits_limit_mib():
    value = os.getenv("HCU_HY4_FLASH_DG_MQA_LOGITS_MIB", "128")
    if value not in ("128", "256", "512"):
        raise ValueError("HCU_HY4_FLASH_DG_MQA_LOGITS_MIB must be 128, 256 or 512")
    return int(value)


def bounded_logits_chunk(width, requested_rows):
    """Respect both the caller's row budget and the explicit allocation cap."""
    if type(width) is not int or not 0 < width <= 81920 or width % 64:
        raise ValueError("Expected a positive 64-aligned compressed context width")
    if type(requested_rows) is not int or requested_rows <= 0:
        raise ValueError("Expected a positive caller logits row budget")
    return min(requested_rows, (logits_limit_mib() << 20) // 4 // width)
