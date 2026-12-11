# SPDX-License-Identifier: Apache-2.0
"""Admission for the qualified Qwen4 dense INT8 and packed INT4 profiles."""

import os


def is_ct_decode_config(config):
    """Admit only the plugin's CT format, with an explicit rollback switch."""
    if os.getenv("HCU_QWEN4_CT_DECODE_FUSION", "0") != "1":
        return False
    from .ct_w4a8 import Qwen4CTW4A8Config

    return type(config) is Qwen4CTW4A8Config


def is_int8_decode_config(config):
    from ..slimquant import SlimQuantConfig

    return isinstance(config, SlimQuantConfig) or is_ct_decode_config(config)
