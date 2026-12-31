# SPDX-License-Identifier: Apache-2.0
"""Explicit whole-node sixteen-rank Flash integration under qualification."""
import os


FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16'
KEY = 'hy4_flash_supernode16'


def enabled(config):
    value = (getattr(config, 'additional_config', None) or {}).get(KEY, False)
    if type(value) is not bool:
        raise ValueError('hy4_flash_supernode16 must be a boolean')
    requested = os.environ.get(FLAG) == '1'
    if requested != value:
        raise ValueError('Flash supernode16 requires both explicit environment and config opt-ins')
    return requested
