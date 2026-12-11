# SPDX-License-Identifier: Apache-2.0
"""Explicit Flash PCP8 admission for the generic gfx936 W4A8 provider."""

import os


FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_MEGAMOE'
KEY = 'hy4_flash_megamoe'
BACKEND = 'deep_gemm_mega_moe'
VERSION = '2.1.0+dtk2610.torch2130.2612111218.g1b0abc'
RETIREMENT_SYMBOLS = ('w4a8_mega_moe_hang_fix', 'w4a8_mega_moe_hang_fix_generic',
    'w4a8_hang_fix_prepare', 'w4a8_hang_fix_init',
    'w4a8_hang_fix_context_size', 'w4a8_hang_fix_control_words')


def requested(config):
    value = (getattr(config, 'additional_config', None) or {}).get(KEY, False)
    if type(value) is not bool:
        raise ValueError(f'{KEY} must be a boolean')
    enabled = os.environ.get(FLAG) == '1'
    if enabled != value:
        raise ValueError('Flash MegaMoE requires both the environment and additional-config opt-in')
    return enabled


def selected_backend(config):
    if not requested(config):
        return 'deep_gemm'
    from .pcp_ep_ht_runtime import requested as pcp_requested

    if not pcp_requested(config):
        raise ValueError('Flash MegaMoE currently admits only the explicit PCP8/EP8 producer')
    return BACKEND


def validate_provider():
    from importlib.metadata import version
    from ...moe.dsv41_w4a8_megamoe import native_w4a8_provider

    if version('deepgemm') != VERSION:
        raise RuntimeError(f'Flash latent1536 MegaMoE requires the generic W4A8 build {VERSION}')
    for name, default in (('W4A8_BM', '64'), ('W4A8_L1_LAYOUT', 'tile256'),
                          ('W4A8_L1_NGROUP', '1')):
        if os.environ.get(name, default) != default:
            raise ValueError(f'Flash generic W4A8 currently requires {name}={default}')
    retirement = os.environ.get('W4A8_HANG_FIX', '0')
    if retirement not in ('0', '1'):
        raise ValueError('W4A8_HANG_FIX must be 0 or 1')
    for name in ('DG_MEGA_PEER_MEMORY', 'MEGAMOE_HCU_PEER_MEMORY'):
        if os.environ.get(name, 'ipc') != 'ipc':
            raise ValueError('Flash PCP8 MegaMoE currently requires single-node IPC peer memory')
    if os.environ.get('DG_SF_DIV16_OFF', '0') != '0':
        raise ValueError('Flash CT MegaMoE requires native HIPC scale compensation')
    mega = native_w4a8_provider()
    if retirement == '1':
        for name in RETIREMENT_SYMBOLS:
            if not callable(getattr(mega._C, name, None)):
                raise RuntimeError(f'Flash W4A8 retirement requires deepgemm.mega._C.{name}')
    return mega
