# SPDX-License-Identifier: Apache-2.0
"""Explicit Flash admission for the legacy and gfx938 MLS W4A8 providers."""

import os


FLAG = 'HCU_HY4_FLASH_EXPERIMENTAL_MEGAMOE'
KEY = 'hy4_flash_megamoe'
BACKEND = 'deep_gemm_mega_moe'
VERSION = '2.1.0+dtk2610.torch2130.2612111218.g1b0abc'
MLS_VERSION = '2.1.0+dtk2610.torch2130.2612181344.g00880b'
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


def _ep8_mls_geometry(config, capacity):
    """Admit only the explicit single-node P8 producer to the MLS provider."""
    if config is None:
        raise RuntimeError('Flash EP8 MLS requires an explicit P8 configuration')
    opts = getattr(config, 'additional_config', None) or {}
    p = config.parallel_config
    from .indexpool_dynamic_gate import ep4_producer
    if ep4_producer(config):
        limit = 16384 if os.environ.get('HCU_HY4_FLASH_PCP4_64K_BUDGET') == '1' else 10240
        if type(capacity) is not int or not 1 <= capacity <= limit:
            raise RuntimeError('Flash EP4 workspace out of bounds')
        return 512, capacity, 16, 1536, 1536, 4
    if (opts.get('hy4_flash_pcp') is not True
            or opts.get('hy4_flash_pcp_ep_ht') is not True
            or opts.get('hy4_flash_megamoe') is not True
            or opts.get('hyv4_flash_engram_ep8') is not True
            or opts.get('hy4_flash_supernode16', False) is not False
            or p.enable_expert_parallel is not True
            or (p.tensor_parallel_size, p.prefill_context_parallel_size,
                p.data_parallel_size, p.pipeline_parallel_size,
                p.decode_context_parallel_size) != (1, 8, 1, 1, 1)
            or getattr(config.kv_transfer_config, 'kv_role', None) != 'kv_producer'
            or type(capacity) is not int or not 1 <= capacity <= 32768):
        raise RuntimeError('Flash EP8 MLS requires opted-in PCP8/EP8 P and a bounded workspace')
    return 512, capacity, 16, 1536, 1536, 8


def validate_provider(config=None, capacity=None):
    from importlib.metadata import version
    from ...moe.dsv41_w4a8_megamoe import native_w4a8_provider

    installed = version('deepgemm')
    mls = installed == MLS_VERSION
    if mls:
        from deepgemm.mega.mega_moe import w4a8_mls_enabled_for_config

        supernode = os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1'
        geometry = ((512, 4608, 16, 1536, 1536, 16) if supernode
                    else _ep8_mls_geometry(config, capacity))
        if (os.environ.get('DG_W4A8_MLS') != '1'
                or os.environ.get('W4A8_HANG_FIX') != '0'
                or not w4a8_mls_enabled_for_config(*geometry)):
            raise RuntimeError('Flash g00880b requires supported gfx938 MLS with legacy retirement disabled')
    elif installed != VERSION:
        raise RuntimeError(f'Flash latent1536 MegaMoE requires the generic W4A8 build {VERSION}')
    for name, default in (('W4A8_BM', '64'), ('W4A8_L1_LAYOUT', 'tile256'),
                          ('W4A8_L1_NGROUP', '1')):
        if os.environ.get(name, default) != default:
            raise ValueError(f'Flash generic W4A8 currently requires {name}={default}')
    retirement = os.environ.get('W4A8_HANG_FIX', '0')
    if retirement not in ('0', '1'):
        raise ValueError('W4A8_HANG_FIX must be 0 or 1')
    for name in ('DG_MEGA_PEER_MEMORY', 'MEGAMOE_HCU_PEER_MEMORY'):
        supernode = os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16') == '1'
        expected = ('ipc', 'fabric', 'rpc') if supernode else ('ipc',)
        if os.environ.get(name, 'ipc') not in expected:
            raise ValueError('Flash PCP16 requires explicit hive-validated IPC or fabric; PCP8 requires IPC')
    if os.environ.get('DG_SF_DIV16_OFF', '0') != '0':
        raise ValueError('Flash CT MegaMoE requires native HIPC scale compensation')
    mega = native_w4a8_provider()
    if supernode and os.environ.get('DG_MEGA_PEER_MEMORY', 'ipc') in ('fabric', 'rpc'):
        for name in ('allocate_hip_fabric_buffer', 'open_hip_fabric_handles', 'close_hip_fabric_handles'):
            if not callable(getattr(mega._C, name, None)):
                raise RuntimeError('Flash supernode requires native fabric binding: ' + name)
    if mls:
        for name in ('w4a8_mls_repack_weights', 'w4a8_mls_prepare_and_preprocess',
                     'w4a8_mls_layout_sizes', 'w4a8_mls_launch'):
            if not callable(getattr(mega._C, name, None)):
                raise RuntimeError(f'Missing W4A8 MLS entry {name}')
    if retirement == '1':
        for name in RETIREMENT_SYMBOLS:
            if not callable(getattr(mega._C, name, None)):
                raise RuntimeError(f'Flash W4A8 retirement requires deepgemm.mega._C.{name}')
    return mega
