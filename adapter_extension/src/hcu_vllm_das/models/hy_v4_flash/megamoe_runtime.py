# SPDX-License-Identifier: Apache-2.0
"""Explicit Flash PCP8 admission for the generic gfx936 W4A8 provider."""

from functools import lru_cache
import os


BACKEND = 'deep_gemm_mega_moe'
RETIREMENT_SYMBOLS = ('w4a8_mega_moe_hang_fix', 'w4a8_mega_moe_hang_fix_generic',
    'w4a8_hang_fix_prepare', 'w4a8_hang_fix_init',
    'w4a8_hang_fix_context_size', 'w4a8_hang_fix_control_words')


def requested(config):
    return getattr(getattr(config, 'kernel_config', None), 'moe_backend', None) == BACKEND


def selected_backend(config):
    if not requested(config):
        return 'deep_gemm'
    from .pcp_ep_ht_runtime import requested as pcp_requested

    if not pcp_requested(config):
        raise ValueError('Flash MegaMoE currently admits only the explicit PCP8/EP8 producer')
    return BACKEND


@lru_cache(maxsize=16)
def _check_w4a8_layout(query, shape):
    # Query the same native layout as the IPC buffer constructor. This runs
    # once per provider and shape, before packing weights or opening IPC.
    try:
        _, _, slice_buffer = query(*shape)
    except (RuntimeError, ValueError, TypeError) as error:
        ranks, experts, capacity, topk, hidden, intermediate = shape
        raise RuntimeError(
            f'DeepGEMM W4A8 MegaMoE cannot size the requested layout '
            f'(H={hidden}, IH={intermediate}, topk={topk}, experts={experts}, '
            f'ranks={ranks}, tokens={capacity}): {error}'
        ) from error
    if not callable(slice_buffer):
        raise RuntimeError('DeepGEMM W4A8 MegaMoE returned an invalid buffer layout')


def validate_provider(moe, capacity):
    from ...moe.dsv41_w4a8_megamoe import native_w4a8_provider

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
    shape = (moe.ep_size, moe.num_experts, capacity, moe.experts_per_token,
             moe.hidden_dim, moe.intermediate_size_per_partition)
    _check_w4a8_layout(mega._C.get_symm_buffer_size_for_w4a8_mega_moe, shape)
    if retirement == '1':
        for name in RETIREMENT_SYMBOLS:
            if not callable(getattr(mega._C, name, None)):
                raise RuntimeError(f'Flash W4A8 retirement requires deepgemm.mega._C.{name}')
    return mega
