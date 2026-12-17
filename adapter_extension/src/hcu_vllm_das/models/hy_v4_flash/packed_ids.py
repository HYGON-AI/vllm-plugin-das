# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-instance int32 CPU token staging for MRV2 text workers."""
import os
from array import array
from types import MethodType

import numpy as np


def _packed_or_original(ids):
    # Only large lists need acceleration. On CPython an unsigned array packs a
    # list of normal, non-negative token IDs without a Python-level loop.
    if type(ids) is not list or len(ids) < 8192:
        return ids
    try:
        packed = array('I', ids)
    except (OverflowError, ValueError, TypeError):
        # Negative placeholders, special objects or non-integral IDs follow
        # exactly the original path. No UVA slot has advanced at this point.
        return ids
    words = np.frombuffer(packed, dtype=np.int32)
    if words.min() < 0:
        # Preserve Core's own validation of values outside signed int32.
        return ids
    return words


def _packed_copy_to_uva(pool, x):
    # Core owns size growth, host copy, buffer cycling and the device view.
    return type(pool).copy_to_uva(pool, _packed_or_original(x))


def _native_copy_to_uva(pool, x):
    if type(x) is list and len(x) >= 8192:
        raw = pool._hy4_pack_ids(x)
        if raw is not None:
            x = np.frombuffer(raw, dtype=np.int32)
            if not pool._hy4_pack_seen:
                from vllm.logger import init_logger
                init_logger(__name__).info('HY4 Flash P native int32 first payload n=%d', len(x))
                pool._hy4_pack_seen = True
    # Exactly one Core call, including on fallback. Never retry after slot advancement.
    return type(pool).copy_to_uva(pool, x)


def bind_packed_ids(runner, *, native=False):
    import torch
    from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBufferPool

    target = getattr(getattr(runner, 'req_states', None), 'all_token_ids', None)
    pool = getattr(target, 'write_contents', None)
    if (type(target) is not StagedWriteTensor or type(pool) is not UvaBufferPool
            or target.dtype != torch.int32 or pool.dtype != torch.int32
            or array('I').itemsize != 4 or type(target._staged_write_contents) is not list):
        return False
    hook = _native_copy_to_uva if native else _packed_copy_to_uva
    if 'copy_to_uva' in vars(pool):
        return getattr(pool.copy_to_uva, '__func__', None) is hook
    if native:
        from ._hy4_ids import pack
        pool._hy4_pack_ids = pack
        pool._hy4_pack_seen = False
    pool.copy_to_uva = MethodType(hook, pool)
    return True


def _bind_prefill(context):
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    config = context.vllm_config
    runner = context.worker.model_runner
    p = config.parallel_config
    if (type(runner) is not GPUModelRunner or not config.use_v2_model_runner
            or config.model_config.hf_text_config.model_type != 'hy_v4_flash'
            or p.prefill_context_parallel_size != 16 or p.data_parallel_size != 1
            or p.tensor_parallel_size != 1 or not p.enable_expert_parallel):
        return
    if os.environ.get('HCU_HY4_FLASH_P_PACKED_IDS') == 'native':
        if not bind_packed_ids(runner, native=True):
            raise RuntimeError('incompatible HY4 Flash P native int32 staging pool')
        init_logger(__name__).info_once('HY4 Flash P native int32 staging bound')
        return
    active = bind_packed_ids(runner)
    init_logger(__name__).info_once('HY4 Flash P packed token staging enabled=%s', active)


def prepare_prefill(config):
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load, require_post_model_load
    from ...environment import custom_ops_enabled
    from .supernode16 import enabled

    if custom_ops_enabled() and enabled(config):
        require_post_model_load(config)
        register_post_model_load('hy4-flash-prefill-packed-ids', _bind_prefill)
