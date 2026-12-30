# SPDX-License-Identifier: Apache-2.0
"""Opt-in long ID staging at worker admission, using the pinned local packer."""

from stage_d8_peer import change
from stage_ep8_events import BASES

PACKER = "1ee9535d9c267b489342c287c94e0f4a2e809d867c32f81b9a419fa0f7212b89"


def bind(code):
    anchor = "\n\ndef prepare_runner_binding(config):"
    return change(
        code,
        anchor,
        """
    from .packed_ids import bind_packed_ids
    ids_parallel = context.vllm_config.parallel_config
    if (os.environ.get('HCU_HY4_FLASH_PACKED_TOKEN_IDS') != '1'
        or ids_parallel.data_parallel_size != 8 or ids_parallel.tensor_parallel_size != 1
        or not bind_packed_ids(context.worker.model_runner)):
        raise RuntimeError('Expected the existing int32 staging pool on DP8')
    ids_pool = context.worker.model_runner.req_states.all_token_ids.write_contents
    ids_pool._ep8_pack_rank = ids_parallel.data_parallel_rank
    print(f'EP8_IDS_BOUND {ids_pool._ep8_pack_rank}',flush=True)
"""
        + anchor,
    )


def report(code):
    anchor = "    return type(pool).copy_to_uva(pool, _packed_or_original(x))"
    return change(
        code,
        anchor,
        """    packed = _packed_or_original(x)
    if (packed is not x and hasattr(pool,'_ep8_pack_rank')
            and not getattr(pool,'_ep8_pack_seen',False)):
        print(f'EP8_IDS_HIT {pool._ep8_pack_rank} {len(packed)}',flush=True)
        pool._ep8_pack_seen = True
    return type(pool).copy_to_uva(pool, packed)""",
    )


def cli(src):
    key = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(src, key, '    env["HCU_HY4_FLASH_PACKED_TOKEN_IDS"]="1"\n' + key)


def modifications(base):
    return {
        "deepep1536_phase.py": (BASES[base][1], bind),
        "packed_ids.py": (PACKER, report),
    }


def extensions():
    return {}
