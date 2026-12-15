# SPDX-License-Identifier: Apache-2.0
"""Checkpoint constraints shared by PCP expert loaders."""


def pcp_load_error(load_config, owner: str, *, option: str = '--load-format') -> str | None:
    """Explain why a loader cannot restore the caller's expert weights."""
    load_format = getattr(load_config, 'load_format', None)
    if load_format in ('sharded_state', 'runai_streamer_sharded'):
        # Even identity placement needs different experts on each PCP rank.
        reason = ('TP/PP shard names do not distinguish PCP ranks and '
                  'pre-sharded weights bypass logical-to-physical expert placement')
    elif load_format == 'tensorizer':
        # Native snapshots also skip the model-level post-load hook.
        reason = 'required layer post-load hooks are bypassed'
    else:
        return None
    return f'{owner} cannot use {option} {load_format} because {reason}. Use safetensors.'
