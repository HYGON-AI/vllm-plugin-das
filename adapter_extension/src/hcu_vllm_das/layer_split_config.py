# SPDX-License-Identifier: Apache-2.0
"""Layer Split startup and prefill scheduling options."""

import os
from sys import float_info

from .adapter_api import optional_adapter_module
from .environment import DSV41_SLO_SWITCH, _flag

KEY = 'hcu_layer_split'
FLAG = '--enable-layer-split'


def prefill_policy_options(config):
    """Resolve the same prefill requests before and after scheduler selection."""
    additional = getattr(config, 'additional_config', None) or {}
    wait_ms = additional.get('hcu_prefill_batch_wait_ms', 0)
    if (isinstance(wait_ms, bool) or not isinstance(wait_ms, (int, float))
            or not 0 <= wait_ms <= float_info.max):
        raise ValueError('hcu_prefill_batch_wait_ms requires a finite, nonnegative number')
    preset = _flag(DSV41_SLO_SWITCH, default=False)
    spf_requested = os.getenv('AX_TRA155_SPF', '1' if preset else '0') == '1'
    return wait_ms, preset, spf_requested


def validate_standalone_prefill(config, *, has_split):
    wait_ms, preset, spf_requested = prefill_policy_options(config)
    if has_split:
        return
    requested = []
    if spf_requested:
        requested.append(DSV41_SLO_SWITCH if preset else 'AX_TRA155_SPF')
    if wait_ms:
        requested.append('hcu_prefill_batch_wait_ms')
    if requested:
        raise ValueError(f"Standalone DeepSeek V4.1 requires {FLAG} for {', '.join(requested)}")


def layer_split_enabled(config):
    additional = getattr(config, 'additional_config', None)
    if not isinstance(additional, dict) or KEY not in additional:
        return False
    options = additional[KEY]
    if (not isinstance(options, dict) or options.keys() != {'enabled'}
            or type(options['enabled']) is not bool):
        raise ValueError('hcu_layer_split requires exactly one boolean field: enabled')
    return options['enabled']


def _validate_config(config):
    if layer_split_enabled(config):
        from .v41_pcp import validate_layer_split_policy
        from .dsa_cache_layer_split import split_config

        validate_layer_split_policy(config)
        if split_config(config) is None:
            raise ValueError('Layer Split requires PCP>1 and KV source layers')


def adapter_hooks():
    cli = optional_adapter_module('hcu_adapter.bridges.vllm_cli')
    layout = optional_adapter_module('hcu_adapter.bridges.vllm_kv_cache')
    return (cli, layout) if cli is not None and layout is not None else None


def register_cli():
    hooks = adapter_hooks()
    if hooks is None:
        return None
    cli, layout = hooks
    cli.register_config_switch(FLAG, KEY,
                               help='Shard DeepSeek V4.1 KV cache layers across PCP ranks.',
                               validate=_validate_config)
    return layout
