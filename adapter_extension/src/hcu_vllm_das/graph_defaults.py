# SPDX-License-Identifier: Apache-2.0
"""Extend Core's breakable graph defaults for registered HCU backports."""

from functools import wraps

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.native_namespace import bind_native


def register_breakable_architectures(module, names, *, when=None):
    """Leave graph mode, platform defaults and explicit opt-outs to Core."""
    owner = module.VllmConfig
    original = owner._uses_breakable_cudagraph_by_default
    registered = getattr(original, "_hcu_breakable_rules", ())
    rule = (frozenset(names), when)
    if rule in registered:
        return
    # Reuse Core's outer/text architecture matching independently for each
    # rule. A conditional extension must never widen another model's defaults.
    native = getattr(original, "_hcu_breakable_native", original)
    matches = bind_native(
        native, {"default_breakable_cudagraph_architectures": lambda: rule[0]}
    )

    @wraps(native)
    def policy(config):
        return original(config) or (
            type(module.current_platform).__module__ == "hcu_adapter.bridges.vllm"
            and hcu_env.vllm_custom_ops_allowed()
            and matches(config)
            and (when is None or when(config))
        )

    policy._hcu_breakable_native = native
    policy._hcu_breakable_rules = (*registered, rule)
    owner._uses_breakable_cudagraph_by_default = policy
