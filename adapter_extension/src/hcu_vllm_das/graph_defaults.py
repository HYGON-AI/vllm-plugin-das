# SPDX-License-Identifier: Apache-2.0
"""Extend Core's breakable graph defaults for registered HCU backports."""

from hcu_adapter.infra import hcu_env
from hcu_adapter.infra.native_namespace import bind_native


def register_breakable_architectures(module, names):
    """Leave graph mode, platform defaults and explicit opt-outs to Core."""
    owner = module.VllmConfig
    original = owner._uses_breakable_cudagraph_by_default
    registered = getattr(original, "_hcu_breakable_architectures", frozenset())
    combined = registered.union(names)
    if combined == registered:
        return
    defaults = module.default_breakable_cudagraph_architectures

    def architectures():
        native = defaults()
        if (type(module.current_platform).__module__ == "hcu_adapter.bridges.vllm"
                and hcu_env.vllm_custom_ops_allowed()):
            return native | combined
        return native

    policy = bind_native(
        original, {"default_breakable_cudagraph_architectures": architectures}
    )
    policy._hcu_breakable_architectures = combined
    owner._uses_breakable_cudagraph_by_default = policy
