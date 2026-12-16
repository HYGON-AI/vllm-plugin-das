# SPDX-License-Identifier: Apache-2.0
"""Explicit eager HiSparse activation for native sparse HY4."""
from hcu_adapter.extensions import ExtensionSpec

_active = False


def activate(context):
    global _active
    if (
        "hy4-hisparse" not in context.requested_capabilities
        and "das_hcu_hy4_hisparse" not in context.requested_extensions
    ):
        return
    from .models.hy_v4_flash import dfly_compat, hisparse_config_compat, hisparse_planner_compat
    from hcu_adapter.kernels.hisparse import ensure_hisparse_ops

    ensure_hisparse_ops()
    # Flash can stay dormant until config parsing or worker restore. Publish
    # its DFly KV wrappers before the planner records their identities.
    dfly_compat.install_compat()
    hisparse_planner_compat.install_compat()
    hisparse_config_compat.install_compat()
    _active = True


def check_health():
    from .models.hy_v4_flash import hisparse_config_compat, hisparse_planner_compat

    if _active:
        from .models.hy_v4_flash import dfly_compat

        dfly_compat.check_health()
    elif hisparse_planner_compat._state is None:
        return
    hisparse_planner_compat.check_health()
    hisparse_config_compat.check_health()


def extension_spec():
    return ExtensionSpec(
        name="das-hcu-hy4-hisparse",
        api_version=1,
        # Snapshot KV bindings after both DFly (103) and Flash (72) can wrap them.
        priority=70,
        capabilities=frozenset({"hy4-hisparse"}),
        activate=activate,
        check_health=check_health,
    )
