# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Honor explicit worker CPU lists when UniProcExecutor runs in EngineCore."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    apply_once,
    load_exact_module,
    require_callable,
    require_positional_signature,
)

TARGET_MODULE = "vllm.utils.numa_utils"
PATCH_ID = "platform.core_fix.numa.uni_cpu_binding"
TARGETS = (f"{TARGET_MODULE}._get_numactl_enginecore_args",)
_MARKER = "_vllm_hcu_numa_uni_cpu_binding_applied"


def apply_to_module(module: ModuleType) -> bool:
    """Bind an in-process uni worker to its explicit per-GPU CPU list."""

    numa_utils = load_exact_module(TARGET_MODULE, module)
    if getattr(numa_utils, _MARKER, False):
        return False

    original = require_callable(numa_utils, "_get_numactl_enginecore_args", TARGETS[0])
    require_positional_signature(
        original, TARGETS[0], ("parallel_config", "local_rank", "dp_local_rank")
    )
    for name, parameters in (
        ("_get_gpu_index", ("parallel_config", "local_rank", "dp_local_rank")),
        ("_get_numa_node", ("parallel_config", "gpu_index")),
        ("_get_cpu_binding", ("parallel_config", "gpu_index", "numa_nodes")),
    ):
        target = f"{TARGET_MODULE}.{name}"
        helper = require_callable(numa_utils, name, target)
        require_positional_signature(helper, target, parameters)

    @functools.wraps(original)
    def hcu_get_numactl_enginecore_args(
        parallel_config, local_rank: int, dp_local_rank: int | None = None
    ) -> str:
        if (
            parallel_config.distributed_executor_backend == "uni"
            and parallel_config.numa_bind_cpus is not None
        ):
            # UniProcExecutor runs its GPU worker inside EngineCore. There is
            # no worker subprocess where the per-GPU CPU list can take effect.
            gpu_index = numa_utils._get_gpu_index(
                parallel_config, local_rank, dp_local_rank
            )
            numa_node = numa_utils._get_numa_node(parallel_config, gpu_index)
            cpu_binding = numa_utils._get_cpu_binding(
                parallel_config, gpu_index, [numa_node]
            )
            numa_utils.logger.info(
                "Binding EngineCore in-process worker (local_rank=%s, "
                "gpu_index=%s) to CPUs %s and NUMA node %s",
                local_rank,
                gpu_index,
                cpu_binding,
                numa_node,
            )
            return f"--physcpubind={cpu_binding} --membind={numa_node}"

        # Multiprocess executors need EngineCore to retain the NUMA-node CPU
        # superset so each spawned worker can apply its own narrower CPU list.
        return original(parallel_config, local_rank, dp_local_rank)

    numa_utils._get_numactl_enginecore_args = hcu_get_numactl_enginecore_args
    setattr(numa_utils, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    """Install the process-local NUMA compatibility adapter once."""

    numa_utils = load_exact_module(TARGET_MODULE, module)
    return apply_once(
        patch_id=PATCH_ID,
        targets=TARGETS,
        marker_owner=numa_utils,
        marker=_MARKER,
        callback=lambda: apply_to_module(numa_utils),
    )


__all__ = ["PATCH_ID", "TARGETS", "TARGET_MODULE", "apply", "apply_to_module"]
