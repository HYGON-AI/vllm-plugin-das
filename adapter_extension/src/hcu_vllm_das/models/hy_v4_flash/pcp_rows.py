# SPDX-License-Identifier: Apache-2.0
"""Uniform, rank-ordered PCP row transfers for the HY4 Flash cache writers."""

import torch


def gather_rows(group, rows: torch.Tensor) -> torch.Tensor:
    """Submit on the writer's stream using the group's existing transport.

    These writers gather contiguous rows along dim 0. There is no transpose,
    reduction or separate communication stream. Preserve the coordinator path
    when the group has no active PyNccl communicator.
    """
    source = rows.contiguous()
    device_comm = getattr(group, "device_communicator", None)
    transport = getattr(device_comm, "pynccl_comm", None)
    if transport is None or transport.disabled:
        return group.all_gather(source, dim=0)

    target = source.new_empty((group.world_size * source.shape[0], *source.shape[1:]))
    transport.all_gather(target, source)
    return target
