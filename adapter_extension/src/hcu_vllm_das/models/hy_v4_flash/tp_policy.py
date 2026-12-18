# SPDX-License-Identifier: Apache-2.0
"""Constructor-only agreement for HY4 optimizations that change TP collectives."""

import torch

from ...environment import fp8_fusions_enabled


def agree_tp4_fast_path(
    tp_size: int, eligible: bool, *, require_80_cu: bool = False, check_ar=None
) -> bool:
    """Only the group size may short-circuit the vote, never a local property."""
    if tp_size != 4:
        return False

    from vllm.distributed import get_tp_group

    enabled = eligible and fp8_fusions_enabled() and torch.cuda.is_available()
    if enabled:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        enabled = (
            getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"
            and (not require_80_cu or props.multi_processor_count == 80)
        )
    if enabled and check_ar is not None:
        enabled = check_ar()
    vote = torch.tensor([int(enabled)], device="cpu", dtype=torch.int32)
    torch.distributed.all_reduce(
        vote, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group
    )
    return bool(vote.item())
