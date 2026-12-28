# SPDX-License-Identifier: Apache-2.0
"""Shared packed INT4 storage and workspace for DeepEP HT and LL."""
from dataclasses import dataclass
from math import prod

import torch


@dataclass(frozen=True)
class WeightBundle:
    w1: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s2: torch.Tensor

    def validate(self, w1, w2, s1, s2):
        for expected, actual in zip((self.w1, self.w2, self.s1, self.s2), (w1, w2, s1, s2)):
            if actual is not expected:
                raise RuntimeError("W4A8 packed parameters changed after kernel construction")


def reserve_ht_workspace(moe):
    from .ct_w4a8_runtime import (
        HcuCTContiguousExperts, contiguous_aligned_rows, contiguous_workspace_shapes,
    )
    from vllm.v1.worker.workspace import current_workspace_manager

    manager = current_workspace_manager()
    if manager.is_locked():
        return
    tokens = moe.max_num_tokens * moe.moe_parallel_config.dp_size
    rows = contiguous_aligned_rows(
        tokens, moe.experts_per_token, moe.num_local_experts, HcuCTContiguousExperts.ALIGNMENT,
    )
    scratch, intermediate, output = contiguous_workspace_shapes(
        tokens, rows, 2 * moe.intermediate_size_per_partition, moe.hidden_dim,
    )
    shared = max(prod(scratch), prod(output))
    manager.get_simultaneous(((shared,), moe.in_dtype), (intermediate, moe.in_dtype))
