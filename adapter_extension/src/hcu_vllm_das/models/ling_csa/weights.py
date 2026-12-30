# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pair split Ling projections before Core's native loader (vllm#77379)."""
from collections.abc import Iterable

import torch


def merge_ling_mla_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Merge Ling's split `w_kc`/`w_vc` into `kv_b_proj.weight`."""
    pending: dict[str, tuple[str, torch.Tensor]] = {}
    completed: set[str] = set()
    fused = ".kv_b_proj.weight"
    for name, weight in weights:
        if not name.endswith((".w_kc", ".w_vc", fused)):
            yield name, weight
            continue

        # Transforms run before WeightsMapper renames attention to self_attn.
        if name.endswith(fused):
            prefix, part = name.removesuffix(fused), None
        else:
            prefix, _, part = name.rpartition(".")
        if prefix == "attention" or prefix.endswith(".attention"):
            prefix = prefix.removesuffix("attention") + "self_attn"
        target = prefix + fused
        if target in completed or (part is None and target in pending):
            raise ValueError(f"Duplicate Ling MLA projection: {name} -> {target}")

        if part is not None:
            if target not in pending:
                pending[target] = (part, weight)
                continue
            other_part, other = pending.pop(target)
            if part == other_part:
                raise ValueError(f"Duplicate Ling MLA projection: {name}")
            key, value = (weight, other) if part == "w_kc" else (other, weight)
            if key.ndim != 3 or value.ndim != 3:
                raise ValueError(f"Expected rank-3 Ling MLA projections: {target}")
            if key.shape[0] != value.shape[0] or key.shape[2] != value.shape[1]:
                raise ValueError(
                    f"Incompatible Ling MLA shapes for {target}: "
                    f"{key.shape} and {value.shape}"
                )
            if key.dtype != value.dtype:
                raise ValueError(
                    f"Incompatible Ling MLA dtypes for {target}: "
                    f"{key.dtype} and {value.dtype}"
                )
            weight = torch.cat((key, value.transpose(1, 2)), dim=1).flatten(0, 1)
        completed.add(target)
        yield target, weight
    if pending:
        raise ValueError(
            "Incomplete Ling MLA split projections: " + ", ".join(sorted(pending))
        )
