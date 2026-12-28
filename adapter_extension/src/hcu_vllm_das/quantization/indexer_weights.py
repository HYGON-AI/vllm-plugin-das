# SPDX-License-Identifier: Apache-2.0
"""Adapt channel INT8 checkpoint rows to Core's replicated BF16 indexer."""
from collections.abc import Iterable, Iterator

import torch


def bf16_indexer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Join only wk weight/scale pairs. Preserve all other projection formats."""
    pending: dict[str, torch.Tensor] = {}
    for name, tensor in weights:
        scale = name.endswith(".indexer.wk.weight_scale")
        quantized = name.endswith(".indexer.wk.weight") and tensor.dtype == torch.int8
        if not (scale or quantized):
            yield name, tensor
            continue
        key = name.removesuffix("_scale")
        other = key if scale else key + "_scale"
        if other not in pending:
            if name in pending:
                raise ValueError(f"duplicate indexer tensor {name}")
            pending[name] = tensor
            continue
        partner = pending.pop(other)
        matrix, factors = (partner, tensor) if scale else (tensor, partner)
        if (matrix.ndim != 2 or not factors.is_floating_point()
                or factors.shape != (matrix.shape[0], 1)):
            raise ValueError(f"expected a per-output-channel scale for {key}")
        # The upstream post-load hook fuses wk with its BF16 weights_proj.
        yield key, (matrix.float() * factors.to(matrix.device, torch.float32)).bfloat16()
    if pending:
        raise ValueError(f"unpaired INT8 indexer tensors: {sorted(pending)}")
