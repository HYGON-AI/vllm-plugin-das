# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen4 GDN weights partitioned by head across PCP, independent of TP group.

Projection modules allocate their local dimensions before the ordinary HCU
quantization/layout lifecycle. Checkpoint slices are selected before handing
them to the native loaders, including per-channel INT8 scales.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)


def select_head_slice(tensor: torch.Tensor, axis: int, size: int, rank: int):
    if size < 1 or not 0 <= rank < size or tensor.shape[axis] % size:
        raise ValueError(
            f"Invalid Qwen4 head slice {tensor.shape}, {axis}, {size}, {rank}"
        )
    width = tensor.shape[axis] // size
    return tensor.narrow(axis, rank * width, width)


class Qwen4HeadMergedLinear(MergedColumnParallelLinear):
    def __init__(self, input_size, output_sizes, *, head_size, head_rank, **kwargs):
        self.head_size, self.head_rank = head_size, head_rank
        self.full_output_sizes = tuple(output_sizes)
        if any(n % head_size for n in output_sizes):
            raise ValueError("Qwen4 merged projection must divide the head group")
        super().__init__(
            input_size,
            [n // head_size for n in output_sizes],
            disable_tp=True,
            **kwargs,
        )

    def _load(self, param, weight, shard_id, *, v2):
        self.validate_shard_id(shard_id)
        loader = super().weight_loader_v2 if v2 else super().weight_loader
        # Static per-tensor activation scales do not have a head dimension.
        if getattr(param, "output_dim", None) is None:
            return loader(param, weight, shard_id)
        ids = (
            tuple(range(len(self.full_output_sizes)))
            if shard_id is None
            else (shard_id,)
            if isinstance(shard_id, int)
            else shard_id
        )
        sizes = [self.full_output_sizes[i] for i in ids]
        if weight.shape[0] != sum(sizes):
            raise ValueError(
                f"Qwen4 checkpoint rows {weight.shape[0]} != {sum(sizes)}"
            )
        for i, part in zip(ids, weight.split(sizes, dim=0)):
            loader(
                param,
                select_head_slice(part, 0, self.head_size, self.head_rank),
                i,
            )

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None):
        return self._load(param, loaded_weight, loaded_shard_id, v2=False)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None):
        return self._load(param, loaded_weight, loaded_shard_id, v2=True)


class Qwen4HeadRowLinear(RowParallelLinear):
    def __init__(self, input_size, output_size, *, head_size, head_rank, **kwargs):
        self.head_size, self.head_rank = head_size, head_rank
        super().__init__(
            input_size // head_size,
            output_size,
            disable_tp=True,
            reduce_results=False,
            **kwargs,
        )

    def _select(self, param, weight):
        # Loader input is checkpoint (output, input), even for HCU NN storage.
        if getattr(param, "input_dim", None) is not None:
            return select_head_slice(weight, 1, self.head_size, self.head_rank)
        return weight

    def weight_loader(self, param, loaded_weight):
        return super().weight_loader(param, self._select(param, loaded_weight))

    def weight_loader_v2(self, param, loaded_weight):
        return super().weight_loader_v2(param, self._select(param, loaded_weight))


def finish_head_construction(layer, module, size: int, rank: int) -> None:
    """Keep native kernels/state layout; replace only their head-owned weights."""
    common = {"head_size": size, "head_rank": rank, "bias": False}
    layer.conv1d = ColumnParallelLinear(
        layer.conv_kernel_size,
        layer.conv_dim // size,
        bias=False,
        disable_tp=True,
        prefix=f"{layer.prefix}.conv1d",
    )
    layer.conv1d.weight.data = layer.conv1d.weight.data.unsqueeze(1)
    layer.conv1d.weight.weight_loader = module.mamba_v2_sharded_weight_loader(
        [(layer.key_dim, 0, False)] * 2 + [(layer.value_dim, 0, False)],
        size,
        rank,
    )
    for name in ("A_log", "dt_bias"):
        previous = getattr(layer, name)
        param = nn.Parameter(
            torch.empty(
                layer.num_v_heads // size,
                dtype=previous.dtype,
                device=previous.device,
            )
        )

        def load(target, weight, _size=size, _rank=rank):
            selected = select_head_slice(weight, 0, _size, _rank)
            if selected.shape != target.shape:
                raise ValueError("Qwen4 GDN head state weight shape mismatch")
            target.data.copy_(selected)

        param.weight_loader = load
        setattr(layer, name, param)
    layer.out_proj = Qwen4HeadRowLinear(
        layer.value_dim,
        layer.hidden_size,
        quant_config=layer.quant_config,
        prefix=f"{layer.prefix}.out_proj",
        **common,
    )
    layer.tp_size, layer.tp_rank = size, rank
    layer._qwen4_pcp_head_sharded = True
